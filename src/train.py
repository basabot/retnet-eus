"""RETNET-EUS Phase 2 — byte-level training loop (train.py).

Trains :mod:`src.model` (byte-level RetNet / GLA) over ``corpus.bin`` via
:mod:`src.dataloader`. All model dimensions and optimization hyperparameters
are parameterized in :class:`TrainingConfig`.

Precision: **fp32 master weights** + ``torch.amp.autocast(bf16)`` in the
forward pass, **without** ``GradScaler``. Keeping master weights and AdamW
states in fp32 avoids small-update rounding stagnation during long runs while
bf16 autocast accelerates matmuls (bf16 shares fp32's exponent range, so fp16
loss scaling is unnecessary).

Memory management:
  - gradient checkpointing over RetNet blocks (``torch.utils.checkpoint``),
    essential for ``seq_len=16384`` on constrained VRAM;
  - gradient accumulation: effective batch = ``batch_size * grad_accum``
    sequences with gradients accumulated in fp32.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from src.dataloader import (SourceIndex, WeightedByteRegionSampler,
                            get_dataloader)
from src.evalstrat import StratifiedDevEvaluator
from src.model import ModelConfig, build_model
from src.optim import build_muon_optimizer

log = logging.getLogger(__name__)

__all__ = ["TrainingConfig", "split_params_by_decay", "CosineWithWarmup",
           "WSDWithWarmup", "build_optimizer", "build_scheduler",
           "check_finite_step", "micro_step",
           "evaluate", "save_checkpoint", "load_checkpoint",
           "make_train_loader", "train"]


@dataclass
class TrainingConfig:
    """Full parameterized training configuration.

    Model fields map to :class:`src.model.ModelConfig`; the remaining fields
    control data loading, optimization, scheduling, evaluation, and checkpoints.
    """
    # --- model (-> ModelConfig; default ~85.17M byte-level RetNet) ---
    input_layer: str = "bits"      # "embedding" = A/B ablation control only
    hidden_dim: int = 768
    num_layers: int = 12
    num_heads: int = 12
    ffn_dim: int = 1792
    max_seq_len: int = 16384
    vocab_size: int = 256
    gradient_checkpointing: bool = False
    use_chunkwise: bool = True
    chunk_size: int = 64
    qk_norm: bool = True
    qk_norm_pre_rope: bool = False  # opt-in A/B: QK-Norm before RoPE (see ModelConfig)
    retention_mode: str = "fixed"   # "fixed" (RetNet) | "gated" (GLA) | "delta" (Gated DeltaNet)
    use_fla: bool = False
    dtype: torch.dtype = torch.bfloat16  # forward autocast dtype;
    #                                   master weights are always fp32
    # --- data (post-dedup canonical train/dev split) ---
    corpus_path: str = "data/corpus/split/corpus_train.bin"
    manifest_path: str = "data/corpus/split/manifest_train.jsonl"
    dev_corpus_path: str | None = "data/corpus/split/corpus_dev.bin"
    dev_manifest_path: str | None = "data/corpus/split/manifest_dev.jsonl"
    split_stats_path: str | None = "data/corpus/split/split_stats.json"
    eval_windows_per_estratum: int = 16
    seq_len: int = 16384
    batch_size: int = 8
    eval_batch_size: int | None = None
    split_ratio: float = 0.05
    samples_per_epoch: int | None = None
    num_workers: int = 2
    pin_memory: bool = True
    curriculum_order: list[str] | None = None  # None = uniform sampling
    curriculum_every: int = 2000               # steps between phase updates
    # --- optimizer / scheduler ---
    optimizer: str = "adamw"        # "adamw" | "muon"
    muon_gates_adamw: bool = False  # opt-in A/B: decay_proj/beta_proj on AdamW
    scheduler: str = "cosine"       # "cosine" | "wsd" (Warmup-Stable-Decay)
    decay_steps: int | None = None  # WSD only (None = 10% of max_steps)
    peak_lr: float = 3e-4
    warmup_steps: int = 2000
    max_steps: int = 100_000
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    floor_lr: float = 1e-5
    z_loss: float = 1e-4            # logsumexp(logits)^2 regularization (0 = off)
    grad_accum: int = 1
    grad_clip: float = 1.0
    # --- execution ---
    compile_model: bool = False
    log_every: int = 10
    eval_every: int = 500
    checkpoint_every: int = 1000
    checkpoint_dir: str = "data/checkpoints"
    resume_from: str | None = None
    seed: int = 0
    cpu: bool = False

    def model_config(self) -> ModelConfig:
        """Convert this training config into a :class:`src.model.ModelConfig`."""
        return ModelConfig(
            hidden_dim=self.hidden_dim, num_layers=self.num_layers,
            num_heads=self.num_heads, ffn_dim=self.ffn_dim,
            max_seq_len=self.max_seq_len, vocab_size=self.vocab_size,
            dtype=self.dtype, use_chunkwise=self.use_chunkwise,
            chunk_size=self.chunk_size, input_layer=self.input_layer,
            qk_norm=self.qk_norm, qk_norm_pre_rope=self.qk_norm_pre_rope,
            retention_mode=self.retention_mode, use_fla=self.use_fla)


def split_params_by_decay(model: nn.Module, weight_decay: float = 0.1
                          ) -> list[dict]:
    """Split parameters into two groups: weight decay on 2D+ matrices, no decay on norms/biases.

    Generic rule: parameters with ``dim() >= 2`` and without ``'bias'`` in
    their name receive ``weight_decay``; all other parameters use ``0.0``.
    """
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "bias" in name or p.dim() < 2:
            no_decay.append(p)
        else:
            decay.append(p)
    groups = [{"params": decay, "weight_decay": weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    # Drop empty groups to avoid AdamW warnings on 0-parameter groups
    return [g for g in groups if g["params"]]


def _restore_schedule_position(sched, d: dict, fields: tuple[str, ...]) -> None:
    """Resume contract shared by both schedulers.

    The checkpoint contributes only the *position* (``step``); the curve is
    always the one built from the current config. This is what makes
    "resume with a larger ``--max-steps``" extend the run instead of leaving
    it at ``floor_lr``. Every field that differs from the checkpoint is logged
    at WARNING so a changed schedule is never silent.
    """
    step = int(d["step"])
    for name in fields:
        if name not in d:
            continue
        old, new = d[name], getattr(sched, name)
        if float(old) != float(new):
            log.warning(
                "scheduler resume at step %d: %s differs (checkpoint=%s, "
                "config=%s); using config", step, name, old, new)
    if "decay_steps" in fields and "decay_steps" in d:
        old_decay_start = max(int(d["warmup_steps"]),
                              int(d["max_steps"]) - int(d["decay_steps"]))
        old_lr = type(sched)._lr_from(d, step)
        new_lr = sched._lr_at(step)
        if step >= old_decay_start and new_lr > old_lr:
            log.warning(
                "scheduler resume at step %d is past the checkpoint's decay "
                "start (%d): lr jumps %.3e -> %.3e; branch from a plateau "
                "checkpoint to avoid the discontinuity",
                step, old_decay_start, old_lr, new_lr)
    sched._step = step
    sched._apply(step)


class CosineWithWarmup:
    """Linear warmup (0 -> peak_lr) + cosine annealing (peak_lr -> floor_lr).

    ``get_lr(step)`` evaluates the exact schedule curve; ``step()`` applies it
    to all optimizer ``param_groups``. State is serializable for checkpoint
    resume: ``load_state_dict`` restores the position only, the curve comes
    from the constructor arguments (see :func:`_restore_schedule_position`).
    """

    def __init__(self, optimizer: torch.optim.Optimizer, peak_lr: float,
                 warmup_steps: int, max_steps: int,
                 floor_lr: float = 1e-5) -> None:
        self.optimizer = optimizer
        self.peak_lr = float(peak_lr)
        self.warmup_steps = int(warmup_steps)
        self.max_steps = int(max_steps)
        self.floor_lr = float(floor_lr)
        self._step = 0
        self._apply(self._step)

    def _lr_at(self, step: int) -> float:
        if self.warmup_steps > 0 and step < self.warmup_steps:
            return self.peak_lr * (step + 1) / self.warmup_steps
        if step >= self.max_steps:
            return self.floor_lr
        denom = max(1, self.max_steps - self.warmup_steps)
        t = (step - self.warmup_steps) / denom
        t = min(1.0, max(0.0, t))
        return self.floor_lr + 0.5 * (self.peak_lr - self.floor_lr) \
            * (1.0 + math.cos(math.pi * t))

    def _apply(self, step: int) -> None:
        lr = self._lr_at(step)
        for g in self.optimizer.param_groups:
            g["lr"] = lr

    def step(self) -> None:
        self._step += 1
        self._apply(self._step)

    def get_lr(self, step: int | None = None) -> float:
        return self._lr_at(self._step if step is None else step)

    def state_dict(self) -> dict:
        return {"step": self._step, "peak_lr": self.peak_lr,
                "warmup_steps": self.warmup_steps, "max_steps": self.max_steps,
                "floor_lr": self.floor_lr}

    def load_state_dict(self, d: dict) -> None:
        _restore_schedule_position(
            self, d, ("peak_lr", "warmup_steps", "max_steps", "floor_lr"))


class WSDWithWarmup:
    """Warmup-Stable-Decay (WSD): linear warmup -> constant plateau -> cosine decay.

    Enables branching downstream SFT checkpoints from the stable plateau or
    extending the step budget without redoing the full cosine schedule.
    """

    def __init__(self, optimizer: torch.optim.Optimizer, peak_lr: float,
                 warmup_steps: int, max_steps: int,
                 decay_steps: int | None = None,
                 floor_lr: float = 1e-5) -> None:
        self.optimizer = optimizer
        self.peak_lr = float(peak_lr)
        self.warmup_steps = int(warmup_steps)
        self.max_steps = int(max_steps)
        default_decay = max(1, int(0.1 * max(1, max_steps)))
        self.decay_steps = int(default_decay if decay_steps is None else decay_steps)
        self.floor_lr = float(floor_lr)
        self._step = 0
        self._apply(self._step)

    def _lr_at(self, step: int) -> float:
        if self.warmup_steps > 0 and step < self.warmup_steps:
            return self.peak_lr * (step + 1) / self.warmup_steps
        if step >= self.max_steps:
            return self.floor_lr
        decay_start = max(self.warmup_steps, self.max_steps - self.decay_steps)
        if step < decay_start:
            return self.peak_lr
        denom = max(1, self.max_steps - decay_start)
        t = min(1.0, max(0.0, (step - decay_start) / denom))
        return self.floor_lr + 0.5 * (self.peak_lr - self.floor_lr) \
            * (1.0 + math.cos(math.pi * t))

    def _apply(self, step: int) -> None:
        lr = self._lr_at(step)
        for g in self.optimizer.param_groups:
            g["lr"] = lr

    def step(self) -> None:
        self._step += 1
        self._apply(self._step)

    def get_lr(self, step: int | None = None) -> float:
        return self._lr_at(self._step if step is None else step)

    def state_dict(self) -> dict:
        return {"step": self._step, "peak_lr": self.peak_lr,
                "warmup_steps": self.warmup_steps, "max_steps": self.max_steps,
                "decay_steps": self.decay_steps, "floor_lr": self.floor_lr}

    def load_state_dict(self, d: dict) -> None:
        _restore_schedule_position(
            self, d, ("peak_lr", "warmup_steps", "max_steps", "decay_steps",
                      "floor_lr"))

    @classmethod
    def _lr_from(cls, d: dict, step: int) -> float:
        """LR that a checkpoint's own schedule ``d`` would give at ``step``."""
        ref = cls.__new__(cls)
        ref.peak_lr = float(d["peak_lr"])
        ref.warmup_steps = int(d["warmup_steps"])
        ref.max_steps = int(d["max_steps"])
        ref.decay_steps = int(d["decay_steps"])
        ref.floor_lr = float(d.get("floor_lr", 1e-5))
        return ref._lr_at(step)


def build_optimizer(model: nn.Module, cfg: TrainingConfig
                    ) -> torch.optim.Optimizer:
    """Build AdamW (decay/no-decay groups) or hybrid Muon (2D hidden + AdamW)."""
    if cfg.optimizer == "muon":
        # getattr: the BPE baseline config shares this builder and has no gates.
        return build_muon_optimizer(
            model, lr=cfg.peak_lr, weight_decay=cfg.weight_decay,
            betas=(cfg.beta1, cfg.beta2), eps=cfg.eps,
            gates_on_adamw=getattr(cfg, "muon_gates_adamw", False))
    if cfg.optimizer != "adamw":
        raise ValueError(f"optimizer must be 'adamw' or 'muon', got {cfg.optimizer!r}")
    groups = split_params_by_decay(model, cfg.weight_decay)
    return torch.optim.AdamW(groups, lr=cfg.peak_lr, betas=(cfg.beta1, cfg.beta2),
                             eps=cfg.eps)


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: TrainingConfig
                    ) -> CosineWithWarmup | WSDWithWarmup:
    if cfg.scheduler == "wsd":
        return WSDWithWarmup(optimizer, cfg.peak_lr, cfg.warmup_steps,
                             cfg.max_steps, cfg.decay_steps, cfg.floor_lr)
    if cfg.scheduler != "cosine":
        raise ValueError(f"scheduler must be 'cosine' or 'wsd', got {cfg.scheduler!r}")
    return CosineWithWarmup(optimizer, cfg.peak_lr, cfg.warmup_steps,
                            cfg.max_steps, cfg.floor_lr)


def _amp_ctx(device: torch.device, dtype: torch.dtype):
    """Autocast context for the target device (CUDA or CPU).

    Enables autocast only for bf16/fp16; returns ``nullcontext()`` for fp32.
    """
    if dtype not in (torch.bfloat16, torch.float16):
        return nullcontext()
    dev_type = "cuda" if device.type == "cuda" else "cpu"
    return torch.amp.autocast(device_type=dev_type, dtype=dtype)


def check_finite_step(loss: float, grad_norm: float | None, step: int) -> None:
    """Fail-safe: abort *before* ``optimizer.step()`` on a non-finite step.

    A NaN/Inf loss or gradient norm would otherwise poison the weights and
    every later checkpoint; raising here leaves the last periodic checkpoint
    on disk as the newest (known-good) state. ``step`` is the 1-based
    optimizer step that was about to be applied.
    """
    if not math.isfinite(loss):
        raise FloatingPointError(
            f"non-finite loss ({loss}) at step {step}; aborting before "
            "optimizer.step() (last periodic checkpoint is the safe state)")
    if grad_norm is not None and not math.isfinite(grad_norm):
        raise FloatingPointError(
            f"non-finite gradient norm ({grad_norm}) at step {step}; aborting "
            "before optimizer.step() (last periodic checkpoint is the safe state)")


def micro_step(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
               cfg: TrainingConfig, device: torch.device) -> float:
    """Run one micro-batch: forward (autocast bf16) + scaled backward.

    Divides total loss by ``grad_accum`` before ``backward()`` so summing
    ``grad_accum`` micro-batches matches the mean gradient over the effective
    batch. Returns the unscaled cross-entropy loss scalar.
    """
    x = x.to(device, non_blocking=True)
    y = y.to(device, non_blocking=True)
    with _amp_ctx(device, cfg.dtype):
        logits = model(x)
        logits_f = logits.reshape(-1, cfg.vocab_size).float()
        ce = F.cross_entropy(logits_f, y.reshape(-1))
        total_loss = ce
        if cfg.z_loss > 0.0:
            z = torch.logsumexp(logits_f, dim=-1).square().mean()
            total_loss = ce + cfg.z_loss * z
    (total_loss / cfg.grad_accum).backward()
    return ce.item()


@torch.no_grad()
def evaluate(model: nn.Module, loader, cfg: TrainingConfig,
             device: torch.device) -> dict:
    """Compute mean loss, bits-per-byte, and perplexity on the dev split.

    ``bpb = loss / ln(2)`` (natural-log cross-entropy converted to base 2),
    the natural compression metric for a byte-level language model.
    """
    was_training = model.training
    model.eval()
    try:
        total = 0.0
        n = 0
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with _amp_ctx(device, cfg.dtype):
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size).float(),
                                       y.reshape(-1))
            total += loss.item() * x.shape[0]
            n += x.shape[0]
        avg = total / max(1, n)
        return {"loss": avg, "bpb": avg / math.log(2.0), "ppl": math.exp(avg)}
    finally:
        model.train(was_training)


def save_checkpoint(path: str | Path, model: nn.Module, optimizer,
                    scheduler: CosineWithWarmup | WSDWithWarmup, step: int,
                    samples_seen: int = 0) -> None:
    """Atomically save unwrapped model, optimizer, scheduler, step, RNG states, and offset."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    raw_model = getattr(model, "_orig_mod", model)
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    torch.save({
        "model": raw_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "step": step,
        "rng_state": torch.get_rng_state(),
        "cuda_rng_state": cuda_rng,
        "samples_seen": int(samples_seen),
    }, tmp)
    tmp.replace(p)


def load_checkpoint(path: str | Path) -> dict:
    """Load a training checkpoint onto CPU (``weights_only=False`` for full state dicts)."""
    return torch.load(path, map_location="cpu", weights_only=False)


def _make_train_loader(cfg: TrainingConfig, phase: float,
                       index_offset: int = 0):
    """Build the training DataLoader (uniform or curriculum at ``phase``)."""
    sampler = None
    if cfg.curriculum_order:
        si = SourceIndex.from_manifest(cfg.manifest_path)
        sampler = WeightedByteRegionSampler(
            si, cfg.curriculum_order, phase=phase, seq_len=cfg.seq_len,
            seed=cfg.seed)
    return get_dataloader(
        cfg.corpus_path, cfg.seq_len, cfg.batch_size, split="train",
        split_ratio=cfg.split_ratio, seed=cfg.seed,
        samples_per_epoch=cfg.samples_per_epoch, sampler=sampler,
        num_workers=cfg.num_workers, pin_memory=cfg.pin_memory,
        index_offset=index_offset)


def _make_dev_loader(cfg: TrainingConfig, corpus_path: str | Path | None = None):
    target = cfg.corpus_path if corpus_path is None else corpus_path
    return get_dataloader(
        target, cfg.seq_len,
        cfg.eval_batch_size or cfg.batch_size, split="dev",
        split_ratio=cfg.split_ratio, seed=cfg.seed,
        num_workers=cfg.num_workers, pin_memory=cfg.pin_memory)


def _build_dev_eval(cfg: TrainingConfig, device: torch.device, _dev_loader):
    """Build the dev evaluator (fail-safe: never silently falls back to train)."""
    if _dev_loader is not None:
        return lambda m: evaluate(m, _dev_loader, cfg, device)

    if cfg.dev_corpus_path is not None:
        dev_bin = Path(cfg.dev_corpus_path)
        if not dev_bin.exists():
            raise FileNotFoundError(
                f"dev_corpus_path does not exist: {dev_bin} "
                "(pass --dev-corpus-path '' for synthetic tests only)")
        if cfg.dev_manifest_path is not None:
            dev_man = Path(cfg.dev_manifest_path)
            if not dev_man.exists():
                raise FileNotFoundError(
                    f"dev_manifest_path does not exist: {dev_man}")
            weights = None
            if cfg.split_stats_path:
                stats_p = Path(cfg.split_stats_path)
                if stats_p.exists():
                    weights = json.loads(stats_p.read_text(encoding="utf-8")).get("weights")
            ev = StratifiedDevEvaluator(
                dev_bin, dev_man, weights=weights, seq_len=cfg.seq_len,
                windows_per_estratum=cfg.eval_windows_per_estratum,
                seed=cfg.seed)
            ac_dtype = (cfg.dtype if cfg.dtype in (torch.bfloat16, torch.float16)
                        else None)

            def _run_strat(m: nn.Module) -> dict:
                res = ev.evaluate(m, device=device, autocast_dtype=ac_dtype)
                bpb = res["bpb_agregado"]
                loss = bpb * math.log(2.0)
                return {
                    "loss": loss,
                    "bpb": bpb,
                    "ppl": math.exp(loss),
                    "por_estrato": {e: d["bpb"]
                                    for e, d in res["por_estrato"].items()},
                }

            return _run_strat

        dev_loader = _make_dev_loader(cfg, corpus_path=dev_bin)
        return lambda m: evaluate(m, dev_loader, cfg, device)

    dev_loader = _make_dev_loader(cfg)
    return lambda m: evaluate(m, dev_loader, cfg, device)


def _resolve_device(cfg: TrainingConfig) -> torch.device:
    if cfg.cpu:
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train(cfg: TrainingConfig, model: nn.Module | None = None,
          device: torch.device | None = None,
          _dev_loader=None) -> dict:
    """Full resumable training loop with curriculum, evaluation, and checkpointing.

    Returns a summary dict with final metrics. ``_dev_loader`` can be injected
    in tests to avoid reading dev files from disk.
    """
    torch.manual_seed(cfg.seed)
    device = device or _resolve_device(cfg)
    if model is None:
        # Master weights are always fp32; cfg.dtype controls forward autocast
        # only (see _amp_ctx, micro_step, evaluate).
        model = build_model(cfg.model_config())
    else:
        model = model.float()  # promote bf16 model to fp32 master weights
    model.to(device)
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing = True

    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)

    global_step = 0
    samples_seen = 0
    if cfg.resume_from:
        ckpt = load_checkpoint(cfg.resume_from)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        global_step = int(ckpt["step"])
        samples_seen = int(ckpt.get("samples_seen", 0))
        torch.set_rng_state(ckpt["rng_state"])
        cuda_rng = ckpt.get("cuda_rng_state")
        if cuda_rng is not None and device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(cuda_rng)
        log.info("resumed from %s at step %d (samples_seen=%d)",
                 cfg.resume_from, global_step, samples_seen)

    if cfg.compile_model:
        model = torch.compile(model)

    run_dev_eval = _build_dev_eval(cfg, device, _dev_loader)
    train_loader = _make_train_loader(
        cfg, phase=min(1.0, global_step / max(1, cfg.max_steps)),
        index_offset=samples_seen)
    train_iter = iter(train_loader)

    phase = min(1.0, global_step / max(1, cfg.max_steps))
    next_curriculum = global_step + cfg.curriculum_every
    running_loss = 0.0
    log_steps = 0
    t0 = time.monotonic()
    tokens_done = 0
    summary: dict = {}

    while global_step < cfg.max_steps:
        # Curriculum annealing: phase increases linearly with global_step
        if cfg.curriculum_order and global_step >= next_curriculum:
            phase = min(1.0, global_step / max(1, cfg.max_steps))
            train_loader = _make_train_loader(cfg, phase, index_offset=samples_seen)
            train_iter = iter(train_loader)
            next_curriculum = global_step + cfg.curriculum_every

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(cfg.grad_accum):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_loader = _make_train_loader(
                    cfg, phase, index_offset=samples_seen)
                train_iter = iter(train_loader)
                x, y = next(train_iter)
            step_loss += micro_step(model, x, y, cfg, device)
            samples_seen += x.shape[0]
            tokens_done += x.shape[0] * cfg.seq_len

        grad_norm = None
        if cfg.grad_clip is not None:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg.grad_clip))
        check_finite_step(step_loss / cfg.grad_accum, grad_norm,
                          step=global_step + 1)
        optimizer.step()
        scheduler.step()
        global_step += 1
        running_loss += step_loss / cfg.grad_accum
        log_steps += 1

        if cfg.log_every and (global_step % cfg.log_every == 0 or global_step == 1):
            avg = running_loss / max(1, log_steps)
            running_loss = 0.0
            log_steps = 0
            elapsed = time.monotonic() - t0
            tok_s = tokens_done / max(1e-9, elapsed)
            log.info("step %d/%d loss %.4f bpb %.4f lr %.2e tok/s %.0f",
                     global_step, cfg.max_steps, avg, avg / math.log(2),
                     scheduler.get_lr(), tok_s)

        if cfg.eval_every and global_step % cfg.eval_every == 0:
            ev = run_dev_eval(model)
            extra = (f" strata={ev['por_estrato']}"
                     if "por_estrato" in ev else "")
            log.info("EVAL step %d: loss %.4f bpb %.4f ppl %.2f%s",
                     global_step, ev["loss"], ev["bpb"], ev["ppl"], extra)

        if cfg.checkpoint_every and global_step % cfg.checkpoint_every == 0:
            ckpt_path = Path(cfg.checkpoint_dir) / f"step_{global_step}.pt"
            save_checkpoint(ckpt_path, model, optimizer, scheduler, global_step,
                            samples_seen=samples_seen)
            log.info("saved checkpoint: %s", ckpt_path)

    # Persist the trained weights first: a failure in the final evaluation
    # must never cost the steps since the last periodic checkpoint.
    if cfg.checkpoint_every:
        final_path = Path(cfg.checkpoint_dir) / "final.pt"
        save_checkpoint(final_path, model, optimizer, scheduler, global_step,
                        samples_seen=samples_seen)
        log.info("saved checkpoint: %s", final_path)

    # Final evaluation
    ev = run_dev_eval(model)
    summary.update({
        "final_loss": ev["loss"], "final_bpb": ev["bpb"], "final_ppl": ev["ppl"],
        "steps": global_step, "device": str(device),
        "tokens": tokens_done,
        "samples_seen": samples_seen,
        "tokens_per_sec": tokens_done / max(1e-9, time.monotonic() - t0),
    })
    if "por_estrato" in ev:
        summary["final_por_estrato"] = ev["por_estrato"]
    return summary


# ------------------------------------------------------------------ CLI
def _parse_dtype(s: str) -> torch.dtype:
    return {"bf16": torch.bfloat16, "float32": torch.float32,
            "fp32": torch.float32}[s.lower()]


def parse_args(argv: list[str] | None = None) -> TrainingConfig:
    p = argparse.ArgumentParser(
        description="Train the byte-level RetNet model on corpus.bin",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    # model
    p.add_argument("--input-layer", default="bits",
                   choices=["bits", "embedding"],
                   help="input layer ('embedding' for A/B ablation control only)")
    p.add_argument("--hidden-dim", type=int, default=768)
    p.add_argument("--num-layers", type=int, default=12)
    p.add_argument("--num-heads", type=int, default=12)
    p.add_argument("--ffn-dim", type=int, default=1792)
    p.add_argument("--max-seq-len", type=int, default=16384)
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--no-chunkwise", action="store_true",
                   help="use O(N^2) parallel retention form (short sequences only)")
    p.add_argument("--chunk-size", type=int, default=64)
    p.add_argument("--no-qk-norm", dest="qk_norm", action="store_false")
    p.add_argument("--qk-norm-pre-rope", action="store_true",
                   help="opt-in: apply QK-Norm before RoPE to preserve relative "
                        "shift invariance. Uses distinct parameter names "
                        "(q_norm_pre/k_norm_pre), so downstream scripts must "
                        "pass the same flag (strict load rejects mismatches)")
    p.add_argument("--retention-mode", default="fixed",
                   choices=["fixed", "gated", "delta"],
                   help="fixed=RetNet gamma_h | gated=GLA | delta=Gated DeltaNet")
    p.add_argument("--use-fla", action="store_true",
                   help="use flash-linear-attention Triton backend if installed")
    p.add_argument("--dtype", type=_parse_dtype, default=torch.bfloat16)
    # data (canonical post-dedup separate train/dev splits)
    p.add_argument("--corpus-path",
                   default="data/corpus/split/corpus_train.bin")
    p.add_argument("--manifest-path",
                   default="data/corpus/split/manifest_train.jsonl")
    p.add_argument("--dev-corpus-path",
                   default="data/corpus/split/corpus_dev.bin",
                   help="clean dev split (empty string disables external holdout)")
    p.add_argument("--dev-manifest-path",
                   default="data/corpus/split/manifest_dev.jsonl")
    p.add_argument("--split-stats-path",
                   default="data/corpus/split/split_stats.json")
    p.add_argument("--eval-windows-per-estratum", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=16384)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=None)
    p.add_argument("--split-ratio", type=float, default=0.05)
    p.add_argument("--samples-per-epoch", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--no-pin-memory", action="store_true")
    p.add_argument("--curriculum-order", default=None,
                   help="comma-separated list of sources (complex->simple order)")
    p.add_argument("--curriculum-every", type=int, default=2000)
    # optimizer / scheduler
    p.add_argument("--optimizer", default="adamw", choices=["adamw", "muon"])
    p.add_argument("--muon-gates-adamw", action="store_true",
                   help="EXPERIMENTAL (A/B only): with --optimizer muon, train "
                        "the decay_proj/beta_proj gate projections with AdamW")
    p.add_argument("--scheduler", default="cosine", choices=["cosine", "wsd"])
    p.add_argument("--decay-steps", type=int, default=None,
                   help="WSD only: final decay steps (default 10%% of max-steps)")
    p.add_argument("--peak-lr", type=float, default=3e-4)
    p.add_argument("--warmup-steps", type=int, default=2000)
    p.add_argument("--max-steps", type=int, default=100_000)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--eps", type=float, default=1e-8)
    p.add_argument("--floor-lr", type=float, default=1e-5)
    p.add_argument("--z-loss", type=float, default=1e-4,
                   help="logsumexp(logits)^2 regularization (0 disables)")
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    # execution
    p.add_argument("--compile", dest="compile_model", action="store_true",
                   help="compile the model with torch.compile")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--checkpoint-every", type=int, default=1000)
    p.add_argument("--checkpoint-dir", default="data/checkpoints")
    p.add_argument("--resume-from", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args(argv)

    curriculum = None
    if args.curriculum_order:
        curriculum = [s.strip() for s in args.curriculum_order.split(",")
                      if s.strip()]
    return TrainingConfig(
        input_layer=args.input_layer,
        hidden_dim=args.hidden_dim, num_layers=args.num_layers,
        num_heads=args.num_heads, ffn_dim=args.ffn_dim,
        max_seq_len=args.max_seq_len,
        gradient_checkpointing=args.gradient_checkpointing,
        use_chunkwise=not args.no_chunkwise,
        chunk_size=args.chunk_size,
        qk_norm=args.qk_norm,
        qk_norm_pre_rope=args.qk_norm_pre_rope,
        retention_mode=args.retention_mode,
        use_fla=args.use_fla,
        dtype=args.dtype,
        corpus_path=args.corpus_path, manifest_path=args.manifest_path,
        dev_corpus_path=args.dev_corpus_path or None,
        dev_manifest_path=args.dev_manifest_path or None,
        split_stats_path=args.split_stats_path or None,
        eval_windows_per_estratum=args.eval_windows_per_estratum,
        seq_len=args.seq_len, batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size, split_ratio=args.split_ratio,
        samples_per_epoch=args.samples_per_epoch, num_workers=args.num_workers,
        pin_memory=not args.no_pin_memory,
        curriculum_order=curriculum, curriculum_every=args.curriculum_every,
        optimizer=args.optimizer, muon_gates_adamw=args.muon_gates_adamw,
        scheduler=args.scheduler,
        decay_steps=args.decay_steps,
        peak_lr=args.peak_lr, warmup_steps=args.warmup_steps,
        max_steps=args.max_steps, weight_decay=args.weight_decay,
        beta1=args.beta1, beta2=args.beta2, eps=args.eps,
        floor_lr=args.floor_lr, z_loss=args.z_loss, grad_accum=args.grad_accum,
        grad_clip=args.grad_clip,
        compile_model=args.compile_model,
        log_every=args.log_every, eval_every=args.eval_every,
        checkpoint_every=args.checkpoint_every,
        checkpoint_dir=args.checkpoint_dir, resume_from=args.resume_from,
        seed=args.seed, cpu=args.cpu)


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    cfg = parse_args()
    summary = train(cfg)
    log.info("summary: %s", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
