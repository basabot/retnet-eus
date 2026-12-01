#!/usr/bin/env python3
"""Training CLI for the BPE Transformer baseline (~84.95M non-embedding params).

Shares the byte-level model's optimizer and scheduler builders
(:func:`src.train.build_optimizer` / :func:`src.train.build_scheduler`:
``--optimizer adamw|muon``, ``--scheduler cosine|wsd``), fp32 master weights +
bf16 autocast, checkpointing/resume, and stratified ``bits/byte`` evaluation on
``data/corpus/split/corpus_dev.bin``. For a matched comparison pass the same
``--optimizer`` / ``--scheduler`` as the byte-level run (``run_hpc_85m.sh``
does); the CLI defaults stay ``adamw`` + ``cosine``.

Usage (HPC, ~85M non-embedding):
    .venv/bin/python scripts/train_bpe_baseline.py --max-steps 50000 \
        --batch-size 8 --grad-accum 2 --gradient-checkpointing

Usage (local CUDA/CPU smoke):
    .venv/bin/python scripts/train_bpe_baseline.py --hidden-dim 192 \
        --num-layers 2 --num-heads 6 --ffn-dim 512 --seq-len 256 \
        --byte-window 1024 --batch-size 4 --max-steps 4 --warmup-steps 2 \
        --eval-every 2 --checkpoint-every 2 --eval-windows-per-estratum 2
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.bpe_baseline import (  # noqa: E402
    BPETokenDataset,
    BPETransformerConfig,
    StratifiedBPEDevEvaluator,
    build_bpe_model,
    count_non_embedding_parameters,
)
from src.model import count_parameters  # noqa: E402
from src.train import (  # noqa: E402
    _amp_ctx,
    build_optimizer,
    build_scheduler,
    check_finite_step,
    load_checkpoint,
    save_checkpoint,
)

log = logging.getLogger(__name__)


@dataclass
class BPETrainingConfig:
    vocab_size: int = 32000
    hidden_dim: int = 768
    num_layers: int = 12
    num_heads: int = 12
    ffn_dim: int = 2048
    max_seq_len: int = 4096
    gradient_checkpointing: bool = False
    dtype: torch.dtype = torch.bfloat16
    # data
    corpus_path: str = "data/corpus/split/corpus_train.bin"
    tokenizer_path: str = "data/models/bpe_eu_32k.json"
    dev_corpus_path: str = "data/corpus/split/corpus_dev.bin"
    dev_manifest_path: str = "data/corpus/split/manifest_dev.jsonl"
    split_stats_path: str = "data/corpus/split/split_stats.json"
    seq_len: int = 4096
    byte_window: int = 16384
    eval_windows_per_estratum: int = 16
    batch_size: int = 8
    grad_accum: int = 1
    num_workers: int = 0
    pin_memory: bool = True
    # optimizer / scheduler (same fields src.train.build_optimizer /
    # build_scheduler read from TrainingConfig)
    optimizer: str = "adamw"        # "adamw" | "muon"
    scheduler: str = "cosine"       # "cosine" | "wsd"
    decay_steps: int | None = None  # WSD only (None = 10% of max_steps)
    peak_lr: float = 3e-4
    warmup_steps: int = 2000
    max_steps: int = 100_000
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    floor_lr: float = 1e-5
    grad_clip: float = 1.0
    # execution
    log_every: int = 10
    eval_every: int = 500
    checkpoint_every: int = 1000
    checkpoint_dir: str = "data/checkpoints_bpe"
    resume_from: str | None = None
    seed: int = 0
    cpu: bool = False

    def model_config(self) -> BPETransformerConfig:
        return BPETransformerConfig(
            vocab_size=self.vocab_size,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            num_heads=self.num_heads,
            ffn_dim=self.ffn_dim,
            max_seq_len=max(self.max_seq_len, self.seq_len),
        )


def train_bpe(cfg: BPETrainingConfig) -> dict:
    from tokenizers import Tokenizer

    torch.manual_seed(cfg.seed)
    device = (torch.device("cpu") if cfg.cpu else
              (torch.device("cuda") if torch.cuda.is_available()
               else torch.device("cpu")))

    tok = Tokenizer.from_file(cfg.tokenizer_path)
    actual_vocab = tok.get_vocab_size()
    if cfg.vocab_size != actual_vocab:
        cfg.vocab_size = actual_vocab

    model = build_bpe_model(cfg.model_config()).to(device)  # fp32 master
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing = True

    # Same builders as the byte-level model (duck-typed on the config fields),
    # so "matched" also covers the optimization recipe. With Muon the tied
    # tok_emb/head matrix stays on AdamW (I/O rule in build_muon_optimizer).
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    log.info("BPE optimizer=%s scheduler=%s", cfg.optimizer, cfg.scheduler)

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
        log.info("resumed BPE from %s at step %d (samples_seen=%d)",
                 cfg.resume_from, global_step, samples_seen)

    weights = None
    stats_p = Path(cfg.split_stats_path)
    if stats_p.exists():
        weights = json.loads(stats_p.read_text(encoding="utf-8")).get("weights")
    evaluator = StratifiedBPEDevEvaluator(
        cfg.dev_corpus_path, cfg.dev_manifest_path, cfg.tokenizer_path,
        weights=weights, byte_window=cfg.byte_window, max_seq_len=cfg.seq_len,
        windows_per_estratum=cfg.eval_windows_per_estratum, seed=cfg.seed)
    ac_dtype = cfg.dtype if cfg.dtype in (torch.bfloat16, torch.float16) else None

    def _make_loader(offset: int) -> DataLoader:
        ds = BPETokenDataset(
            cfg.corpus_path, cfg.tokenizer_path, cfg.seq_len,
            seed=cfg.seed, index_offset=offset)
        return DataLoader(
            ds, batch_size=cfg.batch_size, drop_last=True,
            num_workers=cfg.num_workers,
            pin_memory=(cfg.pin_memory and device.type == "cuda"))

    loader = _make_loader(samples_seen)
    it = iter(loader)
    running_loss = 0.0
    log_steps = 0
    tokens_done = 0
    t0 = time.monotonic()

    while global_step < cfg.max_steps:
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(cfg.grad_accum):
            try:
                x, y = next(it)
            except StopIteration:
                loader = _make_loader(samples_seen)
                it = iter(loader)
                x, y = next(it)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with _amp_ctx(device, cfg.dtype):
                logits = model(x)
                loss = F.cross_entropy(
                    logits.reshape(-1, cfg.vocab_size).float(), y.reshape(-1))
            (loss / cfg.grad_accum).backward()
            step_loss += loss.item()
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
            tok_s = tokens_done / max(1e-9, time.monotonic() - t0)
            log.info("step %d/%d tok_loss %.4f lr %.2e tok/s %.0f",
                     global_step, cfg.max_steps, avg, scheduler.get_lr(), tok_s)

        if cfg.eval_every and global_step % cfg.eval_every == 0:
            ev = evaluator.evaluate(model, device=device, autocast_dtype=ac_dtype)
            est = {e: round(d["bpb"], 4) for e, d in ev["por_estrato"].items()}
            log.info("EVAL BPE step %d: bpb %.4f strata=%s",
                     global_step, ev["bpb_agregado"], est)

        if cfg.checkpoint_every and global_step % cfg.checkpoint_every == 0:
            p = Path(cfg.checkpoint_dir) / f"step_{global_step}.pt"
            save_checkpoint(p, model, optimizer, scheduler, global_step,
                            samples_seen=samples_seen)
            log.info("BPE checkpoint saved: %s", p)

    # Persist the trained weights before the final evaluation (see src.train).
    if cfg.checkpoint_every:
        final_path = Path(cfg.checkpoint_dir) / "final.pt"
        save_checkpoint(final_path, model, optimizer, scheduler, global_step,
                        samples_seen=samples_seen)
        log.info("BPE checkpoint saved: %s", final_path)
    ev = evaluator.evaluate(model, device=device, autocast_dtype=ac_dtype)
    return {
        "final_bpb": ev["bpb_agregado"],
        "final_por_estrato": {e: d["bpb"] for e, d in ev["por_estrato"].items()},
        "steps": global_step,
        "device": str(device),
        "tokens": tokens_done,
        "samples_seen": samples_seen,
        "total_params": count_parameters(model),
        "non_embedding_params": count_non_embedding_parameters(model),
    }


def _parse_dtype(s: str) -> torch.dtype:
    return {"bf16": torch.bfloat16, "float32": torch.float32,
            "fp32": torch.float32}[s.lower()]


def parse_args(argv: list[str] | None = None) -> BPETrainingConfig:
    p = argparse.ArgumentParser(
        description="Train the BPE Transformer baseline (non-embedding param parity)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--vocab-size", type=int, default=32000)
    p.add_argument("--hidden-dim", type=int, default=768)
    p.add_argument("--num-layers", type=int, default=12)
    p.add_argument("--num-heads", type=int, default=12)
    p.add_argument("--ffn-dim", type=int, default=2048)
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--dtype", type=_parse_dtype, default=torch.bfloat16)
    p.add_argument("--corpus-path", default="data/corpus/split/corpus_train.bin")
    p.add_argument("--tokenizer-path", default="data/models/bpe_eu_32k.json")
    p.add_argument("--dev-corpus-path", default="data/corpus/split/corpus_dev.bin")
    p.add_argument("--dev-manifest-path", default="data/corpus/split/manifest_dev.jsonl")
    p.add_argument("--split-stats-path", default="data/corpus/split/split_stats.json")
    p.add_argument("--seq-len", type=int, default=4096)
    p.add_argument("--byte-window", type=int, default=16384)
    p.add_argument("--eval-windows-per-estratum", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--no-pin-memory", action="store_true")
    p.add_argument("--optimizer", default="adamw", choices=["adamw", "muon"])
    p.add_argument("--scheduler", default="cosine", choices=["cosine", "wsd"])
    p.add_argument("--decay-steps", type=int, default=None,
                   help="WSD only: final decay steps (default 10%% of max-steps)")
    p.add_argument("--peak-lr", type=float, default=3e-4)
    p.add_argument("--warmup-steps", type=int, default=2000)
    p.add_argument("--max-steps", type=int, default=100_000)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--floor-lr", type=float, default=1e-5)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--checkpoint-every", type=int, default=1000)
    p.add_argument("--checkpoint-dir", default="data/checkpoints_bpe")
    p.add_argument("--resume-from", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args(argv)
    return BPETrainingConfig(
        vocab_size=a.vocab_size, hidden_dim=a.hidden_dim,
        num_layers=a.num_layers, num_heads=a.num_heads, ffn_dim=a.ffn_dim,
        max_seq_len=a.max_seq_len, gradient_checkpointing=a.gradient_checkpointing,
        dtype=a.dtype, corpus_path=a.corpus_path,
        tokenizer_path=a.tokenizer_path, dev_corpus_path=a.dev_corpus_path,
        dev_manifest_path=a.dev_manifest_path,
        split_stats_path=a.split_stats_path, seq_len=a.seq_len,
        byte_window=a.byte_window,
        eval_windows_per_estratum=a.eval_windows_per_estratum,
        batch_size=a.batch_size, grad_accum=a.grad_accum,
        num_workers=a.num_workers, pin_memory=not a.no_pin_memory,
        optimizer=a.optimizer, scheduler=a.scheduler,
        decay_steps=a.decay_steps,
        peak_lr=a.peak_lr, warmup_steps=a.warmup_steps, max_steps=a.max_steps,
        weight_decay=a.weight_decay, floor_lr=a.floor_lr,
        grad_clip=a.grad_clip, log_every=a.log_every, eval_every=a.eval_every,
        checkpoint_every=a.checkpoint_every, checkpoint_dir=a.checkpoint_dir,
        resume_from=a.resume_from, seed=a.seed, cpu=a.cpu)


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    cfg = parse_args()
    summary = train_bpe(cfg)
    log.info("BPE summary: %s", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
