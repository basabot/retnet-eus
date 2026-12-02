#!/usr/bin/env python3
"""Overfit smoke test: N steps on ONE fixed batch; loss must collapse.

Catches graph/optimizer bugs in 2 minutes instead of during a multi-week run.
Especially relevant after changing fp32, gamma, and the input layer
(Amendment 10). Threshold: loss_final < ratio * loss_initial (default 0.1 at
lr 3e-3; calibrated: tiny memorizes to ~0.002 in 100 steps at 3e-3 — the
overfit S-curve takes off after ~40 steps).

The gate only protects the long run if it exercises the same graph:
``--chunk-size``, ``--gradient-checkpointing``, ``--compile`` and ``--use-fla``
mirror ``scripts/train.py`` (``run_hpc_85m.sh --stage smoke`` forwards them).

Usage (HPC, 85M model, same graph as the pretrain stage):
    .venv/bin/python scripts/overfit_smoke.py --steps 50 --retention-mode gated \\
        --optimizer muon --chunk-size 256 --gradient-checkpointing --compile
Usage (local, tiny):
    .venv/bin/python scripts/overfit_smoke.py --hidden-dim 64 --num-layers 1 \\
        --num-heads 4 --ffn-dim 128 --seq-len 128 --batch-size 2 --cpu
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataloader import get_dataloader  # noqa: E402
from src.model import build_model  # noqa: E402
from src.train import (TrainingConfig, build_optimizer,  # noqa: E402
                       _amp_ctx)
import torch.nn.functional as F  # noqa: E402


def overfit_smoke(cfg: TrainingConfig, steps: int = 50,
                  ratio: float = 0.1, lr: float = 3e-3) -> dict:
    torch.manual_seed(cfg.seed)
    device = torch.device("cpu") if cfg.cpu else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    model = build_model(cfg.model_config()).to(device)   # fp32 master
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing = True
    if cfg.compile_model:
        model = torch.compile(model)
    dl = get_dataloader(cfg.corpus_path, cfg.seq_len, cfg.batch_size,
                        split="train", seed=cfg.seed, num_workers=0)
    x, y = next(iter(dl))
    x, y = x.to(device), y.to(device)
    from dataclasses import replace
    opt = build_optimizer(model, replace(cfg, peak_lr=lr))
    losses = []
    for _ in range(steps):
        with _amp_ctx(device, cfg.dtype):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size).float(),
                                   y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        losses.append(loss.item())
    ini, fin = losses[0], losses[-1]
    return {"loss_inicial": ini, "loss_final": fin, "ratio": fin / ini,
            "pasa": fin < ratio * ini, "curva": losses,
            "input_layer": cfg.input_layer}


def parse_args(argv: list[str] | None = None
               ) -> tuple[TrainingConfig, argparse.Namespace]:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--ratio", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--corpus-path",
                    default="data/corpus/split/corpus_train.bin")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--hidden-dim", type=int, default=768)
    ap.add_argument("--num-layers", type=int, default=12)
    ap.add_argument("--num-heads", type=int, default=12)
    ap.add_argument("--ffn-dim", type=int, default=1792)
    ap.add_argument("--input-layer", default="bits",
                    choices=["bits", "embedding"])
    ap.add_argument("--retention-mode", default="fixed",
                    choices=["fixed", "gated", "delta"])
    ap.add_argument("--qk-norm-pre-rope", action="store_true",
                    help="opt-in: apply QK-Norm before RoPE")
    ap.add_argument("--optimizer", default="adamw",
                    choices=["adamw", "muon"])
    ap.add_argument("--muon-gates-adamw", action="store_true",
                    help="opt-in: with --optimizer muon, train decay_proj/beta_proj with AdamW")
    ap.add_argument("--chunk-size", type=int, default=64,
                    help="chunkwise retention chunk (use the pretrain value)")
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--compile", dest="compile_model", action="store_true",
                    help="compile the model with torch.compile")
    ap.add_argument("--use-fla", action="store_true",
                    help="use flash-linear-attention Triton backend if installed")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args(argv)
    cfg = TrainingConfig(
        corpus_path=args.corpus_path, seq_len=args.seq_len,
        batch_size=args.batch_size, hidden_dim=args.hidden_dim,
        num_layers=args.num_layers, num_heads=args.num_heads,
        ffn_dim=args.ffn_dim, input_layer=args.input_layer,
        retention_mode=args.retention_mode,
        qk_norm_pre_rope=args.qk_norm_pre_rope,
        optimizer=args.optimizer,
        muon_gates_adamw=args.muon_gates_adamw,
        chunk_size=args.chunk_size,
        gradient_checkpointing=args.gradient_checkpointing,
        compile_model=args.compile_model, use_fla=args.use_fla,
        cpu=args.cpu, max_seq_len=max(args.seq_len, 256), grad_clip=1.0)
    return cfg, args


def main(argv: list[str] | None = None) -> None:
    cfg, args = parse_args(argv)
    r = overfit_smoke(cfg, steps=args.steps, ratio=args.ratio, lr=args.lr)
    print(f"loss {r['loss_inicial']:.3f} -> {r['loss_final']:.3f} "
          f"(ratio {r['ratio']:.3f}, threshold {args.ratio}) "
          f"input_layer={r['input_layer']}")
    if not r["pasa"]:
        print("FAIL: graph does not memorize a fixed batch — bug in graph/"
              "optimizer; do not launch the long run")
        sys.exit(1)
    print("OK: graph learns (overfit smoke passed)")


if __name__ == "__main__":
    main()
