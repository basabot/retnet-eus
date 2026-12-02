#!/usr/bin/env python3
"""Input layer A/B ablation (Amendment 10): bits vs embedding.

Pre-registered converged spec:
  - 2 arms (BitLevelProjection vs nn.Embedding(256, D)) x 2 PAIRED seeds
    (same seed = same data order in both arms).
  - short warmup (~150) — default warmup would cover the entire run.
  - stratified dev evaluation at fixed checkpoints (per-stratum bpb +
    weighted aggregate using split_stats weights).
  - fp32 master weights + autocast (Amendment 5). chunkwise, chunk_size 256.

Usage (HPC, 85M family):
    .venv/bin/python scripts/ab_input_layer.py --steps 2000
Usage (local smoke, tiny):
    .venv/bin/python scripts/ab_input_layer.py --steps 3 --eval-every 2 \\
        --hidden-dim 64 --num-layers 1 --num-heads 4 --ffn-dim 128 \\
        --seq-len 128 --batch-size 2 --windows-per-estratum 2 --cpu
Output: data/ab/{arm}_seed{seed}.json (curves) + data/ab/summary.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataloader import get_dataloader  # noqa: E402
from src.evalstrat import StratifiedDevEvaluator  # noqa: E402
from src.model import build_model, count_parameters  # noqa: E402
from src.train import (TrainingConfig, _amp_ctx, build_optimizer,  # noqa: E402
                       build_scheduler, micro_step)
import torch.nn.functional as F  # noqa: E402

DEFAULT_CORPUS_DIR = Path("data/corpus/split")


def run_arm(cfg: TrainingConfig, arm: str, seed: int, args, evaluator) -> dict:
    cfg = replace(cfg, input_layer=arm, seed=seed)
    torch.manual_seed(seed)
    device = torch.device("cpu") if args.cpu else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    model = build_model(cfg.model_config()).to(device)      # fp32 master
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing = True
    model.train()
    opt = build_optimizer(model, cfg)
    sched = build_scheduler(opt, cfg)
    loader = get_dataloader(cfg.corpus_path, cfg.seq_len, cfg.batch_size,
                            split="train", seed=seed, num_workers=0,
                            drop_last=True)
    it = iter(loader)
    curve, evals = [], {}
    t0 = time.monotonic()
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        losses = []
        for _ in range(cfg.grad_accum):
            try:
                x, y = next(it)
            except StopIteration:
                it = iter(loader)
                x, y = next(it)
            losses.append(micro_step(model, x, y, cfg, device))
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        sched.step()
        curve.append(sum(losses) / len(losses))
        if args.eval_every and step % args.eval_every == 0:
            ev = evaluator.evaluate(model, device=device,
                                    autocast_dtype=cfg.dtype if not args.cpu
                                    else None)
            evals[step] = {"bpb_agregado": ev["bpb_agregado"],
                           "por_estrato": {e: round(d["bpb"], 4)
                                           for e, d in ev["por_estrato"].items()}}
    final = evaluator.evaluate(model, device=device,
                               autocast_dtype=cfg.dtype if not args.cpu else None)
    return {"arm": arm, "seed": seed, "params": count_parameters(model),
            "train_loss": curve, "eval_checkpoints": evals,
            "final": {"bpb_agregado": final["bpb_agregado"],
                      "por_estrato": {e: d["bpb"]
                                      for e, d in final["por_estrato"].items()}},
            "segundos": round(time.monotonic() - t0, 1),
            "input_layer": arm}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus-dir", default=str(DEFAULT_CORPUS_DIR),
                    help="directory containing corpus_train.bin, corpus_dev.bin, "
                         "manifest_dev.jsonl, and split_stats.json")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--warmup-steps", type=int, default=150)
    ap.add_argument("--peak-lr", type=float, default=6e-4)
    ap.add_argument("--seq-len", type=int, default=4096,
                    help="16384 on HPC; 4096 keeps the 2000-step run "
                         "feasible on A6000 with small batch")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--chunk-size", type=int, default=256)
    ap.add_argument("--windows-per-estratum", type=int, default=16)
    ap.add_argument("--hidden-dim", type=int, default=768)
    ap.add_argument("--num-layers", type=int, default=12)
    ap.add_argument("--num-heads", type=int, default=12)
    ap.add_argument("--ffn-dim", type=int, default=1792)
    ap.add_argument("--retention-mode", default="fixed",
                    choices=["fixed", "gated", "delta"])
    ap.add_argument("--qk-norm-pre-rope", action="store_true",
                    help="opt-in: apply QK-Norm before RoPE")
    ap.add_argument("--optimizer", default="adamw", choices=["adamw", "muon"])
    ap.add_argument("--muon-gates-adamw", action="store_true",
                    help="opt-in: with --optimizer muon, train decay_proj/beta_proj with AdamW")
    ap.add_argument("--scheduler", default="cosine", choices=["cosine", "wsd"])
    ap.add_argument("--use-fla", action="store_true")
    ap.add_argument("--out-dir", default="data/ab")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args(argv)

    corpus_dir = Path(args.corpus_dir)
    train_bin = corpus_dir / "corpus_train.bin"
    dev_bin = corpus_dir / "corpus_dev.bin"
    dev_man = corpus_dir / "manifest_dev.jsonl"
    stats_path = corpus_dir / "split_stats.json"
    for req in (train_bin, dev_bin, dev_man, stats_path):
        if not req.exists():
            raise FileNotFoundError(f"Required corpus file not found: {req}")

    cfg = TrainingConfig(
        corpus_path=str(train_bin), seq_len=args.seq_len,
        batch_size=args.batch_size, grad_accum=args.grad_accum,
        warmup_steps=args.warmup_steps, peak_lr=args.peak_lr,
        max_steps=args.steps, chunk_size=args.chunk_size,
        use_chunkwise=True, gradient_checkpointing=not args.cpu,
        hidden_dim=args.hidden_dim, num_layers=args.num_layers,
        num_heads=args.num_heads, ffn_dim=args.ffn_dim,
        retention_mode=args.retention_mode,
        qk_norm_pre_rope=args.qk_norm_pre_rope,
        optimizer=args.optimizer,
        muon_gates_adamw=args.muon_gates_adamw,
        scheduler=args.scheduler, use_fla=args.use_fla,
        max_seq_len=max(args.seq_len, 256))
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    ev = StratifiedDevEvaluator(dev_bin,
                                dev_man,
                                weights=stats["weights"],
                                seq_len=args.seq_len,
                                windows_per_estratum=args.windows_per_estratum)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs = []
    for arm in ("bits", "embedding"):
        for seed in [int(s) for s in args.seeds.split(",")]:
            r = run_arm(cfg, arm, seed, args, ev)
            runs.append(r)
            with (out / f"{arm}_seed{seed}.json").open("w") as f:
                json.dump(r, f, indent=1)
            print(f"[{arm} seed {seed}] final aggregate bpb "
                  f"{r['final']['bpb_agregado']:.4f} · {r['segundos']}s")

    summary = {}
    for arm in ("bits", "embedding"):
        vals = [r["final"]["bpb_agregado"] for r in runs if r["arm"] == arm]
        summary[arm] = {"bpb": vals, "media": sum(vals) / len(vals),
                        "rango": [min(vals), max(vals)]}
    d = summary["bits"]["media"] - summary["embedding"]["media"]
    summary["diferencia_bits_menos_embedding"] = d
    rb, re_ = summary["bits"]["rango"], summary["embedding"]["rango"]
    summary["rangos_solapados"] = not (rb[1] < re_[0] or re_[1] < rb[0])
    summary["interpretacion"] = (
        "OVERLAPPING RANGES: indistinguishable at this budget — valid "
        "conclusion; report full curves, not only the mean"
        if summary["rangos_solapados"] else
        "disjoint ranges: difference exceeds inter-seed spread "
        "(negative = bits achieves lower bpb than embedding); still "
        "report full curves")
    with (out / "summary.json").open("w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
