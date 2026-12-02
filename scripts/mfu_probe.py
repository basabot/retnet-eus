#!/usr/bin/env python3
"""MFU probe: throughput and Model FLOPs Utilization per chunk_size.

Estimated FLOPs per step (standard convention): ~6 * N_params * tokens
(fwd+bwd; excludes chunkwise attention/state terms — resulting MFU is
OPTIMISTIC and serves as a comparative upper bound across chunk sizes,
not an absolute paper figure).

Usage (HPC A6000, 85M model, seq 16384):
    .venv/bin/python scripts/mfu_probe.py --batch-size 8 --peak-tflops 155
Chunk comparison (decides main-run throughput):
    .venv/bin/python scripts/mfu_probe.py --chunks 64,256,512
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.model import ModelConfig, build_model, count_parameters  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def probe_chunk(chunk: int, args) -> dict:
    torch.manual_seed(0)
    device = torch.device("cuda" if (not args.cpu and torch.cuda.is_available())
                          else "cpu")
    cfg = ModelConfig(hidden_dim=args.hidden_dim, num_layers=args.num_layers,
                      num_heads=args.num_heads, ffn_dim=args.ffn_dim,
                      max_seq_len=args.seq_len, use_chunkwise=True,
                      chunk_size=chunk, qk_norm=args.qk_norm,
                      qk_norm_pre_rope=args.qk_norm_pre_rope,
                      retention_mode=args.retention_mode, use_fla=args.use_fla)
    model = build_model(cfg).to(device)          # fp32 master + autocast
    model.gradient_checkpointing = args.grad_ckpt
    if args.compile_model:
        model = torch.compile(model)
    model.train()
    n = count_parameters(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x = torch.randint(0, 256, (args.batch_size, args.seq_len),
                      dtype=torch.uint8, device=device)
    y = torch.randint(0, 256, (args.batch_size, args.seq_len),
                      device=device)
    times = []
    for i in range(args.warmup + args.steps):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=(device.type == "cuda")):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, 256).float(),
                                   y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        if i >= args.warmup:
            times.append(time.perf_counter() - t0)
    step_s = sum(times) / len(times)
    tokens = args.batch_size * args.seq_len
    tok_s = tokens / step_s
    flops_est = 6 * n * tokens
    peak = args.peak_tflops * 1e12
    return {"chunk_size": chunk, "params": n, "ms_por_paso": step_s * 1e3,
            "tokens_por_s": tok_s, "tflops_est": flops_est / step_s / 1e12,
            "mfu_pct": 100 * (flops_est / step_s) / peak}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--chunks", default="64,256,512")
    ap.add_argument("--seq-len", type=int, default=16384)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--peak-tflops", type=float, default=155.0,
                    help="GPU dense bf16 peak TFLOPs (A6000 ~155, H100 "
                         "dense bf16 ~750-990 depending on spec)")
    ap.add_argument("--hidden-dim", type=int, default=768)
    ap.add_argument("--num-layers", type=int, default=12)
    ap.add_argument("--num-heads", type=int, default=12)
    ap.add_argument("--ffn-dim", type=int, default=1792)
    ap.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false")
    ap.add_argument("--no-qk-norm", dest="qk_norm", action="store_false")
    ap.add_argument("--qk-norm-pre-rope", action="store_true",
                    help="opt-in: apply QK-Norm before RoPE")
    ap.add_argument("--retention-mode", default="fixed", choices=["fixed", "gated", "delta"])
    ap.add_argument("--use-fla", action="store_true")
    ap.add_argument("--compile", dest="compile_model", action="store_true")
    ap.add_argument("--cpu", action="store_true", help="correctness smoke test")
    args = ap.parse_args()
    out = []
    for c in [int(v) for v in args.chunks.split(",")]:
        r = probe_chunk(c, args)
        out.append(r)
        print(f"chunk {c:>4}: {r['ms_por_paso']:>8.1f} ms/step · "
              f"{r['tokens_por_s'] / 1e3:>8.1f}k tok/s · "
              f"{r['tflops_est']:>6.1f} est TFLOPs · MFU {r['mfu_pct']:>5.1f}%")
    print(json.dumps(out, indent=1))
    # Persist the FULL CURVE (not only the winner): how pure-PyTorch chunkwise
    # retention scales with chunk size is reportable on its own.
    import time as _t
    from pathlib import Path as _P
    run = {"fecha": _t.strftime("%Y-%m-%d %H:%M:%S"),
           "seq_len": args.seq_len, "batch_size": args.batch_size,
           "peak_tflops": args.peak_tflops,
           "modelo": {"hidden_dim": args.hidden_dim, "num_layers": args.num_layers,
                      "num_heads": args.num_heads, "ffn_dim": args.ffn_dim},
           "grad_ckpt": args.grad_ckpt, "device": ("cpu" if args.cpu else "gpu"),
           "resultados": out}
    outdir = _P("data/mfu")
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"mfu_probe_{_t.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(run, indent=1, ensure_ascii=False))
    print(f"full curve saved to {path}")


if __name__ == "__main__":
    main()
