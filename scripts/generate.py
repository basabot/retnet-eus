#!/usr/bin/env python3
"""O(1) autoregressive byte-by-byte generation with RetNet (step_recurrent).

Loads a checkpoint from ``src/train.py`` (or initializes a tiny model with
``--untrained`` for smoke testing) and generates UTF-8 text in O(1) memory.

Usage:
    .venv/bin/python scripts/generate.py --checkpoint data/checkpoints/final.pt \
        --prompt "Euskara " --max-bytes 256 --temperature 0.8 --top-p 0.9
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.model import ModelConfig, build_model  # noqa: E402
from src.train import load_checkpoint  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default=None,
                    help="path to .pt checkpoint (omit only with --untrained)")
    ap.add_argument("--untrained", action="store_true",
                    help="smoke test without checkpoint (random weights)")
    ap.add_argument("--prompt", default="Kaixo ")
    ap.add_argument("--max-bytes", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hidden-dim", type=int, default=768)
    ap.add_argument("--num-layers", type=int, default=12)
    ap.add_argument("--num-heads", type=int, default=12)
    ap.add_argument("--ffn-dim", type=int, default=1792)
    ap.add_argument("--input-layer", default="bits", choices=["bits", "embedding"])
    ap.add_argument("--retention-mode", default="fixed", choices=["fixed", "gated", "delta"])
    ap.add_argument("--no-qk-norm", dest="qk_norm", action="store_false")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    if not args.checkpoint and not args.untrained:
        ap.error("provide --checkpoint <path.pt> or --untrained for smoke")

    device = (torch.device("cpu") if args.cpu else
              (torch.device("cuda") if torch.cuda.is_available()
               else torch.device("cpu")))
    cfg = ModelConfig(
        hidden_dim=args.hidden_dim, num_layers=args.num_layers,
        num_heads=args.num_heads, ffn_dim=args.ffn_dim,
        input_layer=args.input_layer, retention_mode=args.retention_mode,
        qk_norm=args.qk_norm)
    model = build_model(cfg).to(device)
    if args.checkpoint:
        ckpt = load_checkpoint(args.checkpoint)
        model.load_state_dict(ckpt["model"])

    out = model.generate_bytes(
        args.prompt.encode("utf-8"),
        max_new_bytes=args.max_bytes,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        device=device,
    )
    print(out.decode("utf-8", errors="replace"))


if __name__ == "__main__":
    main()
