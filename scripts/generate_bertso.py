#!/usr/bin/env python3
"""Bertso generation CLI with per-line O(1) guided decoding.

Clones the RetNet recurrent state (~2.4 MB at 85M) at each newline, samples
``--candidates`` verse candidates per line, and selects the best combining
model fluency + exact syllable count + phonetic rhyme + zero potto.

Usage:
    .venv/bin/python scripts/generate_bertso.py \
        --checkpoint data/checkpoints_bertso/bertso_grpo.pt \
        --meter zortziko_handia \
        --gaia "Negua iritsi da herrira" \
        --candidates 8
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.bertso_decode import (  # noqa: E402
    METER_PATTERNS,
    RhymeLexicon,
    build_bertso_prompt,
    generate_guided_bertso,
)
from src.model import ModelConfig, build_model  # noqa: E402
from src.train import load_checkpoint  # noqa: E402


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--untrained", action="store_true",
                    help="allow smoke test without checkpoint (random weights)")
    ap.add_argument("--meter", default="zortziko_handia",
                    choices=sorted(METER_PATTERNS))
    ap.add_argument("--gaia", default=None, help="gai-emailea topic/prompt")
    ap.add_argument("--egilea", default=None)
    ap.add_argument("--oinak", default=None,
                    help="optional comma-separated list of planned rhyme words")
    ap.add_argument("--no-plan-oinak", dest="plan_oinak", action="store_false",
                    help="skip model-generated [OINAK] Chain-of-Rhyme prefix")
    ap.add_argument("--rhyme-manifest", default="data/bertsos_manifest.jsonl",
                    help="manifest JSONL used to build the train-only rhyme-tail trie")
    ap.add_argument("--no-rhyme-lexicon", dest="use_rhyme_lexicon", action="store_false",
                    help="disable byte-level rhyme-tail trie constraint on even lines")
    ap.add_argument("--candidates", type=int, default=8,
                    help="candidates per line (1 = unguided generation)")
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)
    # architecture
    ap.add_argument("--hidden-dim", type=int, default=768)
    ap.add_argument("--num-layers", type=int, default=12)
    ap.add_argument("--num-heads", type=int, default=12)
    ap.add_argument("--ffn-dim", type=int, default=1792)
    ap.add_argument("--input-layer", default="bits", choices=["bits", "embedding"])
    ap.add_argument("--retention-mode", default="fixed", choices=["fixed", "gated", "delta"])
    ap.add_argument("--no-qk-norm", dest="qk_norm", action="store_false")
    ap.add_argument("--qk-norm-pre-rope", action="store_true",
                    help="opt-in: apply QK-Norm before RoPE (must match checkpoint)")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--json", action="store_true", dest="as_json")
    return ap


def main(argv: list[str] | None = None) -> None:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if not args.checkpoint and not args.untrained:
        ap.error("provide --checkpoint <path.pt> or --untrained for smoke")

    device = (torch.device("cpu") if args.cpu else
              (torch.device("cuda") if torch.cuda.is_available()
               else torch.device("cpu")))
    cfg = ModelConfig(
        hidden_dim=args.hidden_dim, num_layers=args.num_layers,
        num_heads=args.num_heads, ffn_dim=args.ffn_dim,
        input_layer=args.input_layer, retention_mode=args.retention_mode,
        qk_norm=args.qk_norm, qk_norm_pre_rope=args.qk_norm_pre_rope)
    model = build_model(cfg).to(device)
    if args.checkpoint:
        ckpt = load_checkpoint(args.checkpoint)
        model.load_state_dict(ckpt["model"])

    oinak = ([w.strip() for w in args.oinak.split(",") if w.strip()]
             if args.oinak else None)
    prompt = build_bertso_prompt(
        meter=args.meter, gaia=args.gaia, egilea=args.egilea, oinak=oinak,
        include_bertsoa_tag=not args.plan_oinak)
    lexicon = None
    if args.use_rhyme_lexicon and args.candidates > 1 and Path(args.rhyme_manifest).exists():
        lexicon = RhymeLexicon.from_manifest(args.rhyme_manifest, train_only=True)
    res = generate_guided_bertso(
        model, prompt, meter=args.meter, num_candidates=args.candidates,
        temperature=args.temperature, top_p=args.top_p, oinak=oinak,
        plan_oinak=args.plan_oinak, seed=args.seed, device=device,
        rhyme_lexicon=lexicon)

    if args.as_json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    print(f"=== {res['meter']} | reward={res['reward']:.2f} | "
          f"valid={res['is_valid_bertso']} | "
          f"exact_syllables={res['exact_syllables']}/{len(res['target_syllables'])} ===")
    if res.get("planned_oinak"):
        print(f"Planned [OINAK]: {res['planned_oinak']}")
    ev = res["eval"]
    ranges = ev["syllable_ranges"] if ev else []
    for i, ln in enumerate(res["lines"]):
        tgt = res["target_syllables"][i]
        if i < len(ranges):
            lo, hi = ranges[i]
            mark = "OK" if lo <= tgt <= hi else f"{lo}-{hi}/{tgt}"
        else:
            mark = f"0/{tgt}"
        print(f"  {i+1}. [{mark:>6}] {ln}")
    if ev:
        print(f"Rhymes: {ev['rhyme_words']} | valid={ev['valid_rhyme']} | "
              f"rich={ev['rich_rhyme']} | potto={ev['has_potto']}")


if __name__ == "__main__":
    main()
