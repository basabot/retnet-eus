#!/usr/bin/env python3
"""Fertility of off-the-shelf (OOD) tokenizers on the train split.

The project thesis is not "BPE cannot compress Basque", but rather "off-the-shelf
BPE (trained on English-dominated corpora) compresses Basque poorly". This script
measures bytes/token of public tokenizers on the same held-out sample that
scripts/bpe_fertility.py uses for the in-domain baseline (32k: 4.919 B/tok).
The gap is the headline figure in the introduction.

Usage:
    .venv/bin/python scripts/tokenizer_fertility_ood.py            # gpt2+xlmr+bloom
    .venv/bin/python scripts/tokenizer_fertility_ood.py \
        --tokenizers gpt2,meta-llama/Meta-Llama-3-8B               # (gated: HF_TOKEN)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SPLIT = Path("data/corpus/split/corpus_train.bin")


def measure(tokenizer_name: str, texts: list[str]) -> dict:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
    tot_b = tot_t = 0
    for t in texts:
        ids = tok.encode(t, add_special_tokens=False)
        tot_t += len(ids)
        tot_b += len(t.encode("utf-8"))
    return {"tokenizer": tokenizer_name, "vocab": tok.vocab_size,
            "bytes_por_token": round(tot_b / tot_t, 3)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizers",
                    default="gpt2,xlm-roberta-base,bigscience/bloom-560m")
    ap.add_argument("--seed", type=int, default=20260828)
    args = ap.parse_args()

    mm = np.memmap(SPLIT, dtype=np.uint8, mode="r")
    n = int(mm.size)
    rng = np.random.default_rng(args.seed)
    chunk_b = 200_000
    texts = [mm[int(s):int(s) + chunk_b].tobytes().decode("utf-8", "ignore")
             for s in rng.integers(0, n - chunk_b - 1, size=25)]

    out = []
    for name in args.tokenizers.split(","):
        try:
            r = measure(name, texts)
        except Exception as e:  # gated / network / no-fast
            r = {"tokenizer": name, "error": str(e)[:200]}
        out.append(r)
        print(json.dumps(r, ensure_ascii=False))
    path = Path("data/corpus/audit/tokenizer_fertility_ood.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
