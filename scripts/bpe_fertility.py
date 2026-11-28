#!/usr/bin/env python3
"""BPE fertility measured on the train split (sets real model sizing).

Trains a 32k byte-level BPE on ~200 MB sampled from corpus_train.bin and
measures bytes/token on a 5 MB held-out sample. The paper reports THIS
measured value (not the 4.5 estimate):
params_20x = corpus_bytes / bytes_per_token / 20.

Usage:
    .venv/bin/python scripts/bpe_fertility.py            # 200 MB train
    .venv/bin/python scripts/bpe_fertility.py --mb 100   # faster
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SPLIT = Path("data/corpus/split")


def chunk_iter(mm, order, chunk_b: int, n_chunks: int):
    for i in range(n_chunks):
        s = int(order[i])
        yield mm[s:s + chunk_b].tobytes().decode("utf-8", "ignore")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mb", type=int, default=200)
    ap.add_argument("--vocab", type=int, default=32000)
    ap.add_argument("--seed", type=int, default=20260828)
    args = ap.parse_args()

    from tokenizers import Tokenizer, models, trainers

    mm = np.memmap(SPLIT / "corpus_train.bin", dtype=np.uint8, mode="r")
    n = int(mm.size)
    chunk_b = 200_000
    n_chunks = args.mb * 1_000_000 // chunk_b
    rng = np.random.default_rng(args.seed)
    order = rng.integers(0, n - chunk_b - 1, size=max(n_chunks, 200_000))

    from tokenizers import decoders, pre_tokenizers
    tok = Tokenizer(models.BPE())
    # Standard byte-level BPE (GPT-2 style): without pre_tokenizer each chunk
    # would be ONE 200 KB word (very slow and corrupted merges).
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab, show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=[])   # no special tokens: pure text fertility
    print(f"training BPE vocab={args.vocab} on ~{args.mb} MB ...")
    tok.train_from_iterator(chunk_iter(mm, order, chunk_b, n_chunks),
                            trainer=trainer, length=n_chunks)

    # held-out measurement: 5 MB from distinct offsets
    held = rng.integers(0, n - chunk_b - 1, size=25)
    tot_bytes = tot_tokens = 0
    for s in held:
        text = mm[int(s):int(s) + chunk_b].tobytes().decode("utf-8", "ignore")
        enc = tok.encode(text, add_special_tokens=False)
        tot_tokens += len(enc.ids)
        tot_bytes += len(text.encode("utf-8"))
    bpt = tot_bytes / tot_tokens
    corpus_bytes = int((SPLIT / "corpus_train.bin").stat().st_size)
    report = {
        "vocab": args.vocab, "mb_train": args.mb,
        "bytes_por_token": round(bpt, 3),
        "tokens_equiv_train": int(corpus_bytes / bpt),
        "params_20x": int(corpus_bytes / bpt / 20),
        "nota": "train split only; dev split excluded (no leakage)",
    }
    print(json.dumps(report, indent=1, ensure_ascii=False))
    out = Path("data/corpus/audit/bpe_fertility.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
