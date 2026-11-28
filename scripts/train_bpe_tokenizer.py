#!/usr/bin/env python3
"""Trains and saves the baseline ByteLevel BPE tokenizer (train split ONLY).

No dev leakage: samples exclusively from ``data/corpus/split/corpus_train.bin``.
Saves the artifact to ``data/models/bpe_eu_32k.json`` and reports fertility
measured on a held-out sample from the train split.

Usage:
    .venv/bin/python scripts/train_bpe_tokenizer.py --mb 200 --vocab 32000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.bpe_baseline import decode_utf8_clean  # noqa: E402


def train_tokenizer(train_bin: Path, out_path: Path, vocab_size: int = 32000,
                    mb: int = 200, seed: int = 20260828) -> dict:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    if not train_bin.exists():
        raise FileNotFoundError(f"train_bin no existe: {train_bin}")
    mm = np.memmap(train_bin, dtype=np.uint8, mode="r")
    n = int(mm.size)
    chunk_b = min(200_000, max(4096, n // 10))
    n_chunks = max(1, (mb * 1_000_000) // chunk_b)
    rng = np.random.default_rng(seed)
    max_s = max(1, n - chunk_b)
    order = rng.integers(0, max_s, size=n_chunks)

    def _iter():
        for s in order:
            text, _ = decode_utf8_clean(bytes(mm[int(s):int(s) + chunk_b]))
            if text:
                yield text

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=[],
    )
    tok.train_from_iterator(_iter(), trainer=trainer, length=n_chunks)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out_path))

    # Quick fertility and bijectivity check on a held-out sample from train
    held = rng.integers(0, max_s, size=min(25, max(1, n // chunk_b)))
    tot_b = tot_t = 0
    exact_roundtrip = True
    for s in held:
        text, nb = decode_utf8_clean(bytes(mm[int(s):int(s) + chunk_b]))
        if not text:
            continue
        enc = tok.encode(text, add_special_tokens=False)
        if tok.decode(enc.ids) != text:
            exact_roundtrip = False
        tot_b += nb
        tot_t += len(enc.ids)

    report = {
        "tokenizer_path": str(out_path),
        "vocab_size": tok.get_vocab_size(),
        "mb_train": mb,
        "bytes_por_token": round(tot_b / max(1, tot_t), 4),
        "roundtrip_exacto": exact_roundtrip,
        "fuente": str(train_bin),
    }
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-bin", default="data/corpus/split/corpus_train.bin")
    ap.add_argument("--out", default="data/models/bpe_eu_32k.json")
    ap.add_argument("--vocab", type=int, default=32000)
    ap.add_argument("--mb", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20260828)
    args = ap.parse_args()
    rep = train_tokenizer(Path(args.train_bin), Path(args.out),
                          vocab_size=args.vocab, mb=args.mb, seed=args.seed)
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
