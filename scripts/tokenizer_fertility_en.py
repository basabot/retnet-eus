#!/usr/bin/env python3
"""Reference fertility in ENGLISH with the SAME recipe (in-domain 32k BPE).

Completes the paper's argument: if an in-domain 32k BPE yields ~4.9 B/tok in
Basque and ~4.5-5 in English (wikitext-103), the precise conclusion is:
"Basque is NOT intrinsically hard to tokenize; the issue is that off-the-shelf
tokenizers are not trained on Basque."

Usage: .venv/bin/python scripts/tokenizer_fertility_en.py
"""
from __future__ import annotations

import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

VOCAB = 32000
TRAIN_CHARS = 100_000_000     # ~100 MB of text
HELD_CHARS = 5_000_000


def iter_wikitext(split: str, max_chars: int, chunks: list[str] | None = None):
    """Streams wikitext-103-raw; optionally accumulates chunks into a list."""
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1",
                      split=split, streaming=True)
    buf = ""
    for ex in ds:
        t = ex["text"]
        if not t.strip():
            continue
        buf += t + "\n"
        while len(buf) >= 200_000:
            piece, buf = buf[:200_000], buf[200_000:]
            yield piece
            if chunks is not None:
                chunks.append(piece)
                if sum(len(c) for c in chunks) >= max_chars:
                    return
        if chunks is None and len(buf) > max_chars:
            return


def main() -> None:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB, show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=[])
    print("streaming wikitext-103 train (~100 MB)...")
    # materialize stream into RAM in chunks (same recipe as eu)
    train_chunks: list[str] = []
    it = iter_wikitext("train", TRAIN_CHARS, train_chunks)
    for _ in it:
        pass
    total = sum(len(c) for c in train_chunks)
    print(f"train: {total / 1e6:.1f} M chars · training BPE 32k...")
    tok.train_from_iterator(train_chunks, trainer=trainer,
                            length=len(train_chunks))

    print("streaming held-out (validation)...")
    held: list[str] = []
    it = iter_wikitext("validation", HELD_CHARS, held)
    for _ in it:
        pass
    tot_b = tot_t = 0
    for piece in held:
        ids = tok.encode(piece, add_special_tokens=False)
        tot_t += len(ids)
        tot_b += len(piece.encode("utf-8"))
    bpt = tot_b / tot_t
    report = {
        "idioma": "en (wikitext-103)", "vocab": VOCAB,
        "mb_train": round(total / 1e6, 1),
        "bytes_por_token": round(bpt, 3),
        "comparacion": {"eu_in_domain_32k": 4.919,
                        "nota": "same recipe (ByteLevel BPE 32k, ~100MB, "
                                "separate held-out); different register "
                                "(wiki vs mixed web) — reference, not exact match"},
    }
    print(json.dumps(report, indent=1, ensure_ascii=False))
    Path("data/corpus/audit/tokenizer_fertility_en.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
