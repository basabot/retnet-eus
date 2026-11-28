#!/usr/bin/env python3
"""CLI for document-level train/dev split (pre-registered 2026-08-28).

Usage:
    .venv/bin/python scripts/split_corpus.py \
        --corpus data/corpus/corpus.bin --manifest data/manifest.jsonl \
        --out-dir data/corpus/split
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.splitter import run_split  # noqa: E402

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", default="data/corpus/corpus.bin")
    ap.add_argument("--manifest", default="data/manifest.jsonl")
    ap.add_argument("--out-dir", default="data/corpus/split")
    args = ap.parse_args()
    run_split(args.corpus, args.manifest, args.out_dir)
