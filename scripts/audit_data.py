#!/usr/bin/env python3
"""CLI for pre-registered data audits (LID contamination and near-duplicates).

Usage:
    .venv/bin/python scripts/audit_data.py --lid      # LID contamination
    .venv/bin/python scripts/audit_data.py --neardup  # MinHash dev<->train
    .venv/bin/python scripts/audit_data.py --full
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.audit import lid_audit, near_dup_audit, sample_paragraphs  # noqa: E402

AUDIT_DIR = Path("data/corpus/audit")
SPLIT = Path("data/corpus/split")


def run_lid(n: int = 2000, seed: int = 20260828) -> dict:
    paras, ests = sample_paragraphs(
        "data/corpus/corpus.bin", "data/manifest.jsonl", n=n, seed=seed)
    print(f"LID: {len(paras)} paragraphs sampled (proportional to bytes)")

    import fasttext
    model = fasttext.load_model("data/models/lid.176.bin")

    def predict(text: str):
        # fastText processes a single line: strip internal newlines
        text = " ".join(text.split())
        labels, probs = model.predict(text, k=8)
        p_eu = 0.0
        for lab, p in zip(labels, probs):
            if lab == "__label__eu":
                p_eu = float(p)
                break
        return labels[0] if labels else "?", p_eu

    rep = lid_audit(paras, predict, estratos=ests)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    with (AUDIT_DIR / "lid_report.json").open("w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in rep.items() if k != "per_estrato"},
                     indent=2, ensure_ascii=False))
    print("per stratum:", json.dumps(rep["per_estrato"], ensure_ascii=False))
    return rep


def run_neardup(workers: int = 8) -> dict:
    rep = near_dup_audit(
        SPLIT / "corpus_train.bin", SPLIT / "manifest_train.jsonl",
        SPLIT / "corpus_dev.bin", SPLIT / "manifest_dev.jsonl",
        AUDIT_DIR, workers=workers)
    slim = {k: v for k, v in rep.items() if k != "flagged"}
    print(json.dumps(slim, indent=2, ensure_ascii=False))
    return rep


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lid", action="store_true")
    ap.add_argument("--neardup", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.lid or args.full:
        run_lid(args.n)
    if args.neardup or args.full:
        run_neardup(args.workers)
