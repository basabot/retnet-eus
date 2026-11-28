#!/usr/bin/env python3
"""Single-linkage chaining check (reviewer sanity check).

Recomputes deterministic signatures + clustering (identical to regeneration),
persists `dedup_parents.npy`, and measures EXACT shingle Jaccard between the
representative and the FARTHEST member of every cluster with size >= 2 (all
clusters, not a sample). If the median exceeds ~0.6–0.7, single-linkage
chaining is not collapsing genuinely distinct content.

Usage: .venv/bin/python scripts/cluster_check.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.audit import _compute_signatures, shingle_hashes  # noqa: E402
from src.dedup_minhash import pick_representative  # noqa: E402

AUDIT = Path("data/corpus/audit")

# load regenerate_dedup as a module (scripts/ is not a package)
_spec = importlib.util.spec_from_file_location(
    "regenerate_dedup", Path(__file__).resolve().parent / "regenerate_dedup.py")
rd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rd)


def main() -> None:
    recs = rd._load_manifest_records()
    n = len(recs)
    nbytes = np.array([int(r["bytes"]) for r in recs], dtype=np.int64)
    print(f"docs: {n:,}")
    sig_path = AUDIT / "sig_full.npy"
    _compute_signatures("data/corpus/corpus.bin",
                        {"offsets": np.array([r["_orig_offset"] for r in recs],
                                             dtype=np.uint64),
                         "nbytes": nbytes.astype(np.uint64),
                         "fuentes": [], "estratos": []},
                        sig_path, n, 8)
    sig = np.load(sig_path, mmap_mode="r")
    parents, n_pairs, n_verified = rd._cluster_with_lsh(
        n, nbytes, lambda i: np.asarray(sig[i]))
    np.save(AUDIT / "dedup_parents.npy", parents)
    print(f"clustering reproduced: {n_verified:,}/{n_pairs:,} verified pairs")

    # group clusters by root
    clusters: dict[int, list[int]] = {}
    for i, r in enumerate(parents.tolist()):
        clusters.setdefault(r, []).append(i)
    multi = {k: v for k, v in clusters.items() if len(v) >= 2}
    print(f"clusters >=2: {len(multi):,} (max {max(len(v) for v in multi.values())})")

    mm = np.memmap("data/corpus/corpus.bin", dtype=np.uint8, mode="r")

    def sh(i: int) -> set[int]:
        o = recs[i]["_orig_offset"]
        b = int(recs[i]["bytes"])
        t = mm[o:o + b].tobytes().decode("utf-8", "ignore")
        return set(shingle_hashes(t).tolist())

    def jacc(a: set, b: set) -> float:
        u = a | b
        return len(a & b) / len(u) if u else 1.0

    minima_all, minima_ge5 = [], []
    for root, members in multi.items():
        docs = [{"fuente": recs[i].get("fuente", "?"),
                 "nbytes": int(recs[i]["bytes"]),
                 "sha256": recs[i].get("sha256", "")} for i in members]
        rep = members[pick_representative(docs)]
        s_rep = sh(rep)
        worst = min(jacc(s_rep, sh(m)) for m in members if m != rep)
        minima_all.append(worst)
        if len(members) >= 5:
            minima_ge5.append(worst)

    def stats(v):
        a = np.array(v)
        return {"n": len(v), "mediana": float(np.median(a)),
                "p10": float(np.percentile(a, 10)),
                "min": float(a.min()),
                "frac_ge_0.6": float((a >= 0.6).mean()),
                "frac_ge_0.7": float((a >= 0.7).mean())}

    out = {"todos_ge2": stats(minima_all), "ge5": stats(minima_ge5),
           "criterio": "median exact J (rep vs farthest member) "
                       ">= 0.6-0.7 => chaining does not collapse distinct "
                       "content"}
    print(json.dumps(out, indent=1))
    (AUDIT / "cluster_check.json").write_text(json.dumps(out, indent=1))
    sig_path.unlink(missing_ok=True)   # regenerable


if __name__ == "__main__":
    main()
