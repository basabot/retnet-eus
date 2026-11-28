#!/usr/bin/env python3
"""Pre-registered regeneration: global MinHash dedup + re-split (Amendment 1).

Phases:
  A) Deterministic MinHash signatures over the ORIGINAL corpus -> single-linkage
     clustering over verified pairs J>=0.8 -> representative selection by
     pre-registered rule (source priority > bytes > sha256) -> writes
     data/manifest_dedup.jsonl (with orig_offset) + cluster report +
     keep indices. Deletes signatures (regenerable).
  B) Re-split with the SAME hash rule over the deduplicated manifest
     (partial: docs read via orig_offset).
  C) (separate) scripts/audit_data.py --neardup: acceptance re-audit —
     dev<->train overlap must stay < 2%.

Usage:
    .venv/bin/python scripts/regenerate_dedup.py --phase a
    .venv/bin/python scripts/regenerate_dedup.py --phase b
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.audit import _compute_signatures
from src.dedup_minhash import select_keep_set
from src.splitter import stratum_of

ROOT = Path(".")
SPLIT = ROOT / "data/corpus/split"
AUDIT = ROOT / "data/corpus/audit"
PAIR_CAP = 32          # larger buckets: star verification against the longest doc
WORKERS = 8


def _load_manifest_records():
    """Original manifest records in order, annotated with cumulative byte offsets."""
    recs = []
    off = 0
    with open(ROOT / "data/manifest.jsonl", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            b = int(r.get("bytes", 0))
            if b <= 0:
                continue
            r["_orig_offset"] = off
            recs.append(r)
            off += b
    return recs


def _cluster_with_lsh(n, nbytes, row_fn):
    """Union-find over verified J>=0.8 pairs, band by band.

    Buckets <= PAIR_CAP: all pairs; larger buckets: star against the longest
    doc in the bucket. Returns (parents, n_pairs, n_verified).
    """
    from src.audit import BAND_KEYS_BANDS, JACCARD_THRESHOLD, _band_key_batch, sig_jaccard

    parent = list(range(n))

    def find(x: int) -> int:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    n_pairs = n_verified = 0
    for band in range(BAND_KEYS_BANDS):
        keys = np.empty(n, dtype=np.uint64)
        for a in range(0, n, 100_000):
            chunk = np.stack([row_fn(i) for i in range(a, min(a + 100_000, n))])
            keys[a:a + 100_000] = _band_key_batch(chunk, band)
        order = np.argsort(keys, kind="stable")
        sk = keys[order]
        starts = np.concatenate(([0], np.nonzero(np.diff(sk) != 0)[0] + 1))
        ends = np.concatenate((starts[1:], [len(sk)]))
        for s0, e0 in zip(starts.tolist(), ends.tolist()):
            k = e0 - s0
            if k < 2:
                continue
            members = order[s0:e0].tolist()
            if k <= PAIR_CAP:
                for a in range(k):
                    for b in range(a + 1, k):
                        n_pairs += 1
                        if sig_jaccard(row_fn(members[a]),
                                       row_fn(members[b])) >= JACCARD_THRESHOLD:
                            ra, rb = find(members[a]), find(members[b])
                            if ra != rb:
                                parent[rb] = ra
                            n_verified += 1
            else:
                center = max(members, key=lambda i: int(nbytes[i]))
                rc = row_fn(center)
                for m in members:
                    if m == center:
                        continue
                    n_pairs += 1
                    if sig_jaccard(rc, row_fn(m)) >= JACCARD_THRESHOLD:
                        ra, rb = find(center), find(m)
                        if ra != rb:
                            parent[rb] = ra
                        n_verified += 1
        print(f"  band {band + 1}/8: cumulative verified "
              f"{n_verified:,}/{n_pairs:,}", flush=True)
    return np.array([find(i) for i in range(n)], dtype=np.int64), n_pairs, n_verified


def phase_a():
    recs = _load_manifest_records()
    n = len(recs)
    nbytes = np.array([int(r["bytes"]) for r in recs], dtype=np.int64)
    print(f"original docs: {n:,}")

    # full-corpus signatures (deterministic; identical to the audit)
    arrays = {
        "offsets": np.array([r["_orig_offset"] for r in recs], dtype=np.uint64),
        "nbytes": nbytes.astype(np.uint64),
        "fuentes": [], "estratos": [],
    }
    sig_path = AUDIT / "sig_full.npy"
    _compute_signatures(ROOT / "data/corpus/corpus.bin", arrays, sig_path,
                        n, WORKERS)
    sig = np.load(sig_path, mmap_mode="r")

    def row_fn(i: int) -> np.ndarray:
        return np.asarray(sig[i])

    parents, n_pairs, n_verified = _cluster_with_lsh(n, nbytes, row_fn)

    docs = [{"fuente": str(r.get("fuente", "?")), "nbytes": int(r["bytes"]),
             "sha256": str(r.get("sha256", ""))} for r in recs]
    keep, stats = select_keep_set(docs, parents)
    print("clustering:", stats, flush=True)

    kept_bytes = 0
    with open(ROOT / "data/manifest_dedup.jsonl", "w", encoding="utf-8") as out:
        for i, r in enumerate(recs):
            if i in keep:
                w = {k: v for k, v in r.items() if not k.startswith("_")}
                w["estrato"] = stratum_of(str(r.get("fuente", "?")))
                w["orig_offset"] = r["_orig_offset"]
                out.write(json.dumps(w, ensure_ascii=False) + "\n")
                kept_bytes += int(r["bytes"])
    np.save(AUDIT / "dedup_keep_idx.npy", np.array(sorted(keep), dtype=np.int64))

    dropped_by_est, dropped_by_fuente = Counter(), Counter()
    for i in range(n):
        if i not in keep:
            dropped_by_est[stratum_of(str(recs[i].get("fuente", "?")))] += 1
            dropped_by_fuente[str(recs[i].get("fuente", "?"))] += 1

    # top-3 clusters for manual inspection
    clusters: dict[int, list[int]] = {}
    for i, r in enumerate(parents.tolist()):
        clusters.setdefault(r, []).append(i)
    big = sorted(clusters.values(), key=len, reverse=True)[:3]
    mm = np.memmap(ROOT / "data/corpus/corpus.bin", dtype=np.uint8, mode="r")
    review = []
    for ci, members in enumerate(big):
        for i in members:
            r = recs[i]
            o = r["_orig_offset"]
            review.append({
                "cluster": ci, "idx": i, "fuente": r.get("fuente", "?"),
                "url": r.get("url", "?"), "bytes": int(r["bytes"]),
                "sha256": str(r.get("sha256", ""))[:16],
                "inicio": mm[o:o + 160].tobytes()
                .decode("utf-8", "ignore").replace("\n", " "),
            })
    with open(AUDIT / "top_clusters_review.json", "w", encoding="utf-8") as f:
        json.dump(review, f, ensure_ascii=False, indent=1)

    report = {
        "docs_originales": n, "docs_eliminados": stats["dropped"],
        "docs_finales": len(keep),
        "bytes_finales": kept_bytes, "gb_finales": round(kept_bytes / 1e9, 3),
        "tokens_equiv_4_5B": int(kept_bytes / 4.5),
        "params_chinchilla_20x": int(kept_bytes / 4.5 / 20),
        "clusters_ge2": stats["clusters_ge2"],
        "max_cluster": stats["max_cluster"],
        "pares_verificados": n_verified, "pares_candidatos": n_pairs,
        "dropped_por_estrato": dict(dropped_by_est),
        "dropped_por_fuente": dict(dropped_by_fuente),
    }
    with open(AUDIT / "dedup_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, indent=2, ensure_ascii=False))

    sig_path.unlink(missing_ok=True)   # regenerable
    print("signatures deleted (regenerable)")


def phase_b():
    from src.splitter import run_split
    run_split(ROOT / "data/corpus/corpus.bin", ROOT / "data/manifest_dedup.jsonl",
              SPLIT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=["a", "b"], required=True)
    args = ap.parse_args()
    (phase_a if args.phase == "a" else phase_b)()
