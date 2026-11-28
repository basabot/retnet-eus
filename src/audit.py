"""Data quality audit (src/audit.py): LID + MinHash near-duplicate detection.

Fixed audit parameters:
  - LID: paragraphs >=200 chars, byte-proportional document sampling;
    reports top-label != eu (contamination, 3% gate) and p(eu) < 0.85
    (calibration variance, informational) separately.
  - MinHash: 5-word shingles (lowercase + collapsed whitespace, matching
    dedup.py normalization), 128 permutations, signature Jaccard >= 0.8;
    LSH 8 bands x 16 rows (collision threshold ~0.82).
    Full train index (non-sampled): the dev-vs-train rate determines
    holdout validity (2% gate).

Low-RAM design (5 GB machine): signatures live in disk-backed .npy memmaps;
the band index is resolved via binary search (searchsorted) over sorted
arrays without giant dicts.
"""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np

__all__ = ["NUM_PERMS", "BAND_KEYS_BANDS", "JACCARD_THRESHOLD",
           "shingle_hashes", "minhash_signature", "sig_jaccard",
           "band_keys", "extract_paragraph", "lid_audit",
           "sample_paragraphs", "near_dup_audit", "load_manifest_arrays"]

NUM_PERMS = 128
SHINGLE_WORDS = 5
BAND_KEYS_BANDS = 8
ROWS_PER_BAND = 16
JACCARD_THRESHOLD = 0.8
CONTAMINATION_GATE = 0.03     # 3% contamination gate
NEARDUP_GATE = 0.02           # 2% near-duplicate gate

# Deterministic permutations (multiplicative universal hashing mod 2^64,
# natural uint64 overflow). Fixed seed: reproducible across processes.
_RNG = np.random.default_rng(20260828)
_PERM_A = (_RNG.integers(1, 2**63, NUM_PERMS).astype(np.uint64) << np.uint64(1)) | np.uint64(1)
_PERM_B = _RNG.integers(1, np.iinfo(np.uint64).max, NUM_PERMS, dtype=np.uint64)

_M31 = np.uint64(1000003)
_SPLITMASK = ~np.uint64(0)

# Worker context (set before fork; child processes inherit via COW)
_CTX: dict = {}


def _crc32(w: str) -> int:
    return zlib.crc32(w.encode("utf-8", "ignore"))


def shingle_hashes(text: str) -> np.ndarray:
    """5-word shingles -> deterministic uint64 hashes.

    Identical normalization to dedup.normalize_for_hash: lowercase and
    collapsed whitespace (implicit in split/windowing).
    """
    words = text.lower().split()
    n = len(words)
    if n < SHINGLE_WORDS:
        return np.empty(0, dtype=np.uint64)
    wc = np.array([_crc32(w) for w in words], dtype=np.uint64)
    m = n - SHINGLE_WORDS + 1
    h = np.zeros(m, dtype=np.uint64)
    for k in range(SHINGLE_WORDS):
        h = h * _M31 + wc[k:k + m]     # uint64 overflow = mod 2^64
    return h


def minhash_signature(hashes: np.ndarray) -> np.ndarray | None:
    """128-uint64 MinHash signature; None if there are no shingles."""
    if hashes.size == 0:
        return None
    sig = np.full(NUM_PERMS, np.iinfo(np.uint64).max, dtype=np.uint64)
    for i in range(0, hashes.size, 4096):
        chunk = hashes[i:i + 4096]
        # (128, c) = a[:,None]*chunk[None,:] + b[:,None]  (mod 2^64)
        vals = _PERM_A[:, None] * chunk[None, :] + _PERM_B[:, None]
        np.minimum(sig, vals.min(axis=1), out=sig)
    return sig


def sig_jaccard(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(a == b))


def _mix64(x: np.ndarray) -> np.ndarray:
    """Vectorized uint64 SplitMix64 finalizer."""
    x = np.asarray(x, dtype=np.uint64).copy()
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def band_keys(sig: np.ndarray, bands: int = BAND_KEYS_BANDS) -> np.ndarray:
    """(128,) -> (bands,) uint64: one key per band (16 rows/band)."""
    m = np.asarray(sig, dtype=np.uint64).reshape(bands, ROWS_PER_BAND)
    mixed = _mix64(m)
    out = np.zeros(bands, dtype=np.uint64)
    for c in range(ROWS_PER_BAND):        # polynomial accumulation per row
        out = out * np.uint64(0x100000001B3) + mixed[:, c]
    return out


def _band_key_batch(sigs2d: np.ndarray, band: int) -> np.ndarray:
    """Keys for a single band across many signatures (N, 128) -> (N,)."""
    cols = sigs2d[:, band * ROWS_PER_BAND:(band + 1) * ROWS_PER_BAND]
    mixed = _mix64(cols)
    out = np.zeros(cols.shape[0], dtype=np.uint64)
    for c in range(ROWS_PER_BAND):
        out = out * np.uint64(0x100000001B3) + mixed[:, c]
    return out


def extract_paragraph(doc: str, rng: np.random.Generator) -> str:
    """Pick one random paragraph >=200 chars (deterministic via rng)."""
    elig = [p.strip() for p in doc.split("\n\n") if len(p.strip()) >= 200]
    if not elig:
        return ""
    return elig[int(rng.integers(0, len(elig)))]


def lid_audit(paragraphs: list[str], predict_fn, estratos: list[str] | None = None) -> dict:
    """LID metrics reporting contamination and calibration separately.

    ``predict_fn(text) -> (top_label, p_eu)``.
    """
    n = len(paragraphs)
    top_not_eu = below = 0
    p_eus: list[float] = []
    per_est: dict[str, dict[str, int]] = {}
    for i, p in enumerate(paragraphs):
        label, p_eu = predict_fn(p)
        top = str(label).replace("__label__", "")
        bad = top != "eu"
        top_not_eu += bad
        below += p_eu < 0.85
        p_eus.append(float(p_eu))
        if estratos is not None:
            e = estratos[i] if i < len(estratos) else "?"
            d = per_est.setdefault(e, {"n": 0, "top_not_eu": 0,
                                       "p_below_085": 0})
            d["n"] += 1
            d["top_not_eu"] += bad
            d["p_below_085"] += p_eu < 0.85
    arr = np.array(p_eus) if p_eus else np.array([0.0])
    return {
        "n": n,
        "top_label_not_eu": top_not_eu,
        "contamination_rate": top_not_eu / n if n else 0.0,
        "p_eu_below_085": below,
        "calibration_below_085_rate": below / n if n else 0.0,
        "p_eu_mean": float(arr.mean()), "p_eu_median": float(np.median(arr)),
        "p_eu_p10": float(np.percentile(arr, 10)),
        "per_estrato": per_est,
        "gate_contaminacion_3pct": (top_not_eu / n if n else 0.0) > CONTAMINATION_GATE,
    }


def load_manifest_arrays(manifest_path: str | Path) -> dict:
    """Load split-manifest fields into arrays: offsets, bytes, fuentes, estratos."""
    offs, nb, fuentes, estratos = [], [], [], []
    with open(manifest_path, encoding="utf-8") as f:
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
            offs.append(int(r.get("offset", 0)))
            nb.append(b)
            fuentes.append(str(r.get("fuente", "?")))
            estratos.append(str(r.get("estrato", "?")))
    return {"offsets": np.array(offs, dtype=np.uint64),
            "nbytes": np.array(nb, dtype=np.uint64),
            "fuentes": fuentes, "estratos": estratos}


def sample_paragraphs(corpus_bin: str | Path, manifest_full: str | Path,
                      n: int = 2000, seed: int = 20260828,
                      min_chars: int = 200) -> tuple[list[str], list[str]]:
    """Sample n paragraphs from docs selected proportionally to corpus bytes.

    Returns (paragraphs, strata). Docs without an eligible paragraph are
    skipped (byte-proportional sampling preserves representation; retries
    up to 3n attempts to collect n paragraphs).
    """
    mm = np.memmap(corpus_bin, dtype=np.uint8, mode="r")
    cum, fuentes = [], []
    estratos_by_idx = []
    with open(manifest_full, encoding="utf-8") as f:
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
            cum.append(b)
            fuentes.append(str(r.get("fuente", "?")))
            estratos_by_idx.append(r.get("estrato") or "?")
    cum = np.cumsum(np.array(cum, dtype=np.int64))
    total = int(cum[-1])
    from src.splitter import stratum_of
    rng = np.random.default_rng(seed)
    paras: list[str] = []
    ests: list[str] = []
    for i in range(3 * n):
        if len(paras) >= n:
            break
        pos = int(rng.integers(0, total))
        idx = int(np.searchsorted(cum, pos, side="right"))
        o, b = int(cum[idx] - (cum[idx] - cum[idx - 1]) if idx else pos), 0
        start = int(cum[idx - 1]) if idx else 0
        raw = bytes(mm[start:int(cum[idx])])
        doc = raw.decode("utf-8", "ignore")
        p = extract_paragraph(doc, np.random.default_rng(seed + i))
        if len(p) >= min_chars:
            paras.append(p)
            ests.append(stratum_of(fuentes[idx]))
    mm._mmap.close()  # noqa: SLJ001
    return paras, ests


# ---------------------------------------------------------------- MinHash
def _signature_chunk(args):
    """Worker: compute signatures for docs [start, end) into shared .npy (r+)."""
    start, end = args
    sig_path, corpus_path = _CTX["sig_path"], _CTX["corpus_path"]
    offsets, nbytes = _CTX["offsets"], _CTX["nbytes"]
    mm = np.memmap(corpus_path, dtype=np.uint8, mode="r")
    sigs = np.load(sig_path, mmap_mode="r+")
    empty = 0
    for i in range(start, end):
        raw = bytes(mm[int(offsets[i]):int(offsets[i]) + int(nbytes[i])])
        h = shingle_hashes(raw.decode("utf-8", "ignore"))
        s = minhash_signature(h)
        if s is None:
            empty += 1
            sigs[i] = 0        # invalid row (band keys 0; excluded separately)
        else:
            sigs[i] = s
    return empty


def _compute_signatures(corpus_path, arrays, sig_path, n, workers):
    sigs = np.lib.format.open_memmap(str(sig_path), mode="w+",
                                     dtype=np.uint64, shape=(n, NUM_PERMS))
    sigs[:] = 0
    sigs.flush()
    del sigs
    _CTX["sig_path"] = str(sig_path)
    _CTX["corpus_path"] = str(corpus_path)
    _CTX["offsets"] = arrays["offsets"]
    _CTX["nbytes"] = arrays["nbytes"]
    chunks = [(a, min(a + 50_000, n)) for a in range(0, n, 50_000)]
    empty = 0
    if workers > 1 and n > 50_000:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(workers) as pool:
            for e in pool.imap_unordered(_signature_chunk, chunks):
                empty += e
    else:
        for c in chunks:
            empty += _signature_chunk(c)
    return empty


def near_dup_audit(train_bin, manifest_train, dev_bin, manifest_dev,
                   workdir, workers: int = 8, top_matches_per_dev: int = 20,
                   skip_self: bool = False) -> dict:
    """Full MinHash-LSH index over train; query with all dev documents.

    With ``skip_self=True`` (and train == dev), measures internal near-dups
    by excluding trivial self-matches (J = 1.0).
    Returns the audit report: dev docs with Jaccard >= 0.8 against train
    (2% gate), cross-source and per-stratum breakdowns; also writes
    ``neardup_flagged.jsonl`` and ``neardup_report.json`` in ``workdir``.
    """
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    at = load_manifest_arrays(manifest_train)
    ad = load_manifest_arrays(manifest_dev)
    nt, nd = len(at["nbytes"]), len(ad["nbytes"])

    print(f"minhash: {nt:,} train docs, {nd:,} dev docs, {workers} workers")
    et = _compute_signatures(train_bin, at, workdir / "sig_train.npy", nt, workers)
    ed = _compute_signatures(dev_bin, ad, workdir / "sig_dev.npy", nd, workers)
    st = np.load(workdir / "sig_train.npy", mmap_mode="r")
    sd = np.load(workdir / "sig_dev.npy", mmap_mode="r")

    # valid docs = those with shingles (a non-zero row is not guaranteed, so
    # empty docs are counted separately and excluded via null-signature mask)
    valid_t = np.ones(nt, dtype=bool)
    valid_d = np.ones(nd, dtype=bool)
    print(f"docs without shingles: train {et:,} · dev {ed:,} (excluded)")

    # --- per-band candidates: searchsorted over sorted train keys ---
    # (chunked: NEVER materialize the full signature matrix in RAM)
    cand: dict[int, set[int]] = {}
    for band in range(BAND_KEYS_BANDS):
        kt = np.empty(nt, dtype=np.uint64)
        kd = np.empty(nd, dtype=np.uint64)
        for a in range(0, nt, 100_000):
            kt[a:a + 100_000] = _band_key_batch(
                np.asarray(st[a:min(a + 100_000, nt)]), band)
        for a in range(0, nd, 100_000):
            kd[a:a + 100_000] = _band_key_batch(
                np.asarray(sd[a:min(a + 100_000, nd)]), band)
        order = np.argsort(kt, kind="stable")
        sk = kt[order]
        lo = np.searchsorted(sk, kd, side="left")
        hi = np.searchsorted(sk, kd, side="right")
        for j in np.nonzero(hi > lo)[0]:
            hits = order[lo[j]:hi[j]]
            cand.setdefault(int(j), set()).update(int(x) for x in hits)
        print(f"  band {band + 1}/{BAND_KEYS_BANDS}: "
              f"{len(cand):,} dev docs with candidates")

    # --- signature Jaccard verification ---
    flagged: list[dict] = []
    dev_hit: set[int] = set()
    for j, cands in sorted(cand.items()):
        dj = np.asarray(sd[j])
        best = None
        matches = []
        for t in cands:
            if skip_self and t == j:
                continue
            jt = sig_jaccard(dj, np.asarray(st[t]))
            if jt >= JACCARD_THRESHOLD:
                matches.append((int(t), jt))
                if best is None or jt > best[1]:
                    best = (int(t), jt)
        if not matches:
            continue
        dev_hit.add(j)
        matches.sort(key=lambda x: -x[1])
        for t, jt in matches[:top_matches_per_dev]:
            flagged.append({
                "dev_idx": j, "train_idx": t, "jaccard": round(jt, 4),
                "fuente_dev": ad["fuentes"][j], "fuente_train": at["fuentes"][t],
                "estrato_dev": ad["estratos"][j],
                "cross_source": ad["fuentes"][j] != at["fuentes"][t],
            })

    n_valid_dev = nd - ed
    rate = len(dev_hit) / n_valid_dev if n_valid_dev else 0.0
    cross_pairs = sum(1 for r in flagged if r["cross_source"])
    per_est: dict[str, int] = {}
    for j in dev_hit:
        e = ad["estratos"][j]
        per_est[e] = per_est.get(e, 0) + 1
    report = {
        "train_docs": nt, "dev_docs": nd,
        "train_sin_shingles": et, "dev_sin_shingles": ed,
        "dev_validos": n_valid_dev,
        "dev_flagged": len(dev_hit),
        "dev_flagged_rate": rate,
        "gate_neardup_2pct": rate > NEARDUP_GATE,
        "pares_cross_source": cross_pairs,
        "pares_totales": len(flagged),
        "cross_source_share": cross_pairs / len(flagged) if flagged else 0.0,
        "por_estrato": per_est,
        "flagged": flagged,
    }
    with (workdir / "neardup_flagged.jsonl").open("w", encoding="utf-8") as f:
        for r in flagged:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    slim = {k: v for k, v in report.items() if k != "flagged"}
    with (workdir / "neardup_report.json").open("w", encoding="utf-8") as f:
        json.dump(slim, f, ensure_ascii=False, indent=2)
    return report
