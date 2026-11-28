"""Tests for data audit (src/audit.py): LID + MinHash near-dup.

Pre-registered parameters: 5-word shingles, 128 permutations,
Jaccard >= 0.8, LSH 8 bands x 16 rows.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.audit import (BAND_KEYS_BANDS, JACCARD_THRESHOLD, band_keys,
                       extract_paragraph, minhash_signature, shingle_hashes,
                       sig_jaccard)


# ------------------------------------------------------------------ a)
def test_shingle_hashes_normaliza_y_ventanea():
    """5 words per shingle; case/whitespace normalized like dedup.py."""
    t1 = "Kaixo  mundua   berriro hemen gaude eta berriro"
    t2 = "kaixo mundua berriro hemen gaude eta berriro"
    assert list(shingle_hashes(t1)) == list(shingle_hashes(t2))
    # 8 words -> 4 5-word shingles
    assert len(set(shingle_hashes(" ".join(f"w{i}" for i in range(8))))) == 4
    # <5 words -> no shingles
    assert len(shingle_hashes("kaixo mundua")) == 0


def test_minhash_signature_identica_y_jaccard_controlado():
    hA = np.arange(100, dtype=np.uint64)
    hB = np.concatenate([np.arange(12, 100), np.arange(100, 112)]).astype(np.uint64)
    sA, sB = minhash_signature(hA), minhash_signature(hB)
    assert minhash_signature(hA).tolist() == sA.tolist(), "deterministic"
    # |A∩B|=88, |A∪B|=112 -> true J 0.786; 128-perm estimate ~±0.04
    assert abs(sig_jaccard(sA, sB) - 88 / 112) < 0.10
    assert sig_jaccard(sA, sA) == pytest.approx(1.0)
    hC = np.arange(1000, 1200, dtype=np.uint64)
    assert sig_jaccard(sA, minhash_signature(hC)) < 0.05


def test_band_keys_deterministas_y_distintas():
    s = minhash_signature(np.arange(500, dtype=np.uint64))
    k1, k2 = band_keys(s), band_keys(minhash_signature(np.arange(500, dtype=np.uint64)))
    assert k1.tolist() == k2.tolist()
    assert len(k1) == BAND_KEYS_BANDS
    other = band_keys(minhash_signature(np.arange(5000, 5500, dtype=np.uint64)))
    assert k1.tolist() != other.tolist()


def test_extract_paragraph_min_200_determinista():
    doc = "laburra\n\n" + ("parrafo largo " * 40).strip() + "\n\n" + \
          ("otro parrafo tambien largo " * 30).strip()
    p1 = extract_paragraph(doc, rng=np.random.default_rng(7))
    p2 = extract_paragraph(doc, rng=np.random.default_rng(7))
    assert p1 == p2 and len(p1) >= 200


# ------------------------------------------------------------------ b)
def test_near_dup_audit_flaggea_duplicado_no_unico(tmp_path):
    """A dev doc copied from train (J=1) is flagged; a unique one is not."""
    from src.audit import near_dup_audit
    train = tmp_path / "train.bin"
    dev = tmp_path / "dev.bin"
    docs_t = [f"documento de entrenamiento numero {i} " + "hitza " * 30
              for i in range(12)]
    dup = "documento de entrenamiento numero 3 " + "hitza " * 30  # copy
    unique = "texto completamente distinto para el dev " + "beste " * 30
    docs_d = [dup, unique]
    train.write_bytes(("\n\n".join(docs_t) + "\n\n").encode())
    dev.write_bytes(("\n\n".join(docs_d) + "\n\n").encode())
    manifest_t = tmp_path / "mt.jsonl"
    manifest_d = tmp_path / "md.jsonl"
    off = 0
    with manifest_t.open("w") as f:
        for i, d in enumerate(docs_t):
            b = (d + "\n\n").encode()
            f.write(json.dumps({"fuente": "euscrawl" if i < 6 else "berria",
                                "sha256": f"t{i}", "offset": off,
                                "bytes": len(b), "estrato": "crawl"}) + "\n")
            off += len(b)
    off = 0
    with manifest_d.open("w") as f:
        for i, d in enumerate(docs_d):
            b = (d + "\n\n").encode()
            f.write(json.dumps({"fuente": "berria", "sha256": f"d{i}",
                                "offset": off, "bytes": len(b),
                                "estrato": "prensa"}) + "\n")
            off += len(b)

    report = near_dup_audit(train, manifest_t, dev, manifest_d,
                            tmp_path / "sig", workers=2)
    flag_devs = {r["dev_idx"] for r in report["flagged"]}
    assert flag_devs == {0}, f"must flag ONLY the copy: {flag_devs}"
    assert report["dev_docs"] == 2
    assert report["dev_flagged"] == 1
    # the copy crosses sources (euscrawl vs berria)
    assert report["flagged"][0]["cross_source"] is True
    assert JACCARD_THRESHOLD == 0.8


def test_lid_audit_metricas_separadas():
    """Contamination (top-label != eu) separated from calibration (p < 0.85)."""
    from src.audit import lid_audit
    paragraphs = ["eu puro largo " * 20] * 3 + ["texto en castellano puro " * 20]
    labels = [("__label__eu", 0.72), ("__label__eu", 0.99),
              ("es", 0.90), ("__label__es", 0.99)]
    it = iter(labels)

    def fake_predict(text):
        return next(it)

    rep = lid_audit(paragraphs, fake_predict)
    assert rep["n"] == 4
    assert rep["top_label_not_eu"] == 2          # "es" and "__label__es"
    assert rep["p_eu_below_085"] == 1            # 0.72 (pure eu)
    assert rep["contamination_rate"] == pytest.approx(0.5)


def test_sample_paragraphs_proporcional_y_determinista(tmp_path):
    """Byte-weighted sampling: larger docs are sampled more often; deterministic."""
    from src.audit import sample_paragraphs
    big = ("parrafo grande de euskera " * 30).strip()      # ~810 chars
    small = ("txikia " * 10).strip()
    blob = (big + "\n\n" + small).encode()
    corpus = tmp_path / "c.bin"
    corpus.write_bytes(blob)
    manifest = tmp_path / "m.jsonl"
    manifest.write_text(json.dumps({
        "url": "x", "fuente": "susa", "licencia": "t", "sha256": "a" * 64,
        "palabras": 5, "bytes": len(blob), "estrato": "literatura"}) + "\n")
    p1, e1 = sample_paragraphs(corpus, manifest, n=3, seed=1)
    p2, e2 = sample_paragraphs(corpus, manifest, n=3, seed=1)
    assert p1 == p2 and e1 == e2, "deterministic"
    assert len(p1) == 3 and all(x == big for x in p1), "only the paragraph >= 200 chars"
    assert e1 == ["literatura"] * 3


def test_near_dup_interno_control_positivo_inyeccion(tmp_path):
    """Positive control for skip_self mode: an injected duplicate inside dev
    itself must be flagged despite self-exclusion; unique docs and self-matches
    must not count. A clean 0/113,215 result is only credible if the detector
    proves it catches injected duplicates."""
    from src.audit import near_dup_audit
    base = " ".join(f"w{i}" for i in range(200))    # 200 words -> 196 shingles
    near = " ".join([f"w{i}" for i in range(100)] + ["ALDATUA"] +
                   [f"w{i}" for i in range(101, 200)])           # J~0.97 (recall ~100%)
    docs_d = [base,                                # original (idx 0)
              base,                                # injected EXACT copy (idx 1)
              near,                                # real near-dup (idx 2)
              "erabat bestelako testu luzea hemen " + "oinberri " * 40]  # unique (idx 3)
    dev = tmp_path / "dev.bin"
    dev.write_bytes(("\n\n".join(docs_d) + "\n\n").encode())
    manifest = tmp_path / "md.jsonl"
    off = 0
    with manifest.open("w") as f:
        for i, d in enumerate(docs_d):
            b = (d + "\n\n").encode()
            f.write(json.dumps({"fuente": "euscrawl", "sha256": f"d{i}",
                                "offset": off, "bytes": len(b),
                                "estrato": "crawl"}) + "\n")
            off += len(b)
    rep = near_dup_audit(dev, manifest, dev, manifest,
                         tmp_path / "sig", workers=1, skip_self=True)
    devs_con_dup = {r["dev_idx"] for r in rep["flagged"]}
    # exact copy (idx 1) and near-dup (idx 2) against idx 0 must be flagged;
    # unique doc (idx 3) must not; and NO result may be a self-match
    assert devs_con_dup == {0, 1, 2}, f"detector must catch injected dup: {devs_con_dup}"
    for r in rep["flagged"]:
        assert r["dev_idx"] != r["train_idx"], "self-match must not slip through"
