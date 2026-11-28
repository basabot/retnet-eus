"""Tests for document-level train/dev splitting (src/splitter.py).

Pre-registered split: hash assignment from manifest sha256, per-stratum dev
fractions (crawl 5%, wiki 5%, prensa 10%, literatura 15%), materialized into
two separate byte streams.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from src.splitter import (DEV_FRACTIONS, STRATA, doc_hash01, is_dev,
                          split_corpus, stratum_of)


def _make_corpus(tmp_path: Path, n_docs: int = 10, fuente: str = "susa"):
    """Synthetic corpus of n_docs with ordered manifest and real sha256 hashes."""
    root = tmp_path / "orig"
    root.mkdir()
    blob = bytearray()
    manifest = root / "manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as mf:
        for i in range(n_docs):
            text = f"doc {i} " + "kaixo " * (20 + i) + "\n"
            raw = text.encode("utf-8")
            mf.write(json.dumps({
                "url": f"synthetic/{i}", "fuente": fuente,
                "licencia": "test",
                "sha256": hashlib.sha256(raw).hexdigest(),
                "palabras": 5, "bytes": len(raw),
            }) + "\n")
            blob.extend(raw)
    corpus = root / "corpus.bin"
    corpus.write_bytes(bytes(blob))
    return corpus, manifest


# ------------------------------------------------------------------ a)
def test_doc_hash01_determinista_y_uniforme():
    """Same sha -> same value; roughly uniform distribution in [0, 1)."""
    sha = hashlib.sha256(b"hola").hexdigest()
    assert doc_hash01(sha) == doc_hash01(sha)
    assert 0.0 <= doc_hash01(sha) < 1.0
    vals = [doc_hash01(hashlib.sha256(f"d{i}".encode()).hexdigest())
            for i in range(1000)]
    assert 0.4 < sum(v < 0.5 for v in vals) / 1000 < 0.6


def test_is_dev_extremos_y_fraccion():
    """Fraction 0 -> never dev; 1 -> always dev; ~15% with fraction 0.15."""
    shas = [hashlib.sha256(f"doc-{i}".encode()).hexdigest() for i in range(1000)]
    assert not any(is_dev(s, "literatura", {"literatura": 0.0}) for s in shas)
    assert all(is_dev(s, "literatura", {"literatura": 1.0}) for s in shas)
    n_dev = sum(is_dev(s, "literatura", {"literatura": 0.15}) for s in shas)
    assert 70 <= n_dev <= 230, f"expected ~150, got {n_dev}"


def test_stratum_of_cubre_fuentes_reales():
    assert stratum_of("culturax-eu") == "crawl"
    assert stratum_of("euscrawl") == "crawl"
    assert stratum_of("euwiki-dump") == "wiki"
    assert stratum_of("berria") == "prensa" and stratum_of("argia") == "prensa"
    assert stratum_of("susa") == "literatura" == stratum_of("booktegi")
    assert DEV_FRACTIONS == {"crawl": 0.05, "wiki": 0.05,
                             "prensa": 0.10, "literatura": 0.15}


# ------------------------------------------------------------------ b)
def test_split_corpus_materializa_y_reparte(tmp_path):
    """fraction 1.0 -> all to dev; 0.0 -> all to train; contents and
    offsets of split manifests match."""
    corpus, manifest = _make_corpus(tmp_path, n_docs=6, fuente="booktegi")
    out = tmp_path / "split"
    stats = split_corpus(corpus, manifest, out,
                         fractions={"literatura": 0.0})
    train_bin, dev_bin = out / "corpus_train.bin", out / "corpus_dev.bin"
    assert train_bin.exists() and dev_bin.exists()
    # 0.0 -> 0 dev docs; all bytes go to train
    assert stats["estratos"]["literatura"]["dev_docs"] == 0
    assert stats["estratos"]["literatura"]["train_docs"] == 6
    assert train_bin.stat().st_size == corpus.stat().st_size
    assert dev_bin.stat().st_size == 0

    # now all to dev (fraction 1.0): content and offset roundtrip
    out2 = tmp_path / "split2"
    stats2 = split_corpus(corpus, manifest, out2,
                          fractions={"literatura": 1.0})
    t2, d2 = out2 / "corpus_train.bin", out2 / "corpus_dev.bin"
    assert t2.stat().st_size == 0
    assert d2.read_bytes() == corpus.read_bytes()
    mdev = [json.loads(l) for l in
            (out2 / "manifest_dev.jsonl").read_text().splitlines() if l.strip()]
    assert len(mdev) == 6
    off = 0
    raw = corpus.read_bytes()
    for i, rec in enumerate(mdev):
        assert rec["offset"] == off, "cumulative offsets in the new stream"
        frag = d2.read_bytes()[rec["offset"]:rec["offset"] + rec["bytes"]]
        assert b"doc %d " % i in frag
        off += rec["bytes"]
    assert stats2["estratos"]["literatura"]["dev_docs"] == 6


def test_split_corpus_split_real(tmp_path):
    """With default fractions, docs are routed by hash; total byte count
    is conserved (train + dev == original)."""
    corpus, manifest = _make_corpus(tmp_path, n_docs=200, fuente="euscrawl")
    out = tmp_path / "split"
    stats = split_corpus(corpus, manifest, out)  # crawl 5%
    total_out = ((out / "corpus_train.bin").stat().st_size
                 + (out / "corpus_dev.bin").stat().st_size)
    assert total_out == corpus.stat().st_size, "no bytes lost or duplicated"
    n_dev = stats["estratos"]["crawl"]["dev_docs"]
    assert 1 <= n_dev <= 25, f"expected ~10 of 200, got {n_dev}"
    # aggregate weights equal full-corpus byte proportions
    assert stats["weights"] == pytest.approx({"crawl": 1.0})
    assert sum(stats["weights"].values()) == pytest.approx(1.0)


def test_split_corpus_fuente_desconocida_usa_default(tmp_path):
    corpus, manifest = _make_corpus(tmp_path, n_docs=4, fuente="desconocida")
    stats = split_corpus(corpus, manifest, tmp_path / "split",
                         fractions={"crawl": 1.0})  # default = 0.05, not 1.0
    assert stats["estratos"]["otros"]["train_docs"] + \
        stats["estratos"]["otros"]["dev_docs"] == 4


def test_split_corpus_manifest_parcial_con_orig_offset(tmp_path):
    """Dedup manifest (skipped docs): explicit orig_offset yields exact byte
    ranges; completeness check relaxes to an upper bound."""
    import hashlib as _h
    docs = [(f"doc {i} " + "kaixo " * (10 + i)).encode() for i in range(6)]
    blob = b"".join(docs)
    orig = tmp_path / "orig"
    orig.mkdir()
    (orig / "corpus.bin").write_bytes(blob)
    # partial manifest: docs 0, 2, and 4 with their original byte offsets
    offs, o = [], 0
    for d in docs:
        offs.append(o)
        o += len(d)
    m = orig / "manifest_dedup.jsonl"
    with m.open("w", encoding="utf-8") as f:
        for i in (0, 2, 4):
            f.write(json.dumps({
                "url": f"syn/{i}", "fuente": "susa", "licencia": "t",
                "sha256": _h.sha256(docs[i]).hexdigest(),
                "palabras": 3, "bytes": len(docs[i]),
                "orig_offset": offs[i]}) + "\n")
    out = tmp_path / "split"
    stats = split_corpus(orig / "corpus.bin", m, out,
                         fractions={"literatura": 1.0})
    esperado = docs[0] + docs[2] + docs[4]
    assert (out / "corpus_dev.bin").read_bytes() == esperado, \
        "docs must be read from their original byte ranges, not cumulative offsets"
    assert stats["total_corpus_bytes"] == len(esperado)
