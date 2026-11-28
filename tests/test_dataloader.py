"""Tests for src/dataloader.py — byte-level dataset (Phase 2).

Synthetic corpus (~100KB) + synthetic manifest in tmp_path. CPU.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from src.dataloader import (ByteDataset, SourceIndex,
                            WeightedByteRegionSampler, _rand01, collate_byte,
                            get_dataloader)


# ------------------------------------------------------------ synthetic helpers
def make_corpus(tmp_path, n_bytes: int = 100_000, seed: int = 7) -> tuple:
    """Create a synthetic corpus.bin (pseudo-random bytes, mostly in the
    ASCII range like real text) and a matching manifest."""
    rng = np.random.default_rng(seed)
    # "text-like" bytes: 70% printable ASCII + 30% Latin-extended
    alpha = np.concatenate([
        np.arange(32, 127),                 # printable ASCII
        np.array([0xC3, 0xC4, 0xD3, 0xD1, 0xE9, 0xF1, 0xFC]),  # UTF-8 latin
    ])
    data = rng.choice(alpha, size=n_bytes).astype(np.uint8)
    corpus = tmp_path / "corpus.bin"
    corpus.write_bytes(data.tobytes())

    # manifest: 3 sources with known sizes summing to n_bytes
    manifest = tmp_path / "manifest.jsonl"
    plan = [("fuenteA", 30_000), ("fuenteB", 50_000), ("fuenteC", 20_000)]
    with manifest.open("w", encoding="utf-8") as f:
        for fuente, size in plan:
            f.write(json.dumps({"url": f"https://x/{fuente}",
                                "fuente": fuente, "licencia": "CC",
                                "sha256": "0" * 64, "palabras": size // 5,
                                "bytes": size}, ensure_ascii=False) + "\n")
    return str(corpus), str(manifest), plan


# --------------------------------------------------------------------- shapes
def test_shapes_uint8_long(tmp_path):
    corpus, manifest, _ = make_corpus(tmp_path)
    dl = get_dataloader(corpus, seq_len=64, batch_size=4, split="train",
                        samples_per_epoch=8, seed=1)
    x, y = next(iter(dl))
    assert x.shape == (4, 64) and x.dtype == torch.uint8
    assert y.shape == (4, 64) and y.dtype == torch.long


# ------------------------------------------------- y == x shifted by 1
def test_next_byte_shift(tmp_path):
    corpus, _, _ = make_corpus(tmp_path)
    ds = ByteDataset(corpus, seq_len=64, split="train", seed=1,
                     samples_per_epoch=4)
    x, y = ds[0]
    assert torch.equal(y[:-1], x[1:]), "y must be x shifted by 1"


# ------------------------------------------------- representative dev (not tail)
def _dev_start(ds, i):
    """Start position of dev window ``i`` (same formula as __getitem__)."""
    return int(_rand01(ds.seed_dev, i, salt=0) * (ds._max_start + 1))


def test_dev_no_es_la_cola(tmp_path):
    """Dev is no longer the contiguous corpus tail: it samples across the whole corpus."""
    corpus, _, _ = make_corpus(tmp_path, n_bytes=100_000)
    seq = 16
    ds_dev = ByteDataset(corpus, seq, split="dev", split_ratio=0.05, seed=1,
                         samples_per_epoch=300)
    starts = [_dev_start(ds_dev, i) for i in range(len(ds_dev))]
    tail = 95_000  # last 5% (formerly the dev region)
    # positions exist outside the tail and span from start to end
    assert any(s < tail for s in starts)
    assert min(starts) < 10_000 and max(starts) >= tail - seq


def test_dev_muestrea_todas_fuentes(tmp_path):
    """Dev windows are spread across the ENTIRE corpus (all sources)."""
    corpus, manifest, _ = make_corpus(tmp_path, n_bytes=100_000)
    seq = 16
    ds_dev = ByteDataset(corpus, seq, split="dev", split_ratio=0.05, seed=7,
                         samples_per_epoch=600)
    si = SourceIndex.from_manifest(manifest)
    ranges = si.ranges  # A [0,30k), B [30k,80k), C [80k,100k)
    seen = {f: 0 for f in ranges}
    for i in range(len(ds_dev)):
        s = _dev_start(ds_dev, i)
        for f, (a, b) in ranges.items():
            if a <= s < b:
                seen[f] += 1
    assert all(v > 0 for v in seen.values()), \
        f"dev must cover all sources, got {seen}"


def test_dev_determinismo_misma_seed(tmp_path):
    """Same seed -> same dev positions; different seed -> different positions."""
    corpus, _, _ = make_corpus(tmp_path, n_bytes=50_000)
    a = ByteDataset(corpus, 32, split="dev", split_ratio=0.05, seed=42,
                    samples_per_epoch=30)
    b = ByteDataset(corpus, 32, split="dev", split_ratio=0.05, seed=42,
                    samples_per_epoch=30)
    for i in (0, 1, 7, 13, 29):
        assert torch.equal(a[i][0], b[i][0]), f"same seed_dev at index {i}"
    c = ByteDataset(corpus, 32, split="dev", split_ratio=0.05, seed=43,
                    samples_per_epoch=30)
    dif = sum(not torch.equal(a[i][0], c[i][0]) for i in (0, 3, 9))
    assert dif >= 1, "different seed must yield different dev positions"


def test_train_y_dev_usans_seeds_distintas(tmp_path):
    """Train and dev use independent seeds: seed vs seed + 0x9E3779B9."""
    corpus, _, _ = make_corpus(tmp_path, n_bytes=50_000)
    seed = 5
    ds_tr = ByteDataset(corpus, 32, split="train", seed=seed,
                        samples_per_epoch=30)
    ds_dev = ByteDataset(corpus, 32, split="dev", split_ratio=0.05, seed=seed,
                         samples_per_epoch=30)
    assert ds_dev.seed_dev != ds_tr.seed
    assert ds_dev.seed_dev == (seed + 0x9E3779B9) & 0xFFFFFFFFFFFFFFFF
    s_tr = ds_tr._train_position(0)
    s_dev = _dev_start(ds_dev, 0)
    assert s_tr != s_dev


def test_dev_region_cubre_corpus(tmp_path):
    """dev region() no longer reserves the tail: it spans the full corpus."""
    corpus, _, _ = make_corpus(tmp_path, n_bytes=100_000)
    ds_dev = ByteDataset(corpus, 64, split="dev", split_ratio=0.05)
    a, b = ds_dev.region()
    assert a == 0 and b == ds_dev.n


# ------------------------------------------------------------ determinism
def test_determinismo_misma_seed(tmp_path):
    corpus, _, _ = make_corpus(tmp_path)
    a = ByteDataset(corpus, 64, split="train", seed=42, samples_per_epoch=20)
    b = ByteDataset(corpus, 64, split="train", seed=42, samples_per_epoch=20)
    for i in (0, 1, 7, 13, 19):
        xa, ya = a[i]
        xb, yb = b[i]
        assert torch.equal(xa, xb) and torch.equal(ya, yb), \
            f"same seed must yield identical sample at index {i}"

    c = ByteDataset(corpus, 64, split="train", seed=43, samples_per_epoch=20)
    dif = sum(not torch.equal(a[i][0], c[i][0]) for i in (0, 3, 9))
    assert dif >= 1, "different seed must yield different positions"


# ---------------------------------------------------- in-bounds sampling
def test_muestreo_dentro_limites(tmp_path):
    corpus, _, _ = make_corpus(tmp_path, n_bytes=50_000)
    ds = ByteDataset(corpus, 512, split="train", seed=5, samples_per_epoch=100)
    _, end = ds.region()
    for i in range(len(ds)):
        s = ds._train_position(i)
        assert 0 <= s and s + ds.seq_len + 1 <= end


# ------------------------------------------------- num_workers 0 vs 2
def test_num_workers_equivale(tmp_path):
    corpus, _, _ = make_corpus(tmp_path)
    kw = dict(seq_len=64, batch_size=4, split="train", seed=9,
              samples_per_epoch=16, num_workers=0)
    dl0 = get_dataloader(corpus, **kw)
    batch0 = next(iter(dl0))
    assert len(list(iter(dl0))) == 4  # 16 samples / 4 = 4 batches (drop_last)
    kw["num_workers"] = 2
    dl2 = get_dataloader(corpus, **kw)
    batch2 = next(iter(dl2))
    assert batch2[0].shape == batch0[0].shape
    assert batch2[1].shape == batch0[1].shape
    assert batch2[0].dtype == torch.uint8 and batch2[1].dtype == torch.long


# ------------------------------------------------- SourceIndex offsets
def test_source_index_offsets(tmp_path):
    corpus, manifest, plan = make_corpus(tmp_path)
    si = SourceIndex.from_manifest(manifest)
    assert si.total == 100_000
    assert si.ranges["fuenteA"] == (0, 30_000)
    assert si.ranges["fuenteB"] == (30_000, 80_000)
    assert si.ranges["fuenteC"] == (80_000, 100_000)
    assert si.sources() == ["fuenteA", "fuenteB", "fuenteC"]


# -------------------------------------------------------- curriculum
def test_curriculum_fase1_prioriza_simple(tmp_path):
    corpus, manifest, _ = make_corpus(tmp_path)
    si = SourceIndex.from_manifest(manifest)
    order = ["fuenteA", "fuenteB", "fuenteC"]  # complex -> simple
    seq = 128

    def count_in_simple(sampler, n=2000):
        cnt = 0
        for i in range(n):
            s = sampler.sample_position(i)
            if si.ranges["fuenteC"][0] <= s < si.ranges["fuenteC"][1]:
                cnt += 1
        return cnt

    s0 = WeightedByteRegionSampler(si, order, phase=0.0, seq_len=seq,
                                   total_bytes=100_000)
    s1 = WeightedByteRegionSampler(si, order, phase=1.0, seq_len=seq,
                                   total_bytes=100_000)
    c0 = count_in_simple(s0)
    c1 = count_in_simple(s1)
    assert c1 > c0, f"phase 1 must sample the simple source more: c0={c0}, c1={c1}"
    # and phase 0 must prioritize the complex source
    def count_in_a(sampler, n=2000):
        return sum(1 for i in range(n)
                   if si.ranges["fuenteA"][0] <= sampler.sample_position(i)
                   < si.ranges["fuenteA"][1])
    assert count_in_a(s0) > count_in_a(s1)


# ------------------------------------------------- train covers full corpus
def test_curriculum_train_cubre_corpus(tmp_path):
    """With a curriculum sampler and split='train', positions stay within
    the corpus (no reserved dev tail to avoid)."""
    corpus, manifest, _ = make_corpus(tmp_path, n_bytes=50_000)
    si = SourceIndex.from_manifest(manifest)
    order = ["fuenteA", "fuenteB", "fuenteC"]
    sampler = WeightedByteRegionSampler(si, order, phase=1.0, seq_len=128,
                                        total_bytes=50_000)
    ds = ByteDataset(corpus, 128, split="train", split_ratio=0.1, seed=1,
                     samples_per_epoch=200, sampler=sampler)
    max_start = ds._max_start
    for i in range(len(ds)):
        s = ds._train_position(i)
        assert 0 <= s <= max_start and s + ds.seq_len + 1 <= ds.n


# ------------------------------------------------- corpus too small
def test_corpus_demasiado_pequeno(tmp_path):
    corpus, _, _ = make_corpus(tmp_path, n_bytes=100)
    with pytest.raises(ValueError, match="demasiado pequeño"):
        ByteDataset(corpus, seq_len=256, split="train")


# ------------------------------------------------- direct collate
def test_collate_fn(tmp_path):
    corpus, _, _ = make_corpus(tmp_path)
    ds = ByteDataset(corpus, 32, split="train", seed=3, samples_per_epoch=4)
    batch = [ds[i] for i in range(4)]
    x, y = collate_byte(batch)
    assert x.shape == (4, 32) and x.dtype == torch.uint8
    assert y.shape == (4, 32) and y.dtype == torch.long
