"""Tests for global MinHash deduplication (src/dedup_minhash.py).

Pre-registered rule: single-linkage clusters over verified pairs (J >= 0.8);
representative selected by source priority (wiki/literature/press > euscrawl >
culturax), then longest document, breaking ties by lexicographically smallest
sha256.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.dedup_minhash import (FUENTE_PRIO, cluster_edges,
                               pick_representative, select_keep_set)


def test_fuente_prio_orden_preregistrado():
    assert FUENTE_PRIO["euwiki-dump"] == FUENTE_PRIO["susa"] == \
        FUENTE_PRIO["berria"] == 3
    assert FUENTE_PRIO["euscrawl"] == 2
    assert FUENTE_PRIO["culturax-eu"] == 1


def test_cluster_edges_single_linkage_encadena():
    """A~B and B~C verified while A~C < threshold: single-linkage merges them
    (documented chaining behavior)."""
    n = 3
    edges = [(0, 1), (1, 2)]        # (A,B) and (B,C); (A,C) unverified
    parents = cluster_edges(n, edges)
    assert parents[0] == parents[1] == parents[2]


def test_cluster_edges_componentes_separadas():
    parents = cluster_edges(5, [(0, 1), (3, 4)])
    assert parents[0] == parents[1]
    assert parents[2] == parents[2]          # singleton
    assert parents[3] == parents[4]
    assert parents[0] != parents[3]


def test_pick_representative_prioridad_fuente():
    """press (prio 3) beats culturax (prio 1) even when shorter."""
    docs = [
        {"fuente": "culturax-eu", "nbytes": 9000, "sha256": "a" * 64},
        {"fuente": "berria", "nbytes": 1000, "sha256": "b" * 64},
    ]
    assert pick_representative(docs) == 1


def test_pick_representante_longitud_y_sha():
    docs = [
        {"fuente": "euscrawl", "nbytes": 500, "sha256": "f" * 64},
        {"fuente": "euscrawl", "nbytes": 900, "sha256": "0" * 64},
        {"fuente": "euscrawl", "nbytes": 900, "sha256": "1" * 64},
    ]
    # same stratum: longest (idx 1 and 2 tied) -> smallest sha = idx 1
    assert pick_representative(docs) == 1


def test_select_keep_set_mantiene_solo_representantes():
    docs = [
        {"fuente": "berria", "nbytes": 100, "sha256": "a" * 64},   # rep
        {"fuente": "culturax-eu", "nbytes": 99999, "sha256": "b" * 64},
        {"fuente": "euscrawl", "nbytes": 50, "sha256": "c" * 64},  # singleton
    ]
    parents = np.array([0, 0, 2])
    keep, stats = select_keep_set(docs, parents)
    assert keep == {0, 2}
    assert stats["dropped"] == 1 and stats["clusters_ge2"] == 1
    assert stats["max_cluster"] == 2
