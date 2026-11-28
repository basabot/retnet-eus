"""Global MinHash deduplication: clustering and representative selection.

Rules:
  - Single-linkage clusters over verified edges (signature Jaccard >= 0.8);
    transitive chaining (A~B~C with A!~C) is a known trade-off, so the
    maximum cluster size is reported.
  - Cluster representative priority:
    wiki/literature/press (3) > euscrawl (2) > culturax-eu (1);
    ties broken by longest document (bytes), then lexicographically
    smallest sha256.
"""
from __future__ import annotations

import numpy as np

__all__ = ["FUENTE_PRIO", "cluster_edges", "pick_representative",
           "select_keep_set"]

FUENTE_PRIO = {
    "euwiki-dump": 3, "euwikipedia": 3, "txikipedia": 3,
    "susa": 3, "booktegi": 3, "ipuina": 3,
    "berria": 3, "argia": 3, "gara": 3, "orain": 3, "zuzeu": 3,
    "jakin": 3, "zientzia": 3,
    "euscrawl": 2,
    "culturax-eu": 1,
}
_DEFAULT_PRIO = 3


def cluster_edges(n: int, edges) -> np.ndarray:
    """Union-find (with path compression) over verified edges.

    Returns final parent roots (canonical root per component). Pure Python
    over (i, j) edges for n docs.
    """
    parent = list(range(n))

    def find(x: int) -> int:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:      # path compression
            parent[x], x = root, parent[x]
        return root

    for i, j in edges:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri
    return np.array([find(i) for i in range(n)], dtype=np.int64)


def _doc_key(doc: dict) -> tuple:
    prio = FUENTE_PRIO.get(doc["fuente"], _DEFAULT_PRIO)
    return (-prio, -int(doc["nbytes"]), str(doc["sha256"]))


def pick_representative(docs: list[dict]) -> int:
    """Index of the cluster representative.

    Order: highest source priority -> most bytes -> smallest sha256.
    """
    return min(range(len(docs)), key=lambda i: _doc_key(docs[i]))


def select_keep_set(docs: list[dict], parents: np.ndarray) -> tuple[set, dict]:
    """Set of doc indices to keep (1 representative per cluster) + stats."""
    clusters: dict[int, list[int]] = {}
    for i, r in enumerate(parents.tolist()):
        clusters.setdefault(r, []).append(i)
    keep: set[int] = set()
    sizes = [len(m) for m in clusters.values()]
    for root, members in clusters.items():
        keep.add(members[pick_representative([docs[i] for i in members])])
    stats = {
        "clusters_total": len(clusters),
        "clusters_ge2": sum(1 for s in sizes if s >= 2),
        "max_cluster": max(sizes) if sizes else 0,
        "dropped": len(docs) - len(keep),
    }
    return keep, stats
