"""Document-level train/dev split over corpus.bin (src/splitter.py).

Design:

- Deterministic assignment by hashing the manifest's ``sha256``:
  dev if ``hash01(sha) < fraction(stratum)``. Stateless and RNG-free:
  re-running produces the exact same split.
- Per-stratum dev fractions: crawl 5%, wiki 5%, press 10%, literature 15%
  (higher floors on smaller strata for statistical power in dev).
- Materialized as two separate byte streams (``corpus_train.bin`` /
  ``corpus_dev.bin``): ``seq_len=16384`` exceeds the average crawl document
  (2.7 KB), so windows must cross document boundaries — but only within
  their own split. Separate streams ensure zero leakage, zero volume loss,
  and contiguous memmap reads.
- Split manifests (``manifest_{train,dev}.jsonl``) store the cumulative
  offset IN THE NEW STREAM (``offset`` field) so eval/SourceIndex and
  near-dup audits operate directly on each side.
- ``split_stats.json`` records per-stratum counters and aggregate weights
  (byte proportions of the full corpus).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = ["STRATA", "DEV_FRACTIONS", "DEFAULT_FRACTION", "doc_hash01",
           "is_dev", "stratum_of", "split_corpus", "run_split"]

# source -> stratum mapping
STRATA = {
    "culturax-eu": "crawl", "euscrawl": "crawl",
    "euwiki-dump": "wiki", "euwikipedia": "wiki", "txikipedia": "wiki",
    "berria": "prensa", "argia": "prensa", "gara": "prensa",
    "orain": "prensa", "zuzeu": "prensa", "jakin": "prensa",
    "zientzia": "prensa",
    "susa": "literatura", "booktegi": "literatura", "ipuina": "literatura",
}

# Dev fraction per stratum
DEV_FRACTIONS = {"crawl": 0.05, "wiki": 0.05, "prensa": 0.10,
                 "literatura": 0.15}
DEFAULT_FRACTION = 0.05


def doc_hash01(sha256_hex: str) -> float:
    """Deterministic [0, 1) float from the top 64 bits of sha256."""
    return int(sha256_hex[:16], 16) / float(1 << 64)


def is_dev(sha256_hex: str, estrato: str,
           fractions: dict[str, float] | None = None) -> bool:
    fr = (fractions or DEV_FRACTIONS).get(estrato, DEFAULT_FRACTION)
    return doc_hash01(sha256_hex) < fr


def stratum_of(fuente: str) -> str:
    return STRATA.get(fuente, "otros")


@dataclass
class _StratumCounters:
    train_docs: int = 0
    train_bytes: int = 0
    dev_docs: int = 0
    dev_bytes: int = 0
    corpus_bytes: int = 0   # stratum bytes in the FULL corpus

    def as_dict(self) -> dict:
        dev_frac = (self.dev_docs /
                    (self.dev_docs + self.train_docs)) \
            if (self.dev_docs + self.train_docs) else 0.0
        return {"train_docs": self.train_docs,
                "train_bytes": self.train_bytes,
                "dev_docs": self.dev_docs, "dev_bytes": self.dev_bytes,
                "corpus_bytes": self.corpus_bytes,
                "dev_frac_realizada": round(dev_frac, 5)}


def split_corpus(corpus_bin: str | Path, manifest_path: str | Path,
                 out_dir: str | Path,
                 fractions: dict[str, float] | None = None) -> dict:
    """Partition corpus documents into separate train and dev streams.

    Walks the manifest IN ORDER (corpus.bin append order); each document is
    copied intact to its split stream. Returns stats with per-stratum
    counters and aggregate weights (byte shares of the full corpus). Writes
    ``corpus_{train,dev}.bin``, ``manifest_{train,dev}.jsonl``, and
    ``split_stats.json`` into ``out_dir``.
    """
    corpus_bin, manifest_path, out_dir = (Path(corpus_bin), Path(manifest_path),
                                          Path(out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    mm = np.memmap(corpus_bin, dtype=np.uint8, mode="r")

    counters: dict[str, _StratumCounters] = {}
    total_corpus = 0
    src_off = 0          # cumulative offset in the ORIGINAL corpus
    new_off = {"train": 0, "dev": 0}
    partial = False      # manifest with skipped docs (dedup) and orig_offset

    paths = {"train": out_dir / "corpus_train.bin",
             "dev": out_dir / "corpus_dev.bin"}
    mpaths = {"train": out_dir / "manifest_train.jsonl",
              "dev": out_dir / "manifest_dev.jsonl"}
    handles = {k: p.open("wb") for k, p in paths.items()}
    mhandles = {k: p.open("w", encoding="utf-8") for k, p in mpaths.items()}
    try:
        with manifest_path.open("r", encoding="utf-8") as mf:
            for line in mf:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    # corrupt line: cannot determine doc size -> abort
                    # (cumulative offset would become indeterminate)
                    raise ValueError(
                        f"manifest corrupto en el byte de origen {src_off}: "
                        "regenera el manifest antes de partir el corpus")
                nbytes = int(rec.get("bytes", 0))
                if nbytes <= 0:
                    continue
                if "orig_offset" in rec:
                    # partial manifest (e.g., after dedup): read doc from its
                    # explicit original range rather than cumulative offset
                    src_off = int(rec["orig_offset"])
                    partial = True
                fuente = str(rec.get("fuente", "?"))
                estrato = stratum_of(fuente)
                c = counters.setdefault(estrato, _StratumCounters())
                side = "dev" if is_dev(str(rec.get("sha256", "")), estrato,
                                       fractions) else "train"
                raw = bytes(mm[src_off:src_off + nbytes])
                handles[side].write(raw)
                rec["offset"] = new_off[side]
                rec["estrato"] = estrato
                mhandles[side].write(
                    json.dumps(rec, ensure_ascii=False) + "\n")
                new_off[side] += nbytes
                if side == "dev":
                    c.dev_docs += 1
                    c.dev_bytes += nbytes
                else:
                    c.train_docs += 1
                    c.train_bytes += nbytes
                c.corpus_bytes += nbytes
                total_corpus += nbytes
                src_off += nbytes
    finally:
        for h in handles.values():
            h.close()
        for h in mhandles.values():
            h.close()
        mm._mmap.close()  # noqa: SLJ001 — np.memmap has no public close()

    if partial:
        # dedup manifest: covers fewer bytes than the file (skipped docs);
        # only validate that offsets stay within corpus bounds
        if src_off > int(mm.size):
            raise ValueError(
                f"manifest parcial fuera de rango: ultimo offset {src_off} > "
                f"tamaño del corpus {mm.size}")
    elif src_off != int(mm.size):
        raise ValueError(
            f"manifest inconsistente con corpus.bin: manifest cubre "
            f"{src_off} bytes pero el fichero tiene {mm.size}")

    weights = {e: c.corpus_bytes / total_corpus
               for e, c in counters.items() if total_corpus}
    stats = {
        "estratos": {e: c.as_dict() for e, c in sorted(counters.items())},
        "weights": weights,
        "total_corpus_bytes": total_corpus,
        "train_bytes": new_off["train"],
        "dev_bytes": new_off["dev"],
        "fractions": fractions or DEV_FRACTIONS,
    }
    with (out_dir / "split_stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    return stats


def run_split(corpus_bin: str | Path, manifest_path: str | Path,
              out_dir: str | Path,
              fractions: dict[str, float] | None = None) -> dict:
    """Run split_corpus and print a readable summary table."""
    stats = split_corpus(corpus_bin, manifest_path, out_dir, fractions)
    print(f"corpus: {stats['total_corpus_bytes'] / 1e9:.3f} GB -> "
          f"train {stats['train_bytes'] / 1e9:.3f} GB · "
          f"dev {stats['dev_bytes'] / 1e6:.1f} MB")
    print(f"{'stratum':<12}{'train docs':>12}{'dev docs':>10}"
          f"{'dev % docs':>11}{'agg weight':>15}")
    for e, c in stats["estratos"].items():
        print(f"{e:<12}{c['train_docs']:>12,}{c['dev_docs']:>10,}"
              f"{100 * c['dev_frac_realizada']:>10.1f}%"
              f"{stats['weights'][e]:>15.4f}")
    return stats
