"""RETNET-EUS Phase 2 — byte-level dataloader over ``corpus.bin``.

Reads ``corpus.bin`` (continuous stream of uint8 bytes) via ``numpy.memmap`` so
the corpus is never materialized in RAM. Yields next-byte prediction batches
``(x, y)`` where ``x`` is ``uint8 [B, L]`` and ``y`` is ``long [B, L]`` shifted
by 1 (``y[i, :-1] == x[i, 1:]``).

Train/dev sampling: representative random sampling — both train and dev draw
deterministic random offsets across the entire corpus (when using a single
binary file) rather than a contiguous tail holdout. Dev uses an independent
seed (``seed_dev = seed + 0x9E3779B9``) and ``split_ratio`` controls the number
of dev windows per epoch (as a fraction of the corpus, or overridden by
``samples_per_epoch``).

Deterministic sampling: start positions are derived from ``(seed, index)`` via
a stateless splitmix64 PRNG — identical seed yields identical positions,
independent of ``num_workers`` (no shared mutable RNG state across workers).

Curriculum scheduling (complex texts first, simpler texts last):
:class:`WeightedByteRegionSampler` weights source byte regions by phase
``t in [0, 1]`` (0 = complex sources early, 1 = simpler sources late). Epoch
annealing is driven by ``src/train.py``; this module provides the sampler.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

__all__ = ["ByteDataset", "SourceIndex", "WeightedByteRegionSampler",
           "collate_byte", "get_dataloader"]

_PRIME = 0x9E3779B97F4A7C15


def _splitmix64(x: int) -> int:
    """Stateless deterministic 64-bit PRNG (full avalanche)."""
    x = (x + _PRIME) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def _rand01(seed: int, i: int, salt: int) -> float:
    """Deterministic uniform sample in [0, 1) from (seed, i, salt)."""
    return (_splitmix64(seed ^ (i * _PRIME) ^ (salt * 0x9E3779B97F4A7C15))
            % 10_000_000) / 10_000_000.0


class SourceIndex:
    """Per-source byte ranges reconstructed from the corpus manifest.

    The manifest is written in monotonic append order matching ``corpus.bin``,
    so accumulating the ``bytes`` field yields ``fuente -> (byte_start, byte_end)``.
    Used for curriculum weighting and source-coverage reporting.
    """

    def __init__(self, ranges: dict[str, tuple[int, int]], total: int) -> None:
        self.ranges = ranges      # source -> (start, end)
        self.total = total        # total accumulated bytes

    @classmethod
    def from_manifest(cls, manifest_path: str | Path) -> "SourceIndex":
        manifest_path = Path(manifest_path)
        ranges: dict[str, tuple[int, int]] = {}
        offset = 0
        with manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue  # skip malformed JSONL line defensively
                fuente = str(d.get("fuente", "?"))
                nbytes = int(d.get("bytes", 0))
                if nbytes <= 0:
                    continue
                if fuente not in ranges:
                    ranges[fuente] = (offset, offset + nbytes)
                else:
                    start, _ = ranges[fuente]
                    ranges[fuente] = (start, offset + nbytes)
                offset += nbytes
        return cls(ranges, offset)

    def sources(self) -> list[str]:
        return sorted(self.ranges)

    def __repr__(self) -> str:
        return (f"SourceIndex(total={self.total:,} bytes, "
                f"sources={len(self.ranges)})")


class WeightedByteRegionSampler:
    """Sample byte start positions by weighting source regions.

    Linear curriculum formula with amplitude ``amplitude``:

        pos_i = i / (len(order) - 1)              # 0 = complex, 1 = simple
        d(t)  = 2*t - 1                           # t=0 -> -1, t=1 -> +1
        w_i   = 1 + amplitude * (2*pos_i - 1) * d(t)

    At ``t=0`` complex sources (start of ``order``) get higher weight; at
    ``t=1`` simpler sources (end) get higher weight. Each region's sampling
    mass is ``w_i`` times its valid start count (windows of ``seq_len + 1``
    fitting inside the region). Deterministic in ``(seed, index)``: picks a
    source via cumulative weights, then a uniform offset within that region.
    """

    def __init__(self, source_index: SourceIndex, curriculum_order: list[str],
                 phase: float = 0.0, amplitude: float = 0.5,
                 seq_len: int = 16384, total_bytes: int | None = None,
                 seed: int = 0) -> None:
        if not curriculum_order:
            raise ValueError("curriculum_order cannot be empty")
        if not 0.0 <= phase <= 1.0:
            raise ValueError(f"phase must be in [0, 1], got {phase}")
        self.seq_len = seq_len
        self.seed = seed
        self.total_bytes = total_bytes if total_bytes is not None \
            else source_index.total

        # Valid start positions per source: [start, end) clamped to
        # s + seq_len + 1 <= total_bytes so input + target fit in bounds.
        n = self.total_bytes
        self._valid: list[tuple[str, int, int]] = []  # (source, s0, count)
        for i, fuente in enumerate(curriculum_order):
            rng = source_index.ranges.get(fuente)
            if rng is None:
                continue  # source has no bytes in the current corpus
            start, end = rng
            max_start = min(end, n) - self.seq_len - 1
            if max_start < start:
                continue  # region too small for a single window
            count = max_start - start + 1
            pos_i = i / (len(curriculum_order) - 1) if len(curriculum_order) > 1 \
                else 0.5
            d = 2.0 * phase - 1.0
            w = 1.0 + amplitude * (2.0 * pos_i - 1.0) * d
            if w <= 0 or count <= 0:
                continue
            self._valid.append((fuente, start, count, float(w)))

        if not self._valid:
            raise ValueError(
                "no valid regions: curriculum_order has no matching sources in "
                f"manifest or total_bytes ({n}) < seq_len+1 ({seq_len + 1})")

        # Normalized cumulative weights (w * valid_count)
        self._weights = np.array([w * c for _, _, c, w in self._valid],
                                 dtype=np.float64)
        self._cum = np.cumsum(self._weights)
        self._cum /= self._cum[-1]

    def sample_position(self, i: int) -> int:
        """Deterministic start offset for sample index ``i``."""
        u = _rand01(self.seed, i, salt=1)
        idx = int(np.searchsorted(self._cum, u))
        idx = min(idx, len(self._valid) - 1)
        _, start, count, _ = self._valid[idx]
        v = _rand01(self.seed, i, salt=2)
        return start + int(v * count)

    def weights_table(self) -> dict[str, float]:
        """Per-source curriculum weights (for debugging and reporting)."""
        return {f: float(w) for f, _, _, w in self._valid}


class ByteDataset(Dataset):
    """Byte-level dataset backed by a ``numpy.memmap`` of ``corpus.bin``.

    Both ``split='train'`` and ``split='dev'`` sample deterministic random
    positions across the entire file (no reserved contiguous tail region).
    Dev uses ``seed_dev = seed + 0x9E3779B9`` and ``split_ratio`` sets the
    fraction of windows per epoch (unless ``samples_per_epoch`` is given).

    With ``num_workers > 0``, ``np.memmap`` is safely reopened per worker and
    sampled positions depend only on ``(seed, i)``, so worker sharding never
    alters the data stream.
    """

    def __init__(self, corpus_path: str | Path, seq_len: int,
                 split: str = "train", split_ratio: float = 0.05,
                 seed: int = 0, samples_per_epoch: int | None = None,
                 sampler: WeightedByteRegionSampler | None = None,
                 index_offset: int = 0) -> None:
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}")
        if split not in ("train", "dev"):
            raise ValueError(f"split must be 'train' or 'dev', got {split!r}")
        if not 0.0 < split_ratio < 1.0:
            raise ValueError(f"split_ratio must be in (0, 1), got {split_ratio}")

        self.seq_len = seq_len
        self.split = split
        self.seed = seed
        self.sampler = sampler
        self.index_offset = int(index_offset)
        # Independent seed for dev: random sampling across the entire corpus.
        self.seed_dev = (seed + 0x9E3779B9) & 0xFFFFFFFFFFFFFFFF

        corpus_path = Path(corpus_path)
        if not corpus_path.exists():
            raise FileNotFoundError(f"corpus.bin does not exist: {corpus_path}")
        # Shared read-only memmap: never loads the corpus into RAM.
        self._mm = np.memmap(corpus_path, dtype=np.uint8, mode="r")
        self.n = int(self._mm.size)
        if self.n < seq_len + 1:
            raise ValueError(
                f"corpus demasiado pequeño: {self.n} bytes < seq_len+1 "
                f"({seq_len + 1}); cannot fit a single training window.")

        # No reserved region: train and dev cover the full byte range [0, n).
        self._region_start = 0
        self._region_end = self.n
        max_start = self.n - self.seq_len - 1   # last valid start position
        self._max_start = max_start

        if split == "train":
            n_valid = max_start + 1
            self._n_samples = (samples_per_epoch if samples_per_epoch is not None
                               else n_valid // self.seq_len)
            if self._n_samples < 1:
                raise ValueError("samples_per_epoch < 1")
        else:  # dev: representative random windows across the entire corpus
            if samples_per_epoch is not None:
                self._n_samples = samples_per_epoch
            else:
                # split_ratio = corpus fraction -> number of dev windows per
                # epoch (rounded down, minimum 1); not a contiguous region.
                self._n_samples = max(1, int(split_ratio * (max_start + 1) // self.seq_len))
            if self._n_samples < 1:
                raise ValueError("samples_per_epoch < 1")

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return self._n_samples

    def _train_position(self, i: int) -> int:
        """Deterministic random start offset for train.

        If a curriculum sampler is attached, its positions already cover the
        full corpus and are only clamped to the last valid start offset.
        """
        if self.sampler is not None:
            s = self.sampler.sample_position(i)
            return min(s, self._max_start)
        return int(_rand01(self.seed, i, salt=0) * (self._max_start + 1))

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        idx = i + self.index_offset
        if self.split == "train":
            s = self._train_position(idx)
        else:
            # dev: deterministic random offset from (seed_dev, idx).
            s = int(_rand01(self.seed_dev, idx, salt=0) * (self._max_start + 1))
        assert s + self.seq_len + 1 <= self.n, \
            f"window out of bounds: s={s}, seq_len={self.seq_len}, n={self.n}"
        # Explicit copy (O(seq_len), negligible) instead of from_numpy on a
        # read-only memmap: avoids non-writable tensor warnings and is safe
        # for pin_memory / GPU transfers.
        x = torch.tensor(self._mm[s:s + self.seq_len], dtype=torch.uint8)  # [L]
        y = torch.tensor(self._mm[s + 1:s + self.seq_len + 1],
                         dtype=torch.long)                                 # [L]
        return x, y

    def region(self) -> tuple[int, int]:
        """Return ``(start, end)`` byte bounds for this split (tests/reports)."""
        return self._region_start, self._region_end


def collate_byte(batch: list[tuple[torch.Tensor, torch.Tensor]]
                 ) -> tuple[torch.Tensor, torch.Tensor]:
    """Stack into ``(x uint8 [B, L], y long [B, L])``."""
    xs = torch.stack([b[0] for b in batch])     # uint8 [B,L]
    ys = torch.stack([b[1] for b in batch])     # long  [B,L]
    return xs, ys


def get_dataloader(corpus_path: str | Path, seq_len: int, batch_size: int,
                   split: str = "train", split_ratio: float = 0.05,
                   seed: int = 0, samples_per_epoch: int | None = None,
                   sampler: WeightedByteRegionSampler | None = None,
                   num_workers: int = 0, pin_memory: bool = False,
                   drop_last: bool = True, prefetch_factor: int | None = None,
                   index_offset: int = 0,
                   ) -> DataLoader:
    """Create a byte-level DataLoader over ``corpus.bin``.

    With ``num_workers > 0``, each worker opens its own read-only memmap view
    and positions depend solely on ``(seed, i)``. ``pin_memory`` accelerates
    CPU-to-GPU transfers.
    """
    ds = ByteDataset(corpus_path, seq_len, split=split, split_ratio=split_ratio,
                     seed=seed, samples_per_epoch=samples_per_epoch,
                     sampler=sampler, index_offset=index_offset)
    return DataLoader(
        ds, batch_size=batch_size, collate_fn=collate_byte,
        num_workers=num_workers, pin_memory=pin_memory,
        drop_last=drop_last, prefetch_factor=prefetch_factor)
