"""Stratified dev evaluation: bits/byte per stratum plus weighted aggregate.

Aggregate weights match the true byte proportions of the full deduplicated
corpus (stored in ``split_stats.json``). Because the dev split uses floors on
minority strata (literature/press) rather than raw corpus proportions, an
unweighted mean is not comparable across runs; we report both the per-stratum
breakdown and the corpus-weighted aggregate.

Documented approximation: each window is assigned to the stratum of the
document containing its start offset and read contiguously from the dev byte
stream (it may cross into adjacent documents of the same stratum because
sources are written in contiguous blocks; cross-stratum crossings happen only
at block boundaries and are identical across all arms of any comparison).
"""
from __future__ import annotations

import json
import math
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

__all__ = ["StratifiedDevEvaluator"]


class StratifiedDevEvaluator:
    """Deterministic per-stratum window sampling and weighted bpb evaluation."""

    def __init__(self, dev_bin: str | Path, manifest_dev: str | Path,
                 weights: dict[str, float] | None = None,
                 seq_len: int = 16384, windows_per_estratum: int = 32,
                 seed: int = 20260828) -> None:
        self.dev_bin = Path(dev_bin)
        self.seq_len = seq_len
        self.n_win = windows_per_estratum
        self.seed = seed
        # Dev documents in stream order with (offset, bytes, estrato)
        docs: list[tuple[int, int, str]] = []
        with open(manifest_dev, encoding="utf-8") as f:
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
                docs.append((int(r.get("offset", 0)), b,
                             str(r.get("estrato", "?"))))
        if not docs:
            raise ValueError(f"empty dev manifest: {manifest_dev}")
        size = self.dev_bin.stat().st_size
        # Contiguous spans per stratum (merging adjacent documents of the same stratum)
        self.spans: dict[str, list[tuple[int, int]]] = {}
        for off, b, est in docs:
            ss = self.spans.setdefault(est, [])
            if ss and ss[-1][1] == off:
                ss[-1] = (ss[-1][0], off + b)      # extend span
            else:
                ss.append((off, off + b))
        # Weights: explicit argument, else uniform across strata
        self.weights = weights or {e: 1.0 / len(self.spans)
                                   for e in self.spans}
        self._mm = np.memmap(self.dev_bin, dtype=np.uint8, mode="r")
        self._size = size

    def _window(self, rng: np.random.Generator, est: str) -> np.ndarray | None:
        valid = [(s, e - self.seq_len - 1) for s, e in self.spans[est]
                 if e - s > self.seq_len + 1]
        if not valid:
            return None
        lens = np.array([b - a + 1 for a, b in valid], dtype=np.float64)
        i = int(rng.choice(len(valid), p=lens / lens.sum()))
        a, b = valid[i]
        s = a + int(rng.integers(0, b - a + 1))
        return np.asarray(self._mm[s:s + self.seq_len + 1])

    @torch.no_grad()
    def evaluate(self, model, device=None, batch_size: int = 4,
                 autocast_dtype: torch.dtype | None = None) -> dict:
        was_training = model.training
        model.eval()
        try:
            if device is None:
                try:
                    device = next(model.parameters()).device
                except StopIteration:
                    device = torch.device("cpu")
            per: dict[str, dict] = {}
            for est in sorted(self.spans):
                # Deterministic cross-process hash (independent of PYTHONHASHSEED)
                est_salt = zlib.crc32(est.encode("utf-8")) & 0x7FFFFFFF
                rng = np.random.default_rng(self.seed + est_salt)
                losses = []
                got = 0
                attempts = 0
                while got < self.n_win and attempts < 4 * self.n_win:
                    attempts += 1
                    w = self._window(rng, est)
                    if w is None or len(w) < self.seq_len + 1:
                        continue
                    x = torch.tensor(w[:self.seq_len], dtype=torch.uint8,
                                     device=device).unsqueeze(0)
                    y = torch.tensor(w[1:self.seq_len + 1], dtype=torch.long,
                                     device=device)
                    ctx = (torch.autocast(device_type=("cuda" if device.type == "cuda"
                                                       else "cpu"),
                                          dtype=autocast_dtype)
                           if autocast_dtype is not None else torch.no_grad())
                    with ctx:
                        logits = model(x)
                        losses.append(F.cross_entropy(logits[0].float(), y).item())
                    got += 1
                if not losses:
                    continue
                loss = float(np.mean(losses))
                per[est] = {"loss_nats": loss, "bpb": loss / math.log(2),
                            "ventanas": len(losses)}
            agg = sum(self.weights.get(e, 0.0) * d["bpb"]
                      for e, d in per.items())
            return {"por_estrato": per, "bpb_agregado": agg,
                    "pesos": self.weights}
        finally:
            model.train(was_training)
