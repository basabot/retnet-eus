"""Incremental binary corpus packing (continuous uint8 stream).

Streams continuously into a single ``corpus.bin``; the full corpus is
NEVER materialized in RAM (document-by-document append).
``state`` is duck-typed: any object with a ``corpus_bytes`` attribute
(e.g., :class:`src.crawler.CrawlState`).
"""
from __future__ import annotations

import os
from pathlib import Path


class CorpusPacker:
    """Incremental binary appender with persistent byte counter in state."""

    def __init__(self, bin_path: str | Path, state, fsync: bool = False) -> None:
        self.path = Path(bin_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.state = state
        self.fsync = fsync
        # Initialize counter to the max of state and actual file size
        # (prevents drift if state.json is missing/corrupt while corpus.bin exists).
        size = self.path.stat().st_size if self.path.exists() else 0
        current = int(getattr(self.state, 'corpus_bytes', 0) or 0)
        self.state.corpus_bytes = max(current, size)

    def append(self, data: bytes) -> int:
        """Append one document to the continuous stream; return bytes written."""
        with self.path.open('ab') as f:
            f.write(data)
            f.flush()
            if self.fsync:
                os.fsync(f.fileno())
        self.state.corpus_bytes = int(getattr(self.state, 'corpus_bytes', 0)) + len(data)
        return len(data)

    @property
    def total_bytes(self) -> int:
        return int(getattr(self.state, 'corpus_bytes', 0))
