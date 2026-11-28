"""SHA-256 deduplication over normalized text.

Normalization: lowercase + collapsed whitespace. Persistence uses an
append-only JSONL file reloaded on resume (resume-safe).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def normalize_for_hash(text: str) -> str:
    """Lowercase and collapse all whitespace to a single space."""
    return ' '.join(text.lower().split())


def digest_text(text: str) -> str:
    """Hex SHA-256 digest of the normalized text."""
    return hashlib.sha256(normalize_for_hash(text).encode('utf-8')).hexdigest()


class DedupStore:
    """In-RAM hash set backed by an append-only JSONL file on disk.

    Crash-safe ordering: ``is_dup()`` is a pure lookup and ``add()`` is
    called AFTER the document has been written to the corpus (avoids
    permanently losing a document due to a premature hash write).
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.seen: set[str] = set()
        if self.path.exists():
            with self.path.open('r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        self.seen.add(json.loads(line)['sha256'])
                    except (json.JSONDecodeError, KeyError):
                        continue  # corrupt line: ignored

    def digest(self, text: str) -> str:
        return digest_text(text)

    def is_dup(self, text: str) -> bool:
        """True if the hash is already recorded. Pure lookup (no side effects)."""
        return self.digest(text) in self.seen

    def add(self, text: str) -> str:
        """Record and persist the text hash; returns the digest."""
        h = self.digest(text)
        if h in self.seen:
            return h
        self.seen.add(h)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open('a', encoding='utf-8') as f:
            f.write(json.dumps({'sha256': h}, ensure_ascii=False) + '\n')
        return h


# --------------------------------------------------------------------------
# Concurrency & invariants (root cause 2026-08-28: parallel builds
# duplicated 5,570 shas — each process loads `seen` at startup and both
# accept and append the same text). Only one builder may write at a time.
# --------------------------------------------------------------------------
import os  # noqa: E402


class LockHeldError(RuntimeError):
    """Another build holds the corpus lock (concurrent build race)."""


class BuildLock:
    """Exclusive build lock on the corpus (fcntl.flock).

    A second builder fails fast with a clear error rather than silently
    corrupting the shared corpus/dedup store.
    """

    def __init__(self, path: str | Path, timeout: float = 1.0) -> None:
        self.path = Path(path)
        self.timeout = timeout
        self._fh = None

    def acquire(self, timeout: float | None = None) -> "BuildLock":
        import fcntl
        import time as _t
        timeout = self.timeout if timeout is None else timeout
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fh = self.path.open("w")
        t0 = _t.monotonic()
        while True:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self._fh = fh
                fh.write(str(os.getpid()))
                fh.flush()
                return self
            except OSError:
                if _t.monotonic() - t0 >= timeout:
                    fh.close()
                    raise LockHeldError(
                        f"otro build mantiene {self.path}; los builds deben "
                        "serializarse: espera o detén el otro proceso")
                _t.sleep(0.05)

    def release(self) -> None:
        import fcntl
        if self._fh is not None:
            fcntl.flock(self._fh, fcntl.LOCK_UN)
            self._fh.close()
            self._fh = None

    def __enter__(self) -> "BuildLock":
        return self.acquire()

    def __exit__(self, *exc) -> None:
        self.release()


def assert_manifest_unique(manifest_path: str | Path) -> int:
    """Post-build invariant: no duplicate sha256 entries. Returns doc count."""
    seen: set[str] = set()
    n = 0
    with open(manifest_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                sha = json.loads(line)["sha256"]
            except (json.JSONDecodeError, KeyError):
                continue
            n += 1
            if sha in seen:
                raise AssertionError(f"sha256 duplicado en el manifest: {sha}")
            seen.add(sha)
    return n


def acquire_build_lock(corpus_cfg: dict, smoke: bool = False):
    """Acquire shared corpus build lock to serialize builders.

    Held until process exit (flock is automatically released on exit,
    crash-safe). Returns None in smoke mode (isolated tmp, no contention).
    """
    if smoke:
        return None
    return BuildLock(
        Path(corpus_cfg['bin']).parent / '.build.lock').acquire()
