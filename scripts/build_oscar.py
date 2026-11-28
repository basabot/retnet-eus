#!/usr/bin/env python3
"""Corpus builder from OSCAR-2301 (eu subset) — prepared, NOT executed.

2026-08-17 expansion: OSCAR is language-filtered and deduplicated Common Crawl
(2.5–3.5 GB in Basque per official stats). Requirements:

  - Accept the gated dataset license for ``oscar-corpus/OSCAR-2301`` on
    Hugging Face (free for research) and log in:
        huggingface-cli login   # paste token
  - Set HF_TOKEN environment variable (or ~/.cache/huggingface/token).

STREAMING (Amendment 2): ``load_dataset(..., streaming=True)`` never
materializes the corpus on disk or in RAM; each record passes the common
pipeline (validate 150 words + real fastText 0.95 -> dedup -> corpus.bin +
manifest). Per-record resume in ``data/corpus/oscar_done.jsonl``.

Usage:
    HF_TOKEN=... .venv/bin/python scripts/build_oscar.py [--config config.yaml]
                                                         [--limit N]
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402

from scripts.build_corpus import run  # noqa: E402
from src.crawler import CrawlState  # noqa: E402
from src.sources import RawDoc, find_source_spec  # noqa: E402
from src.validate import DocumentValidator, merged_validation_config  # noqa: E402

log = logging.getLogger('build_oscar')


def open_dataset(token: str, spec: dict, limit: int | None):
    """Opens the OSCAR-eu dataset in streaming mode (lazy import of datasets).

    Returns an iterable of records (dicts with 'id' and 'text').
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - depends on installation
        raise RuntimeError(
            "falta la librería 'datasets': "
            ".venv/bin/pip install 'datasets>=3.0'") from exc
    ds = load_dataset(spec['dataset'], spec.get('config', 'eu'),
                      split='train', streaming=True, token=token)
    it = iter(ds)
    if limit is not None:
        it = _head(it, limit)
    return it


def _head(it, n: int):
    """Yields the first ``n`` items of an iterable."""
    for i, item in enumerate(it):
        if i >= n:
            return
        yield item


class OscarSource:
    """Iterates over OSCAR-eu records with ID-based resume (done JSONL)."""

    def __init__(self, spec: dict, done_path: Path, limit: int | None = None,
                 token: str | None = None, records_iter=None) -> None:
        """``records_iter`` injectable for offline tests; if None, opens the
        live dataset with ``token``."""
        self.spec = spec
        self.done_path = Path(done_path)
        self.limit = limit
        self.token = token
        self.done: set[str] = set()
        if self.done_path.exists():
            with self.done_path.open('r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        self.done.add(json.loads(line)['id'])
                    except (json.JSONDecodeError, KeyError):
                        continue
        self._records = records_iter
        if self._records is None and not token:
            raise RuntimeError(
                "HF_TOKEN no está definido. OSCAR-2301 es un dataset gated: "
                "acepta la licencia en huggingface.co/datasets/oscar-corpus/"
                "OSCAR-2301, haz 'huggingface-cli login' y exporta HF_TOKEN.")

    def _mark_done(self, rid: str) -> None:
        self.done.add(rid)
        self.done_path.parent.mkdir(parents=True, exist_ok=True)
        with self.done_path.open('a', encoding='utf-8') as f:
            f.write(json.dumps({'id': rid}, ensure_ascii=False) + '\n')

    def iter(self):
        """Yields plain-text RawDoc per OSCAR record (skipping already processed)."""
        if self._records is None:
            self._records = open_dataset(self.token, self.spec, self.limit)
        for rec in self._records:
            rid = str(rec.get('id', ''))
            if rid and rid in self.done:
                continue
            text = rec.get('text', '') or ''
            if rid:
                self._mark_done(rid)
            yield RawDoc(
                url=f'oscar-eu:{rid}' if rid else 'oscar-eu:sin-id',
                text_or_html=text,
                is_plain_text=True,
                source=self.spec['name'],
                license=self.spec.get('license', 'OSCAR 2301 (investigación)'),
                meta={'id': rid},
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Build corpus from OSCAR-2301 eu (streaming)')
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--limit', type=int, default=None,
                        help='max records to process (default: all)')
    parser.add_argument('--token', default=None,
                        help='HF token (default: HF_TOKEN env var)')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s',
                        stream=sys.stderr)
    with open(args.config, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    spec = find_source_spec(cfg, 'oscar-eu')
    if spec is None:
        log.error("missing source 'oscar-eu' in config.yaml (oscar section)")
        sys.exit(1)

    token = args.token or os.environ.get('HF_TOKEN')
    done_path = Path(spec.get('done', 'data/corpus/oscar_done.jsonl'))
    ccfg = cfg['corpus']

    try:
        src = OscarSource(spec, done_path, limit=args.limit, token=token)
    except RuntimeError as exc:
        log.error("%s", exc)
        sys.exit(2)

    validator = DocumentValidator(merged_validation_config(cfg, spec))
    state = CrawlState.load(ccfg['state'])
    from src.dedup import acquire_build_lock  # serialize builders
    build_lock = acquire_build_lock(ccfg)  # noqa: F841

    t0 = time.monotonic()
    state = run(cfg, sources_iter=[(spec['name'], src)], validator=validator,
                max_workers=1)
    elapsed = time.monotonic() - t0

    log.info("DONE oscar-eu: %d approved, %d bytes (%.2f MB)",
             state.approved, state.corpus_bytes, state.corpus_bytes / 1e6)
    log.info("rejections: %s", dict(state.counters))
    log.info("total time: %.1f min", elapsed / 60)


if __name__ == '__main__':
    main()
