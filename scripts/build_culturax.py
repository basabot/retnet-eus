#!/usr/bin/env python3
"""Corpus builder from CulturaX (HF ``uonlp/CulturaX``, config ``eu``).

CulturaX = mC4 + OSCAR filtered and pre-cleaned by language. Since it is a
pre-cleaned corpus, raw scraping's ``min_words 300`` does not apply: here the
thresholds are ``min_words: 30`` and ``fasttext_prob: 0.85`` (news/web
register). Unlike EusCrawl, CulturaX has no per-record ``lang`` field, so
fastText detection always runs.

STREAMING (Amendment 2): ``load_dataset(..., streaming=True)`` never
materializes the corpus on disk or in RAM; each record goes through the common
pipeline (validate -> dedup -> corpus.bin + manifest). Per-record resume is
stored in ``data/corpus/culturax_done.jsonl`` (the ``eu`` config has no ``id``
field; the record URL is used as a stable key).

Requires access to the gated HF dataset: export HF_TOKEN (or run
``huggingface-cli login``). Usage:
    HF_TOKEN=... .venv/bin/python scripts/build_culturax.py [--config config.yaml]
        [--limit N] [--token TOKEN] [--smoke N]

``--smoke N``: processes N records using temporary corpus paths (does not touch
real corpus.bin/manifest) and prints the throughput table.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402

from src.crawler import CrawlState  # noqa: E402
from src.dedup import DedupStore, acquire_build_lock  # noqa: E402
from src.extract import extract_doc  # noqa: E402
from src.pack import CorpusPacker  # noqa: E402
from src.sources import RawDoc, find_source_spec  # noqa: E402
from src.validate import (DocumentValidator, count_words,  # noqa: E402
                          merged_validation_config)
from src.charset import to_uint8  # noqa: E402

log = logging.getLogger('build_culturax')


def open_dataset(token: str | None, spec: dict, limit: int | None):
    """Opens CulturaX-eu in streaming mode (lazy import of datasets)."""
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - depends on installation
        raise RuntimeError(
            "falta la librería 'datasets': "
            ".venv/bin/pip install 'datasets>=3.0'") from exc
    ds = load_dataset(spec['dataset'], spec.get('config', 'eu'),
                      split='train', streaming=True,
                      token=token or os.environ.get('HF_TOKEN'))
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


class CulturaXSource:
    """Iterates over CulturaX-eu records with URL-based resume (done JSONL)."""

    def __init__(self, spec: dict, done_path: Path, limit: int | None = None,
                 token: str | None = None, records_iter=None,
                 state: CrawlState | None = None) -> None:
        """``records_iter`` injectable for offline tests."""
        self.spec = spec
        self.done_path = Path(done_path)
        self.limit = limit
        self.token = token
        self.state = state
        self.done: set[str] = set()
        if self.done_path.exists():
            with self.done_path.open('r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        self.done.add(json.loads(line)['url'])
                    except (json.JSONDecodeError, KeyError):
                        continue
        self._records = records_iter
        if self._records is None and not (token or os.environ.get('HF_TOKEN')):
            raise RuntimeError(
                "HF_TOKEN no está definido. CulturaX es un dataset gated: "
                "acepta la licencia en huggingface.co/datasets/uonlp/CulturaX, "
                "haz 'huggingface-cli login' y exporta HF_TOKEN.")

    def _key(self, rec: dict, index: int) -> str:
        """Stable resume key: record URL (no id field exposed)."""
        url = str(rec.get('url', '')).strip()
        return url or f'culturax-eu:{index}'

    def _mark_done(self, key: str) -> None:
        self.done.add(key)
        self.done_path.parent.mkdir(parents=True, exist_ok=True)
        with self.done_path.open('a', encoding='utf-8') as f:
            f.write(json.dumps({'url': key}, ensure_ascii=False) + '\n')

    def iter(self):
        """Yields plain-text RawDoc per record (skipping already processed)."""
        if self._records is None:
            self._records = open_dataset(self.token, self.spec, self.limit)
        for i, rec in enumerate(self._records):
            if not isinstance(rec, dict):
                continue
            key = self._key(rec, i)
            if key in self.done:
                continue
            text = rec.get('text', '') or ''
            if not text.strip():
                continue
            self._mark_done(key)
            yield RawDoc(
                url=str(rec.get('url', '')) or f'culturax-eu:{i}',
                text_or_html=text,
                is_plain_text=True,
                source=self.spec['name'],
                license=self.spec.get('license', 'CulturaX (CC/mixed)'),
                meta={'key': key, 'source': rec.get('source', '')},
            )


def run_culturax(cfg: dict, spec: dict, src: CulturaXSource,
                 validator: DocumentValidator, corpus: dict | None = None):
    """Per-record pipeline: validate -> dedup -> pack -> manifest.

    Optional ``corpus`` overrides paths (smoke test with temp dir). Sequential
    (single source, max_workers=1). Returns ``(state, stats)``.
    """
    ccfg = dict(cfg['corpus'])
    if corpus:
        ccfg.update(corpus)
    state = CrawlState.load(ccfg['state'])
    dedup = DedupStore(ccfg['dedup'])
    packer = CorpusPacker(ccfg['bin'], state)
    manifest_path = Path(ccfg['manifest'])
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    stats = {'accepted': 0, 'bytes': 0, 'rejected': Counter(), 'raw_bytes': 0}

    with manifest_path.open('a', encoding='utf-8') as manifest:
        for doc in src.iter():
            stats['raw_bytes'] += len(doc.text_or_html)
            text = extract_doc(doc)
            ok, reason = validator.validate(text)
            if not ok:
                stats['rejected'][reason] += 1
                continue
            data = to_uint8(text)
            if dedup.is_dup(text):
                stats['rejected']['dup'] += 1
                continue
            n = packer.append(data)
            dedup.add(text)
            state.approved += 1
            stats['accepted'] += 1
            stats['bytes'] += n
            manifest.write(json.dumps({
                'url': doc.url,
                'fuente': doc.source,
                'licencia': doc.license,
                'sha256': dedup.digest(text),
                'palabras': count_words(text),
                'bytes': n,
            }, ensure_ascii=False) + '\n')
            manifest.flush()
    state.save(ccfg['state'])
    return state, stats


def print_stats(spec_name: str, stats: dict, limit: int) -> None:
    acc = stats['accepted']
    rej = dict(stats['rejected'])
    kb_doc = stats['bytes'] / acc / 1024 if acc else 0.0
    line = '-' * 52
    print(line)
    print(f"SMOKE {spec_name}  (sample {limit} records)")
    print(line)
    print(f"  approved:           {acc}")
    print(f"  rejected:           {sum(rej.values())}  {rej}")
    print(f"  KB/doc (approved):  {kb_doc:.1f}")
    print(f"  pass rate:          {100.0*acc/max(limit,1):.1f}%  (~pipeline yield)")
    print(line)


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Build corpus from CulturaX eu (HF streaming)')
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--limit', type=int, default=None,
                        help='max records to process (default: all)')
    parser.add_argument('--token', default=None,
                        help='HF token (default: HF_TOKEN env var)')
    parser.add_argument('--smoke', type=int, default=None, metavar='N',
                        help='process N records into temporary paths (does not touch real corpus)')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s',
                        stream=sys.stderr)
    with open(args.config, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    spec = find_source_spec(cfg, 'culturax-eu')
    if spec is None:
        log.error("missing source 'culturax-eu' in config.yaml (culturax section)")
        sys.exit(1)

    ccfg = cfg['corpus']
    token = args.token or os.environ.get('HF_TOKEN')
    state = CrawlState.load(ccfg['state'])
    build_lock = acquire_build_lock(  # noqa: F841 — serialize builders
        ccfg, smoke=args.smoke is not None)

    corpus = None
    limit = args.limit
    done_path = Path(spec.get('done', 'data/corpus/culturax_done.jsonl'))
    if args.smoke is not None:
        tmp = Path(tempfile.mkdtemp(prefix='culturax_smoke_'))
        corpus = {
            'bin': str(tmp / 'corpus.bin'),
            'manifest': str(tmp / 'manifest.jsonl'),
            'state': str(tmp / 'state.json'),
            'dedup': str(tmp / 'dedup.jsonl'),
        }
        done_path = tmp / 'culturax_done.jsonl'   # smoke: do not touch real done file
        limit = args.smoke
        log.info("SMOKE: temporary paths in %s", tmp)

    validator = DocumentValidator(merged_validation_config(cfg, spec))
    try:
        src = CulturaXSource(spec, done_path, limit=limit, token=token,
                             state=state)
    except RuntimeError as exc:
        log.error("%s", exc)
        sys.exit(2)

    t0 = time.monotonic()
    state, stats = run_culturax(cfg, spec, src, validator, corpus=corpus)
    elapsed = time.monotonic() - t0

    log.info("DONE culturax-eu: %d approved, %d bytes (%.2f MB)",
             stats['accepted'], stats['bytes'], stats['bytes'] / 1e6)
    log.info("rejections: %s", dict(stats['rejected']))
    log.info("total time: %.1f s", elapsed)

    if args.smoke is not None:
        print_stats(spec['name'], stats, limit)


if __name__ == '__main__':
    main()
