#!/usr/bin/env python3
"""Corpus builder from the eu.wikipedia XML dump (replaces the live API).

2026-08-17 expansion (dumps + OSCAR + curriculum): the dump
``euwiki-latest-pages-articles.xml.bz2`` (393 MB) is downloaded once, streamed
(ns0, no redirects), and each article passes the common pipeline:
strip_wiki_markup -> validate (150 words, real fastText 0.85 — Amendment 8:
encyclopedic register scores 0.85-0.93 on lid.176, same as literary text;
measured across 483k ns0 pages: 94.1% pass at 0.85 vs 39.1% at 0.95) ->
dedup -> corpus.bin + manifest.

Resume: ``data/corpus/wikidump_done.jsonl`` (one title per line) avoids
re-validating already processed articles if the build is interrupted; the
downloaded raw dump is DELETED on completion (Amendment 2: no permanent raws).

Usage:
    .venv/bin/python scripts/build_wikidump.py [--config config.yaml]
                                              [--limit N] [--keep-raw]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests  # noqa: E402
import yaml  # noqa: E402

from scripts.build_corpus import run  # noqa: E402
from src.crawler import CrawlState  # noqa: E402
from src.sources import RawDoc, find_source_spec  # noqa: E402
from src.validate import DocumentValidator, merged_validation_config  # noqa: E402
from src.wikidump import iter_pages, strip_wiki_markup  # noqa: E402

log = logging.getLogger('build_wikidump')

#: Default compressed dump filename (relative to data/raw/tmp).
DUMP_FILENAME = 'euwiki-latest-pages-articles.xml.bz2'
DUMP_URL = ('https://dumps.wikimedia.org/euwiki/latest/'
            'euwiki-latest-pages-articles.xml.bz2')
CHUNK = 1 << 20


def article_url(title: str) -> str:
    """Canonical article URL (matches WikiApiSource format)."""
    return f'https://eu.wikipedia.org/wiki/{quote(title.replace(" ", "_"), safe="")}'


def download_dump(url: str, dest: Path, session: requests.Session,
                  expected_size: int | None = None,
                  timeout: int = 60) -> bool:
    """Streaming download; returns True if already complete or downloaded.

    Simple size-based resume: if the local file matches remote
    ``Content-Length``, skip downloading (avoids re-fetching 393 MB).
    """
    if dest.exists() and dest.stat().st_size == expected_size:
        log.info("dump already downloaded and complete (%s)", dest)
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    with session.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        size = int(r.headers.get('Content-Length', 0))
        tmp = dest.with_suffix(dest.suffix + '.part')
        with tmp.open('wb') as f:
            for chunk in r.iter_content(CHUNK):
                if chunk:
                    f.write(chunk)
        tmp.replace(dest)
        if size and dest.stat().st_size != size:
            log.warning("unexpected size: expected %d, actual %d", size,
                        dest.stat().st_size)
    log.info("dump downloaded: %s (%.1f MB)", dest,
             dest.stat().st_size / 1e6)
    return True


class WikiDumpSource:
    """Iterates over dump articles with title-based resume (done JSONL)."""

    def __init__(self, spec: dict, dump_path: Path, done_path: Path,
                 limit: int | None = None) -> None:
        self.spec = spec
        self.dump_path = Path(dump_path)
        self.done_path = Path(done_path)
        self.limit = limit
        self.done: set[str] = set()
        if self.done_path.exists():
            with self.done_path.open('r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        self.done.add(json.loads(line)['title'])
                    except (json.JSONDecodeError, KeyError):
                        continue

    def _mark_done(self, title: str) -> None:
        self.done.add(title)
        self.done_path.parent.mkdir(parents=True, exist_ok=True)
        with self.done_path.open('a', encoding='utf-8') as f:
            f.write(json.dumps({'title': title}, ensure_ascii=False) + '\n')

    def iter(self):
        """Yields plain-text RawDoc per article (ns0, no redirects)."""
        emitted = 0
        for page in iter_pages(self.dump_path):
            title = page['title']
            if title in self.done:
                continue
            if self.limit is not None and emitted >= self.limit:
                return
            text = strip_wiki_markup(page['text'])
            self._mark_done(title)
            emitted += 1
            yield RawDoc(
                url=article_url(title),
                text_or_html=text,
                is_plain_text=True,
                source=self.spec['name'],
                license=self.spec.get('license', 'CC-BY-SA-4.0'),
                meta={'title': title},
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Build corpus from eu.wikipedia dump (streaming)')
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--limit', type=int, default=None,
                        help='max articles to process (default: all)')
    parser.add_argument('--keep-raw', action='store_true',
                        help='keep the dump file after build (debug)')
    parser.add_argument('--skip-download', action='store_true',
                        help='use an already downloaded dump if present')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s',
                        stream=sys.stderr)
    with open(args.config, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    spec = find_source_spec(cfg, 'euwiki-dump')
    if spec is None:
        log.error("missing source 'euwiki-dump' in config.yaml (wikidump section)")
        sys.exit(1)

    ccfg = cfg['corpus']
    raw_dir = Path(ccfg.get('raw_tmp', 'data/raw/tmp'))
    dump_path = raw_dir / DUMP_FILENAME
    done_path = Path(spec.get('done', 'data/corpus/wikidump_done.jsonl'))

    pol = cfg.get('politeness', {})
    session = requests.Session()
    session.headers['User-Agent'] = str(pol.get(
        'user_agent', 'retnet-eus-crawler/0.1 (+contacto local)'))

    if not args.skip_download:
        expected = None
        try:
            head = session.head(DUMP_URL, timeout=30)
            expected = int(head.headers.get('Content-Length', 0))
        except requests.RequestException:
            log.warning("could not check remote size; downloading directly")
        download_dump(DUMP_URL, dump_path, session, expected_size=expected)

    if not dump_path.exists():
        log.error("dump unavailable at %s (did you pass --skip-download?)", dump_path)
        sys.exit(1)

    # Validator for this source (Amendment 7: min_words 150 via config)
    validator = DocumentValidator(merged_validation_config(cfg, spec))
    state = CrawlState.load(ccfg['state'])
    from src.dedup import acquire_build_lock  # serialize builders
    build_lock = acquire_build_lock(ccfg)  # noqa: F841

    t0 = time.monotonic()
    src = WikiDumpSource(spec, dump_path, done_path, limit=args.limit)
    # max_workers=1: single source, sequential (curriculum ordering for the
    # global build is handled by build_corpus; here the dump is a single pass)
    state = run(cfg, sources_iter=[(spec['name'], src)], validator=validator,
                max_workers=1)
    elapsed = time.monotonic() - t0

    if not args.keep_raw:
        dump_path.unlink(missing_ok=True)
        log.info("raw dump deleted: %s", dump_path)

    log.info("DONE euwiki-dump: %d approved, %d bytes (%.2f MB)",
             state.approved, state.corpus_bytes, state.corpus_bytes / 1e6)
    log.info("rejections: %s", dict(state.counters))
    log.info("total time: %.1f min", elapsed / 60)


if __name__ == '__main__':
    main()
