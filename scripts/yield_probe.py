#!/usr/bin/env python3
"""Yield probe: scrapes N docs from ONE source and estimates yield toward 1 GB.

Runs the full pipeline in memory (without permanent corpus.bin) to evaluate
whether additional sources are needed (2026-08-17 decision). Requires lid.176.bin.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests  # noqa: E402
import yaml  # noqa: E402

from src.crawler import CrawlState, Crawler  # noqa: E402
from src.dedup import DedupStore  # noqa: E402
from src.extract import extract_doc  # noqa: E402
from src.filesources import (AddiSource, ArmiarmaHtmlSource, BooktegiSource,  # noqa: E402
                             SusaEbookSource)
from src.pressources import PressSource  # noqa: E402
from src.sources import (HtmlSource, WikiApiSource,  # noqa: E402
                         find_source_spec)
from src.validate import (DocumentValidator, count_words,  # noqa: E402
                          merged_validation_config)
from src.charset import to_uint8  # noqa: E402
TARGET_BYTES = 1_000_000_000


def build_source(name: str, cfg: dict, n: int, state: CrawlState,
                 session: requests.Session, tmp_dir: str = 'data/raw/tmp'):
    """Resolves a source by name (wiki, html, or file sources)."""
    pol = cfg.get('politeness', {})
    ua = str(pol.get('user_agent', 'retnet-eus-crawler/0.1 (+contacto local)'))
    srcs = cfg.get('sources', {})
    for s in srcs.get('wiki_api', []):
        if s['name'] == name:
            cur = state.cursors.get(name)
            cursor = cur if isinstance(cur, dict) and 'frontier' not in cur \
                and 'done' not in cur else None
            src = WikiApiSource(
                api_url=s['api_url'], namespace=s['namespace'],
                source_name=s['name'], license=s.get('license', '?'),
                session=session, max_pages=n, cursor=cursor,
                user_agent=ua, delay_s=float(pol.get('delay_s', 1.0)),
                retries=int(pol.get('retries', 3)),
                on_error=state.count)
            return src, None
    for s in srcs.get('html', []):
        if s['name'] == name:
            crawler = Crawler(cfg, state, session=session, max_pages_override=n)
            return HtmlSource(s['seed'], s['name'], s.get('license', '?'),
                              crawler), None
    for s in srcs.get('booktegi', []):
        if s['name'] == name:
            return BooktegiSource(
                s['name'], s.get('license', '?'), state, session, tmp_dir,
                max_docs=n, delay_s=float(pol.get('delay_s', 1.0)),
                retries=int(pol.get('retries', 3)), on_error=state.count), None
    for s in srcs.get('susa', []):
        if s['name'] == name:
            return SusaEbookSource(
                s['name'], s.get('license', '?'), state, session, tmp_dir,
                max_docs=n, delay_s=float(pol.get('delay_s', 1.0)),
                retries=int(pol.get('retries', 3)), on_error=state.count), None
    for s in srcs.get('ipuina', []):
        if s['name'] == name:
            crawler = Crawler(cfg, state, session=session,
                              max_pages_override=n,
                              url_filter=ArmiarmaHtmlSource.url_filter)
            return ArmiarmaHtmlSource(s['name'], s.get('license', '?'),
                                      crawler), None
    for s in srcs.get('addi', []):
        if s['name'] == name:
            return AddiSource(
                s['name'], s.get('license', '?'), state, session, tmp_dir,
                max_docs=n, delay_s=float(pol.get('delay_s', 1.0)),
                retries=int(pol.get('retries', 3)), on_error=state.count), None
    for s in srcs.get('prensa', []):
        if s['name'] == name:
            return PressSource(
                s['name'], s.get('license', '?'), s, state, session,
                max_docs=n,
                # per-source delay (e.g., argia 20s per Crawl-delay) or global
                delay_s=float(s.get('delay_s', pol.get('delay_s', 1.0))),
                retries=int(pol.get('retries', 3)),
                on_error=state.count), None
    return None, f"source '{name}' not found in config"


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Source yield probe (extrapolation toward 1 GB)')
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--n', type=int, default=20,
                        help='documents to process')
    parser.add_argument('--source', required=True,
                        help='source name in config.yaml')
    args = parser.parse_args()

    with open(args.config, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    session = requests.Session()
    session.headers['User-Agent'] = cfg.get('politeness', {}).get(
        'user_agent', 'retnet-eus-crawler/0.1')

    # Amendment 7: validator for THIS source (global + config override)
    validator = DocumentValidator(
        merged_validation_config(cfg, find_source_spec(cfg, args.source)))
    state = CrawlState()

    rejected: Counter = Counter()
    accepted = 0
    total_bytes = 0
    total_words = 0
    with tempfile.TemporaryDirectory() as td:
        dedup = DedupStore(Path(td) / 'probe_dedup.jsonl')
        src, err = build_source(args.source, cfg, args.n, state, session,
                                tmp_dir=td)
        if err or src is None:
            print(err)
            sys.exit(1)
        for doc in src.iter():
            text = extract_doc(doc)
            ok, reason = validator.validate(text)
            if not ok:
                rejected[reason] += 1
                continue
            if dedup.is_dup(text):
                rejected['dup'] += 1
                continue
            data = to_uint8(text)
            dedup.add(text)
            accepted += 1
            total_bytes += len(data)
            total_words += count_words(text)

    print(f"\n== yield probe: {args.source} (n={args.n}) ==")
    print(f"accepted: {accepted}")
    # INTERNAL source rejections (language filter, pdf_error, etc.)
    # e.g., addi: 'non_eu_lang' = count of items skipped for not being Basque.
    internos = dict(state.counters)
    if internos:
        print(f"internal source rejections: {internos}")
    for reason, n in rejected.most_common():
        print(f"rejected {reason}: {n}")
    if accepted:
        avg = total_bytes / accepted
        print(f"mean clean size: {avg / 1024:.2f} KB/doc")
        print(f"total accepted words: {total_words:,}")
        print(f"extrapolation to 1 GB: ~{int(TARGET_BYTES / avg):,} docs from this source")
        rate = accepted / max(accepted + sum(rejected.values()), 1)
        print(f"acceptance rate: {rate:.1%}")
    else:
        print("extrapolation: n/a (0 accepted)")


if __name__ == '__main__':
    main()
