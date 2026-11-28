#!/usr/bin/env python3
"""End-to-end Phase 1 orchestrator: sources -> corpus.bin + manifest.

PARALLEL MODE: one thread per source (ThreadPoolExecutor). Each source owns
its own ``requests.Session`` (not thread-safe) and its own domain, preserving
per-domain politeness (delay >= 1 s). SINGLE WRITER: ``corpus.bin``,
``manifest.jsonl``, ``dedup.jsonl``, and ``state.json`` are only touched under
``writer_lock`` (append + record + atomic checkpoint).

Per-document flow (streaming, never holds corpus in RAM; Amendment 2 for file
sources: download to ``data/raw/tmp`` -> extract -> delete):
    extract -> validate -> dedup(lookup) -> pack.append -> dedup.add
    + manifest {url, fuente, licencia, sha256, palabras, bytes}
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests  # noqa: E402
import yaml  # noqa: E402

from src.crawler import CrawlState, Crawler  # noqa: E402
from src.dedup import DedupStore  # noqa: E402
from src.extract import extract_doc  # noqa: E402
from src.filesources import (AddiSource, ArmiarmaHtmlSource, BooktegiSource,  # noqa: E402
                             SusaEbookSource)
from src.pack import CorpusPacker  # noqa: E402
from src.pressources import PressSource  # noqa: E402
from src.sources import (HtmlSource, WikiApiSource,  # noqa: E402
                         find_source_spec)
from src.validate import (DocumentValidator, count_words,  # noqa: E402
                          merged_validation_config)
from src.charset import to_uint8  # noqa: E402

log = logging.getLogger('build_corpus')

#: Default license for copyrighted editorial books (Amendment 3).
COPYRIGHT_PRIVATE = 'copyright editorial — investigación privada'


def _new_session(ua: str) -> requests.Session:
    s = requests.Session()
    s.headers['User-Agent'] = ua
    return s


def _wiki_cursor(state: CrawlState, name: str) -> dict | None:
    """Wiki cursor from ``state.cursors[name]`` (if not frontier/done)."""
    cur = state.cursors.get(name)
    if isinstance(cur, dict) and 'frontier' not in cur and 'done' not in cur:
        return cur
    return None


def build_source(spec: dict, kind: str, cfg: dict, state: CrawlState,
                 limit: int | None, tmp_dir: str) -> tuple:
    """Builds a source (kind: wiki|html|booktegi|susa|ipuina|prensa|addi) and its session."""
    pol = cfg.get('politeness', {})
    ua = str(pol.get('user_agent', 'retnet-eus-crawler/0.1 (+contacto local)'))
    name = spec['name']
    session = _new_session(ua)
    if kind == 'wiki':
        src = WikiApiSource(
            api_url=spec['api_url'], namespace=spec['namespace'],
            source_name=name, license=spec.get('license', '?'),
            session=session, max_pages=limit,
            cursor=_wiki_cursor(state, name),
            timeout=int(pol.get('timeout_s', 30)) + 20,
            user_agent=ua, delay_s=float(pol.get('delay_s', 1.0)),
            retries=int(pol.get('retries', 3)),
            on_cursor=lambda c, n=name: state.cursors.__setitem__(n, c),
            on_error=lambda reason, n=name: (
                log.error("wiki source %s abandoned: %s", n, reason),
                state.count(reason)))
    elif kind == 'html':
        crawler = Crawler(cfg, state, session=session, max_pages_override=limit)
        src = HtmlSource(spec['seed'], name, spec.get('license', '?'), crawler)
    elif kind == 'booktegi':
        src = BooktegiSource(name, spec.get('license', COPYRIGHT_PRIVATE),
                             state, session, tmp_dir, max_docs=limit,
                             delay_s=float(pol.get('delay_s', 1.0)),
                             retries=int(pol.get('retries', 3)),
                             on_error=state.count)
    elif kind == 'susa':
        src = SusaEbookSource(name, spec.get('license', COPYRIGHT_PRIVATE),
                              state, session, tmp_dir, max_docs=limit,
                              delay_s=float(pol.get('delay_s', 1.0)),
                              retries=int(pol.get('retries', 3)),
                              on_error=state.count)
    elif kind == 'ipuina':
        crawler = Crawler(cfg, state, session=session,
                          max_pages_override=limit,
                          url_filter=ArmiarmaHtmlSource.url_filter)
        src = ArmiarmaHtmlSource(name, spec.get('license', COPYRIGHT_PRIVATE),
                                 crawler)
    elif kind == 'addi':
        src = AddiSource(name, spec.get('license', 'UPV/EHU ADDI (open access)'),
                         state, session, tmp_dir, max_docs=limit,
                         delay_s=float(pol.get('delay_s', 1.0)),
                         retries=int(pol.get('retries', 3)),
                         on_error=state.count)
    elif kind == 'prensa':
        src = PressSource(
            name, spec.get('license', COPYRIGHT_PRIVATE), spec, state,
            session, max_docs=limit,
            # per-source delay (e.g., argia 20s per Crawl-delay) or global
            delay_s=float(spec.get('delay_s', pol.get('delay_s', 1.0))),
            retries=int(pol.get('retries', 3)),
            on_error=state.count)
    else:
        raise ValueError(f'tipo de fuente desconocido: {kind}')
    return name, src


def iter_sources(cfg: dict, state: CrawlState, limit: int | None,
                 only: set[str] | None, tmp_dir: str):
    """Yields (name, source) pairs from config (1 session per source)."""
    srcs = cfg.get('sources', {})
    kinds = (('wiki', srcs.get('wiki_api', [])),
             ('html', srcs.get('html', [])),
             ('booktegi', srcs.get('booktegi', [])),
             ('susa', srcs.get('susa', [])),
             ('ipuina', srcs.get('ipuina', [])),
             ('prensa', srcs.get('prensa', [])),
             ('addi', srcs.get('addi', [])))
    for kind, specs in kinds:
        for spec in specs:
            if only and spec['name'] not in only:
                continue
            yield build_source(spec, kind, cfg, state, limit, tmp_dir)


def run(cfg: dict, limit: int | None = None, only: set[str] | None = None,
        sources_iter=None, validator: DocumentValidator | None = None,
        max_workers: int | None = None) -> CrawlState:
    """Runs the full pipeline in parallel and returns the final state.

    ``sources_iter``/``validator`` are injectable for end-to-end tests.
    One thread per source; single writer protected by ``writer_lock``.

    Amendment 7: each source uses its own validator (global + config
    override); all share a single fastText detector (one 131 MB model load
    in RAM).
    """
    ccfg = cfg['corpus']
    tmp_dir = ccfg.get('raw_tmp', 'data/raw/tmp')
    state = CrawlState.load(ccfg['state'])
    dedup = DedupStore(ccfg.get('dedup', 'data/dedup.jsonl'))
    packer = CorpusPacker(ccfg['bin'], state)
    base_validator = validator or DocumentValidator(cfg)
    # Shared detector (lazy): if model is missing, all fall back to base
    # and validation fails on 'non_eu' (expected behavior).
    try:
        shared_detector = base_validator.detector()
    except RuntimeError:
        log.warning("fastText model missing: source will fail on 'non_eu'")
        shared_detector = None

    def validator_for(name: str) -> DocumentValidator:
        """Per-source validator: global config + override (Amendment 7)."""
        if shared_detector is None:
            return base_validator
        spec = find_source_spec(cfg, name)
        return DocumentValidator(merged_validation_config(cfg, spec),
                                 detector=shared_detector)

    checkpoint_every = int(ccfg.get('checkpoint_every', 25))

    writer_lock = threading.Lock()
    manifest_path = Path(ccfg['manifest'])
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = manifest_path.open('a', encoding='utf-8')
    processed = [0]

    def process_doc(name: str, doc) -> None:
        """Single-document pipeline; writer section runs under lock."""
        v = validator_for(name)
        text = extract_doc(doc)
        ok, reason = v.validate(text)
        if not ok:
            with writer_lock:
                state.count(reason)
                processed[0] += 1
                if processed[0] >= checkpoint_every:
                    state.save(ccfg['state'])
                    processed[0] = 0
            return
        data = to_uint8(text)
        with writer_lock:
            if dedup.is_dup(text):
                state.count('dup')
                processed[0] += 1
                if processed[0] >= checkpoint_every:
                    state.save(ccfg['state'])
                    processed[0] = 0
                return
            n = packer.append(data)
            dedup.add(text)  # record AFTER successful append
            state.approved += 1
            manifest.write(json.dumps({
                'url': doc.url,
                'fuente': doc.source,
                'licencia': doc.license,
                'sha256': dedup.digest(text),
                'palabras': count_words(text),
                'bytes': n,
            }, ensure_ascii=False) + '\n')
            manifest.flush()
            processed[0] += 1
            if processed[0] >= checkpoint_every:
                state.save(ccfg['state'])
                processed[0] = 0

    def run_source(name: str, src) -> tuple[str, int]:
        """Worker thread: iterates over its source and processes each document."""
        log.info("source %s: starting", name)
        n = 0
        try:
            for doc in src.iter():
                process_doc(name, doc)
                n += 1
        except Exception:
            log.exception("source %s: fatal thread error", name)
        with writer_lock:
            state.save(ccfg['state'])  # checkpoint on source completion
        log.info("source %s: finished (%d docs)", name, n)
        return name, n

    iterable = (sources_iter if sources_iter is not None
                else iter_sources(cfg, state, limit, only, tmp_dir))
    plan = list(iterable)
    if not plan:
        state.save(ccfg['state'])
        manifest.close()
        return state
    # Curriculum ordering (2026-08-17 expansion): sources listed in
    # ``curriculum_order`` launch in that order (complex first, simple last);
    # unlisted sources run at the end.
    order = cfg.get('curriculum_order', [])
    index = {name: i for i, name in enumerate(order)}
    plan.sort(key=lambda t: index.get(t[0], len(order)))
    workers = max_workers or len(plan)
    if workers == 1:
        for name, src in plan:
            run_source(name, src)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(run_source, name, src)
                       for name, src in plan]
            for fut in as_completed(futures):
                fut.result()

    manifest.close()
    state.save(ccfg['state'])
    return state


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Build corpus.bin (Phase 1) — parallel, resumable')
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--limit', type=int, default=None,
                        help='max docs per source (wiki, html, and file sources)')
    parser.add_argument('--sources', default=None,
                        help='comma-separated list of source names (default: all)')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s',
                        stream=sys.stderr)
    with open(args.config, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    from src.dedup import acquire_build_lock  # serialize builders
    build_lock = acquire_build_lock(cfg['corpus'])  # noqa: F841
    only = set(args.sources.split(',')) if args.sources else None
    state = run(cfg, limit=args.limit, only=only)
    log.info("DONE: %d approved, %d bytes (%.2f MB), rejections: %s",
             state.approved, state.corpus_bytes, state.corpus_bytes / 1e6,
             dict(state.counters))


if __name__ == '__main__':
    main()
