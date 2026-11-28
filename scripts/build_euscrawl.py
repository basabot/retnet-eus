#!/usr/bin/env python3
"""Corpus builder from EusCrawl v1 free (pre-cleaned JSONL inside a bz2 tarball).

EusCrawl = 33 quality Basque websites, already extracted and pre-cleaned (each
record declares its language in ``lang``). Thus raw scraping's ``min_words 300``
does not apply: thresholds here are ``min_words: 30`` (drops fragments/noise)
and ``fasttext_prob: 0.85``.

STREAMING (Amendment 2): the JSONL lives inside
``euscrawl-v1-free-jsonl.tar.bz2`` (~728 MB bz2 -> ~2.1 GB JSONL). The tar is
opened in streaming mode (``'r|bz2'``) and the ``.jsonl`` member is iterated
line by line WITHOUT extracting the full JSONL to disk or materializing the
corpus in RAM. Actual text field is ``plain_text`` (fallback ``text``).

fastText skip via declared language: since the corpus is pre-cleaned, each
record declares its language. If ``lang`` is ``eu``/``eus``/``baq``, fastText
is skipped by default (saving ~50 CPU hours on the full build). ``--fasttext``
forces detection on every record (diagnostic). The skip assumption is verified
in the smoke test: if <99% of records have ``lang=eu``, investigate.

Resume: processed IDs are stored in ``done.jsonl`` (in-RAM set + append-only)
and the last ID in ``state.cursors['euscrawl']``.

Usage:
    .venv/bin/python scripts/build_euscrawl.py [--config config.yaml]
        [--tarball PATH] [--limit N] [--fasttext] [--smoke N]

``--smoke N``: processes N records into temporary corpus paths (does not touch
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
from src.validate import (WORD_RE, DocumentValidator, center_sample,  # noqa: E402
                          count_words, merged_validation_config)
from src.charset import to_uint8  # noqa: E402

log = logging.getLogger('build_euscrawl')

#: Language codes declared for Basque in the pre-cleaned corpus.
EU_LANGS = frozenset({'eu', 'eus', 'baq'})


def iter_jsonl_lines(tarball_path: str | Path):
    """Streaming: yields lines from the ``.jsonl`` member of the bz2 tarball.

    NEVER extracts the full JSONL to disk: opens the tar in streaming mode
    (``'r|bz2'``) and reads member lines on the fly.
    """
    import tarfile
    path = Path(tarball_path)
    if not path.exists():
        raise RuntimeError(f"tarball no encontrado: {path}")
    with tarfile.open(path, 'r|bz2') as tf:
        for member in tf:
            if not member.isfile() or not member.name.endswith('.jsonl'):
                continue
            f = tf.extractfile(member)
            if f is None:
                continue
            for raw in f:
                line = raw.decode('utf-8', errors='replace')
                if line.strip():
                    yield line


class EusCrawlSource:
    """Iterates over JSONL records with ID-based resume (done JSONL)."""

    def __init__(self, spec: dict, tarball_path: str | Path, done_path: Path,
                 limit: int | None = None, state: CrawlState | None = None) -> None:
        self.spec = spec
        self.tarball_path = Path(tarball_path)
        self.done_path = Path(done_path)
        self.limit = limit
        self.state = state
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

    def _mark_done(self, rid: str) -> None:
        self.done.add(rid)
        self.done_path.parent.mkdir(parents=True, exist_ok=True)
        with self.done_path.open('a', encoding='utf-8') as f:
            f.write(json.dumps({'id': rid}, ensure_ascii=False) + '\n')

    def iter(self):
        """Yields RawDoc with the record's actual license and language in meta."""
        emitted = 0
        last_id = ''
        for line in iter_jsonl_lines(self.tarball_path):
            if self.limit is not None and emitted >= self.limit:
                break
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            rid = str(rec.get('id', ''))
            if rid and rid in self.done:
                continue
            text = rec.get('plain_text') or rec.get('text') or ''
            if not text.strip():
                continue
            if rid:
                self._mark_done(rid)
                last_id = rid
            emitted += 1
            yield RawDoc(
                url=rec.get('url') or (f'euscrawl:{rid}' if rid else 'euscrawl:sin-id'),
                text_or_html=text,
                is_plain_text=True,
                source=self.spec['name'],
                license=rec.get('license') or self.spec.get(
                    'license', 'EusCrawl v1 free (mixed)'),
                meta={'id': rid, 'lang': (rec.get('lang') or '').strip().lower()},
            )
        if self.state is not None and last_id:
            self.state.cursors['euscrawl'] = {'last_id': last_id}


class LangAwareValidator(DocumentValidator):
    """Like DocumentValidator, but skips fastText when the record declares eu.

    Since the corpus is pre-cleaned, its ``lang`` field declares the language.
    When ``skip_fasttext`` is True and ``lang`` is eu/eus/baq, the ``non_eu``
    check passes without loading the model. Use ``--fasttext`` to force actual
    detection on every record (diagnostic).
    """

    def __init__(self, config: dict, skip_fasttext: bool = True,
                 detector=None) -> None:
        super().__init__(config, detector=detector)
        self.skip_fasttext = bool(skip_fasttext)

    def validate_lang(self, text: str, lang: str) -> tuple[bool, str]:
        """Same as ``validate``, respecting the declared ``lang`` field."""
        words = [w for w in WORD_RE.findall(text) if len(w) >= 2]
        if len(words) < self.min_words:
            return False, 'short'
        if self._looks_like_code(text):
            return False, 'code'
        if self._stopword_density(words) > self.bilingual_ratio:
            return False, 'bilingual'
        if self.skip_fasttext and (lang or '').strip().lower() in EU_LANGS:
            return True, 'ok'  # pre-cleaned corpus declares Basque
        label, prob = self.detector().predict(center_sample(text))
        if label != '__label__eu' or prob < self.min_prob:
            return False, 'non_eu'
        return True, 'ok'


def run_euscrawl(cfg: dict, spec: dict, src: EusCrawlSource,
                 validator: LangAwareValidator, corpus: dict | None = None):
    """Per-record pipeline: validate(lang) -> dedup -> pack -> manifest.

    Optional ``corpus`` overrides paths (e.g., smoke test with temp dir). Runs
    sequentially (single source; record lang must precede validation). Returns
    ``(state, stats)``.
    """
    ccfg = dict(cfg['corpus'])
    if corpus:
        ccfg.update(corpus)
    state = CrawlState.load(ccfg['state'])
    dedup = DedupStore(ccfg['dedup'])
    packer = CorpusPacker(ccfg['bin'], state)
    manifest_path = Path(ccfg['manifest'])
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    stats = {
        'accepted': 0,
        'bytes': 0,
        'rejected': Counter(),
        'lang_eu': 0,
        'lang_total': 0,
        'raw_bytes': 0,
    }

    with manifest_path.open('a', encoding='utf-8') as manifest:
        for doc in src.iter():
            stats['lang_total'] += 1
            if (doc.meta.get('lang') or '') in EU_LANGS:
                stats['lang_eu'] += 1
            stats['raw_bytes'] += len(doc.text_or_html)
            text = extract_doc(doc)
            ok, reason = validator.validate_lang(text, doc.meta.get('lang'))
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


def print_stats(spec_name: str, stats: dict, full_bytes: float | None,
                limit: int) -> None:
    """Prints the smoke-test throughput summary table."""
    acc = stats['accepted']
    rej = dict(stats['rejected'])
    kb_doc = stats['bytes'] / acc / 1024 if acc else 0.0
    pct_eu = (100.0 * stats['lang_eu'] / stats['lang_total']
              if stats['lang_total'] else 0.0)
    line = '-' * 52
    print(line)
    print(f"SMOKE {spec_name}  (sample {limit} docs processed)")
    print(line)
    print(f"  approved:           {acc}")
    print(f"  rejected:           {sum(rej.values())}  {rej}")
    print(f"  KB/doc (approved):  {kb_doc:.1f}")
    print(f"  lang=eu records:    {stats['lang_eu']}/{stats['lang_total']}  ({pct_eu:.1f}%)")
    if full_bytes and stats['raw_bytes'] > 0:
        factor = full_bytes / stats['raw_bytes']
        print(f"  extrapolation (to {full_bytes/1e9:.1f} GB): "
              f"~{stats['lang_total']*factor:.0f} records, "
              f"~{stats['bytes']*factor/1e6:.0f} MB approved, "
              f"~{acc*factor:.0f} docs")
    print(line)


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Build corpus from EusCrawl v1 free (bz2 tarball, streaming)')
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--tarball', default=None,
                        help='path to tarball (default: spec.tarball from config)')
    parser.add_argument('--limit', type=int, default=None,
                        help='max records to process (default: all)')
    parser.add_argument('--fasttext', action='store_true',
                        help='force real fastText on every record (default: skip if lang=eu)')
    parser.add_argument('--smoke', type=int, default=None, metavar='N',
                        help='process N records into temporary paths (does not touch real corpus)')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s',
                        stream=sys.stderr)
    with open(args.config, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    spec = find_source_spec(cfg, 'euscrawl')
    if spec is None:
        log.error("missing source 'euscrawl' in config.yaml (euscrawl section)")
        sys.exit(1)

    ccfg = cfg['corpus']
    tarball = Path(args.tarball or spec.get('tarball'))
    state = CrawlState.load(ccfg['state'])
    build_lock = acquire_build_lock(  # noqa: F841 — serialize builders
        ccfg, smoke=args.smoke is not None)

    corpus = None
    limit = args.limit
    done_path = Path(spec.get('done', 'data/corpus/euscrawl_done.jsonl'))
    if args.smoke is not None:
        tmp = Path(tempfile.mkdtemp(prefix='euscrawl_smoke_'))
        corpus = {
            'bin': str(tmp / 'corpus.bin'),
            'manifest': str(tmp / 'manifest.jsonl'),
            'state': str(tmp / 'state.json'),
            'dedup': str(tmp / 'dedup.jsonl'),
        }
        done_path = tmp / 'euscrawl_done.jsonl'   # smoke: do not touch real done file
        limit = args.smoke
        log.info("SMOKE: temporary paths in %s", tmp)

    validator = LangAwareValidator(merged_validation_config(cfg, spec),
                                   skip_fasttext=not args.fasttext)
    src = EusCrawlSource(spec, tarball, done_path, limit=limit, state=state)

    t0 = time.monotonic()
    state, stats = run_euscrawl(cfg, spec, src, validator, corpus=corpus)
    elapsed = time.monotonic() - t0

    log.info("DONE euscrawl: %d approved, %d bytes (%.2f MB)",
             stats['accepted'], stats['bytes'], stats['bytes'] / 1e6)
    log.info("rejections: %s", dict(stats['rejected']))
    log.info("total time: %.1f s", elapsed)

    if args.smoke is not None:
        # extrapolate to uncompressed JSONL (~2.1 GB), not bz2:
        print_stats(spec['name'], stats, 2.1e9, limit)


if __name__ == '__main__':
    main()
