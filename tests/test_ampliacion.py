"""Tests for curriculum ordering and dump builds (offline).

- ``test_curriculum``: run() orders the source plan according to
  ``curriculum_order`` (unlisted sources go at the end).
- ``test_wikidump_source``: WikiDumpSource iterates a synthetic dump
  (ns0, redirects, shorts) and respects title-based resume.
"""
import bz2
import json
from pathlib import Path
from types import SimpleNamespace

from scripts.build_wikidump import WikiDumpSource
from src.crawler import CrawlState
from src.validate import DocumentValidator

PALABRAS = ('etxea gizona neska mutila ikaslea irakaslea eskola '
            'mutilak liburua umea mendia ibaia basoa urtea gaua eguna '
            'haizea hondartza itsasoa argia ')
GOOD = PALABRAS * 10                        # ~210 words
SHORT = 'kaixo bakarrik'


def make_cfg(tmp_path: Path, order=None) -> dict:
    cfg = {
        'politeness': {'delay_s': 0.0, 'timeout_s': 2, 'retries': 1},
        'validation': {'min_words': 150, 'fasttext_prob': 0.95,
                       'fasttext_model': 'no-existe',
                       'bilingual_stopword_ratio': 0.05},
        'corpus': {
            'bin': str(tmp_path / 'corpus.bin'),
            'manifest': str(tmp_path / 'manifest.jsonl'),
            'state': str(tmp_path / 'state.json'),
            'dedup': str(tmp_path / 'dedup.jsonl'),
            'checkpoint_every': 2,
        },
        'sources': {'wikidump': [
            {'name': 'euwiki-dump', 'license': 'CC-BY-SA-4.0',
             'validation': {'min_words': 150}}]},
    }
    if order is not None:
        cfg['curriculum_order'] = order
    return cfg


def _write_dump(path: Path, pages):
    parts = ['<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.11/">']
    for p in pages:
        redir = '<redirect title="X"/>' if p.get('redirect') else ''
        parts.append(
            f'<page><title>{p["title"]}</title><ns>{p.get("ns", 0)}</ns>'
            f'{redir}'
            f'<revision><text xml:space="preserve">{p["text"]}</text>'
            f'</revision></page>')
    parts.append('</mediawiki>')
    with bz2.BZ2File(str(path), 'w') as f:
        f.write(''.join(parts).encode('utf-8'))


def test_wikidump_source_itera_y_resume(tmp_path):
    dump = tmp_path / 'd.xml.bz2'
    _write_dump(dump, [
        {'title': 'Artikulu ona', 'text': GOOD},
        {'title': 'Redirect', 'redirect': True, 'text': '#BIRZUZENDU'},
        {'title': 'Laburra', 'text': SHORT},
        {'title': 'Txikipedia:Ez', 'ns': 104, 'text': GOOD},
    ])
    done = tmp_path / 'done.jsonl'
    spec = {'name': 'euwiki-dump', 'license': 'CC-BY-SA-4.0'}
    src = WikiDumpSource(spec, dump, done)
    docs = list(src.iter())
    # ns0, no redirects; short doc passes here (validation runs later)
    assert [d.meta['title'] for d in docs] == ['Artikulu ona', 'Laburra']
    assert docs[0].url == 'https://eu.wikipedia.org/wiki/Artikulu_ona'
    assert docs[0].source == 'euwiki-dump'

    # resume: second instance does not re-emit completed titles
    src2 = WikiDumpSource(spec, dump, done)
    assert list(src2.iter()) == []


def test_wikidump_end_to_end(tmp_path):
    from scripts.build_corpus import run
    dump = tmp_path / 'd.xml.bz2'
    _write_dump(dump, [
        {'title': 'Artikulu ona', 'text': GOOD},
        {'title': 'Laburra', 'text': SHORT},
    ])
    cfg = make_cfg(tmp_path)
    detector = SimpleNamespace(predict=lambda t: ('__label__eu', 0.99))
    validator = DocumentValidator(cfg, detector=detector)
    src = WikiDumpSource({'name': 'euwiki-dump', 'license': 'CC-BY-SA-4.0'},
                         dump, tmp_path / 'done.jsonl')
    state = run(cfg, sources_iter=[('euwiki-dump', src)], validator=validator,
                max_workers=1)
    assert state.approved == 1
    assert state.counters['short'] == 1
    lines = [json.loads(l) for l in
             (tmp_path / 'manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    assert lines[0]['fuente'] == 'euwiki-dump'
    assert lines[0]['licencia'] == 'CC-BY-SA-4.0'


def test_curriculum_order_planifica(tmp_path):
    from scripts.build_corpus import run
    from src.sources import RawDoc

    def mk_source(nombre: str, texto: str):
        class S:
            def iter(self):
                yield RawDoc(f'http://w/{nombre}', texto, True, nombre, 'CC0')
        return S()

    cfg = make_cfg(tmp_path, order=['zeta', 'alfa', 'mikel'])
    detector = SimpleNamespace(predict=lambda t: ('__label__eu', 0.99))
    validator = DocumentValidator(cfg, detector=detector)
    # intentionally UNORDERED plan: alfa, mikel, zeta (distinct texts)
    plan = [('alfa', mk_source('alfa', 'alfa ' + GOOD)),
            ('mikel', mk_source('mikel', 'mikel ' + GOOD)),
            ('zeta', mk_source('zeta', 'zeta ' + GOOD))]
    state = run(cfg, sources_iter=plan, validator=validator, max_workers=1)

    lines = [json.loads(l) for l in
             (tmp_path / 'manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    urls = [l['url'] for l in lines]
    assert urls == ['http://w/zeta', 'http://w/alfa', 'http://w/mikel']
    assert state.approved == 3
