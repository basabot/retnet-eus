"""Tests for per-source validation overrides."""
import json
from pathlib import Path
from types import SimpleNamespace

from scripts.build_corpus import run
from src.sources import RawDoc, find_source_spec
from src.validate import DocumentValidator, merged_validation_config

DETECTOR = SimpleNamespace(predict=lambda t: ('__label__eu', 0.99))


def test_merged_config_override_y_herencia():
    cfg = {'validation': {'min_words': 300, 'fasttext_prob': 0.95,
                          'fasttext_model': 'x',
                          'bilingual_stopword_ratio': 0.05}}
    # partial override: remaining fields inherit from global
    spec = {'name': 'euwikipedia', 'validation': {'min_words': 150}}
    merged = merged_validation_config(cfg, spec)['validation']
    assert merged['min_words'] == 150          # override
    assert merged['fasttext_prob'] == 0.95      # inherited
    assert merged['bilingual_stopword_ratio'] == 0.05
    # no spec / no validation key: global untouched
    assert merged_validation_config(cfg, None)['validation']['min_words'] == 300
    assert merged_validation_config(
        cfg, {'name': 'x'})['validation']['min_words'] == 300


def test_find_source_spec():
    cfg = {'sources': {'wiki_api': [{'name': 'euwikipedia'}],
                       'susa': [{'name': 'susa', 'validation':
                                 {'fasttext_prob': 0.85}}]}}
    assert find_source_spec(cfg, 'euwikipedia')['name'] == 'euwikipedia'
    assert find_source_spec(cfg, 'susa')['validation']['fasttext_prob'] == 0.85
    assert find_source_spec(cfg, 'noexiste') is None


SHORT_DOC = ' '.join(['etxea', 'gizona', 'neska', 'liburua', 'mendia'] * 3)  # 15w
LONG_DOC = ' '.join(['etxea', 'gizona', 'neska', 'mutila', 'ikaslea',
                     'irakaslea', 'eskola', 'liburua', 'umea', 'mendia'] * 40)


def make_cfg(tmp_path: Path) -> dict:
    return {
        'politeness': {'delay_s': 0.0, 'timeout_s': 2, 'retries': 1},
        'validation': {'min_words': 300, 'fasttext_prob': 0.95,
                       'fasttext_model': 'no-existe',
                       'bilingual_stopword_ratio': 0.05},
        'sources': {
            # wiki with min_words=10 override: SHORT_DOC (15w) must pass
            'wiki_api': [{'name': 'wiki_ov', 'api_url': 'x', 'namespace': 0,
                          'license': 'CC0',
                          'validation': {'min_words': 10}}],
        },
        'corpus': {
            'bin': str(tmp_path / 'corpus.bin'),
            'manifest': str(tmp_path / 'manifest.jsonl'),
            'state': str(tmp_path / 'state.json'),
            'dedup': str(tmp_path / 'dedup.jsonl'),
            'checkpoint_every': 5,
        },
    }


class ListSource:
    def __init__(self, docs):
        self.docs = docs

    def iter(self):
        yield from self.docs


def test_override_aplicado_en_build(tmp_path):
    """Source 'wiki_ov' (min_words=10) accepts SHORT_DOC; a source without
    an override (html) rejects the same doc as 'short'."""
    cfg = make_cfg(tmp_path)
    validator = DocumentValidator(cfg, detector=DETECTOR)

    sources = [
        ('wiki_ov', ListSource([RawDoc('http://w/s', SHORT_DOC, True,
                                       'wiki_ov', 'CC0'),
                                RawDoc('http://w/l', LONG_DOC, True,
                                       'wiki_ov', 'CC0')])),
        ('html_plain', ListSource([RawDoc('http://h/s', SHORT_DOC, True,
                                          'html_plain', 'CC0')])),
    ]
    state = run(cfg, sources_iter=sources, validator=validator)

    # wiki_ov: both accepted (override 10 words < 15)
    # html_plain: rejected as short (global 300)
    assert state.approved == 2
    assert state.counters['short'] == 1
    manifest = [json.loads(l) for l in
                (tmp_path / 'manifest.jsonl').read_text().splitlines()]
    assert {m['fuente'] for m in manifest} == {'wiki_ov'}


def test_override_fasttext_prob_libros(tmp_path):
    """Book source with fasttext_prob 0.85 accepts p=0.90 doc; global source
    (0.95) rejects the same doc as non_eu."""
    cfg = make_cfg(tmp_path)
    cfg['sources'] = {
        'susa': [{'name': 'susa', 'license': 'x',
                  'validation': {'fasttext_prob': 0.85}}],
    }
    det = SimpleNamespace(predict=lambda t: ('__label__eu', 0.90))
    validator = DocumentValidator(cfg, detector=det)

    sources = [
        ('susa', ListSource([RawDoc('http://s/1', LONG_DOC, True,
                                    'susa', 'x')])),
        ('html_plain', ListSource([RawDoc('http://h/1', LONG_DOC, True,
                                          'html_plain', 'CC0')])),
    ]
    state = run(cfg, sources_iter=sources, validator=validator)
    assert state.approved == 1                 # only susa passes
    assert state.counters['non_eu'] == 1       # html with 0.90 < 0.95
