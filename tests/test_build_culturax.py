"""Tests for scripts/build_culturax: offline (synthetic iterator).

Verifies pipeline filtering (min_words 30 + fasttext 0.85 + bilingual
+ code + dedup) and URL-based resume (CulturaX-eu does NOT expose an id field).
"""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.build_culturax import (CulturaXSource, open_dataset,  # noqa: F401
                                    run_culturax)
from src.validate import DocumentValidator, merged_validation_config

GOOD_TEXT = ('Etxea mendiaren ondoan dago eta urte osoan eguzkiak '
             'argitzen du. Basoan badaude zuhaitz handiak eta ibaia '
             'hondartzara doa. ' * 10)          # ~150 words (min 30)


def make_cfg(tmp_path: Path) -> dict:
    return {
        'politeness': {'delay_s': 0.0, 'timeout_s': 2, 'retries': 1},
        'validation': {'min_words': 300, 'fasttext_prob': 0.95,
                       'fasttext_model': 'no-existe',
                       'bilingual_stopword_ratio': 0.05},
        'corpus': {
            'bin': str(tmp_path / 'corpus.bin'),
            'manifest': str(tmp_path / 'manifest.jsonl'),
            'state': str(tmp_path / 'state.json'),
            'dedup': str(tmp_path / 'dedup.jsonl'),
            'checkpoint_every': 2,
        },
        'sources': {'culturax': [{'name': 'culturax-eu',
                                  'validation': {'min_words': 30,
                                                 'fasttext_prob': 0.85}}]},
    }


def fake_records():
    return iter([
        {'url': 'https://x.eu/a', 'text': GOOD_TEXT},
        {'url': 'https://x.eu/b', 'text': 'oso laburra'},        # short
        {'url': 'https://x.eu/c', 'text': GOOD_TEXT.upper()},    # dup of a
    ])


_EU_DETECTOR = SimpleNamespace(predict=lambda t: ('__label__eu', 0.99))


def test_culturax_source_con_resume_por_url(tmp_path):
    done = tmp_path / 'cx_done.jsonl'
    src = CulturaXSource({'name': 'culturax-eu'}, done, token='t',
                         records_iter=fake_records())
    docs = list(src.iter())
    assert [d.source for d in docs] == ['culturax-eu'] * 3
    assert docs[0].is_plain_text is True
    # resume by URL (CulturaX has no id): already marked URLs are not re-emitted
    src2 = CulturaXSource({'name': 'culturax-eu'}, done, token='t',
                          records_iter=fake_records())
    assert list(src2.iter()) == []


def test_culturax_pipeline_filtra(tmp_path):
    cfg = make_cfg(tmp_path)
    spec = cfg['sources']['culturax'][0]      # carries the min_words 30 override
    validator = DocumentValidator(merged_validation_config(cfg, spec),
                                  detector=_EU_DETECTOR)
    src = CulturaXSource({'name': 'culturax-eu'}, tmp_path / 'cx_done.jsonl',
                         token='t', records_iter=fake_records())
    _, stats = run_culturax(cfg, spec, src, validator)
    assert stats['accepted'] == 1           # only 'a' (b short, c dup)
    assert dict(stats['rejected']) == {'short': 1, 'dup': 1}
    lines = [json.loads(l) for l in
             (tmp_path / 'manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [l['url'] for l in lines] == ['https://x.eu/a']
    assert lines[0]['fuente'] == 'culturax-eu'
    assert lines[0]['licencia'] == 'CulturaX (CC/mixed)'


def test_culturax_sin_token_error_claro(tmp_path):
    with pytest.raises(RuntimeError, match='HF_TOKEN'):
        CulturaXSource({'name': 'culturax-eu'}, tmp_path / 'cx_done.jsonl',
                       token=None, records_iter=None)


def test_open_dataset_import_error(monkeypatch, tmp_path):
    """Without datasets installed, raises a clear, actionable error."""
    import sys
    monkeypatch.setitem(sys.modules, 'datasets', None)
    with pytest.raises(RuntimeError, match='pip install'):
        open_dataset('t', {'dataset': 'x', 'config': 'eu'}, None)
