"""Tests for scripts/build_oscar: offline (synthetic records).

Injects ``records_iter`` into OscarSource and verifies the full pipeline
via ``build_corpus.run`` (validator with fake detector).
"""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.build_oscar import OscarSource, open_dataset
from src.crawler import CrawlState
from src.sources import RawDoc
from src.validate import DocumentValidator

GOOD_TEXT = ('Etxea mendiaren ondoan dago eta urte osoan eguzkiak '
             'argitzen du. Basoan badaude zuhaitz handiak eta ibaia '
             'hondartzara doa. ' * 10)          # ~150 words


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
        'sources': {'oscar': [{'name': 'oscar-eu', 'license': 'X',
                               'validation': {'min_words': 150}}]},
    }


def fake_records():
    return iter([
        {'id': 'aaa', 'text': GOOD_TEXT},
        {'id': 'bbb', 'text': 'oso laburra'},                  # short
        {'id': 'ccc', 'text': GOOD_TEXT.upper()},              # dup of aaa
    ])


def test_oscar_source_yields_rawdocs_con_resume(tmp_path):
    done = tmp_path / 'oscar_done.jsonl'
    src = OscarSource({'name': 'oscar-eu'}, done, token='t',
                      records_iter=fake_records())
    docs = list(src.iter())
    assert [d.source for d in docs] == ['oscar-eu', 'oscar-eu', 'oscar-eu']
    assert docs[0].is_plain_text is True
    assert docs[0].url == 'oscar-eu:aaa'
    # resume: already-marked ids are not re-emitted
    src2 = OscarSource({'name': 'oscar-eu'}, done, token='t',
                       records_iter=fake_records())
    assert [d.url for d in src2.iter()] == []


def test_oscar_end_to_end_pipeline(tmp_path):
    from scripts.build_corpus import run
    cfg = make_cfg(tmp_path)
    detector = SimpleNamespace(predict=lambda t: ('__label__eu', 0.99))
    validator = DocumentValidator(cfg, detector=detector)
    src = OscarSource({'name': 'oscar-eu'}, tmp_path / 'oscar_done.jsonl',
                      token='t', records_iter=fake_records())
    state = run(cfg, sources_iter=[('oscar-eu', src)], validator=validator,
                max_workers=1)
    assert state.approved == 1          # only 'aaa' (bbb short, ccc dup)
    lines = [json.loads(l) for l in
             (tmp_path / 'manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [l['url'] for l in lines] == ['oscar-eu:aaa']
    assert lines[0]['fuente'] == 'oscar-eu'


def test_oscar_sin_token_error_claro(tmp_path):
    with pytest.raises(RuntimeError, match='HF_TOKEN'):
        OscarSource({'name': 'oscar-eu'}, tmp_path / 'oscar_done.jsonl',
                    token=None, records_iter=None)


def test_open_dataset_import_error(monkeypatch, tmp_path):
    """Without datasets installed, raises a clear, actionable error."""
    import sys
    monkeypatch.setitem(sys.modules, 'datasets', None)
    with pytest.raises(RuntimeError, match='pip install'):
        open_dataset('t', {'dataset': 'x', 'config': 'eu'}, None)
