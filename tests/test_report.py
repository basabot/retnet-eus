"""Tests for the purity report: tolerance to truncated/corrupted manifests."""
import json

from src.report import load_manifest, report


def test_load_manifest_tolera_linea_truncada(tmp_path):
    m = tmp_path / 'manifest.jsonl'
    m.write_text(
        '{"url": "a", "fuente": "fake", "bytes": 10, "palabras": 2}\n'
        '{"url": "trunca',          # last line truncated by a crash
        encoding='utf-8')
    docs = load_manifest(m)
    assert len(docs) == 1
    assert docs[0]['url'] == 'a'


def test_load_manifest_tolera_linea_corrupta_intermedia(tmp_path):
    m = tmp_path / 'manifest.jsonl'
    m.write_text(
        '{"url": "a"}\n'
        '{corrupto}\n'
        '{"url": "b"}\n',
        encoding='utf-8')
    assert [d['url'] for d in load_manifest(m)] == ['a', 'b']


def test_report_con_corpus_y_estado(tmp_path):
    binp = tmp_path / 'corpus.bin'
    binp.write_bytes(b'kaixo kaixo mundua')
    m = tmp_path / 'manifest.jsonl'
    m.write_text(
        json.dumps({'url': 'a', 'fuente': 'fake', 'licencia': 'CC0',
                    'sha256': 'x', 'palabras': 3, 'bytes': 17}) + '\n'
        '{"url": "trunca',          # truncated: ignored
        encoding='utf-8')
    s = tmp_path / 'state.json'
    s.write_text(json.dumps({'visited': ['a'], 'counters': {'short': 2},
                             'approved': 1, 'corpus_bytes': 17, 'cursors': {}}),
                 encoding='utf-8')
    out = report(binp, m, s)
    assert '| fake | 1 |' in out            # only the valid doc
    assert '**Total**: 1 docs' in out
    assert '| short | 2 |' in out
    assert 'Entropía' in out


def test_report_corpus_vacio(tmp_path):
    out = report(tmp_path / 'no.bin', tmp_path / 'no.jsonl', None)
    assert 'corpus vacío' in out
