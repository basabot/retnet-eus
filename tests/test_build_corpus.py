"""End-to-end tests for build_corpus.run() with fake sources (offline)."""
import json
from pathlib import Path
from types import SimpleNamespace

from scripts.build_corpus import run
from src.charset import to_uint8
from src.crawler import CrawlState
from src.dedup import digest_text
from src.extract import clean_plain_text
from src.sources import RawDoc
from src.validate import DocumentValidator

PALABRAS_1 = ['etxea', 'gizona', 'neska', 'mutila', 'ikaslea', 'irakaslea',
              'eskola', 'mutilak', 'liburua', 'umea']
PALABRAS_2 = ['mendia', 'ibaia', 'basoa', 'urtea', 'gaua', 'eguna',
              'haizea', 'hondartza', 'itsasoa', 'argia']
GOOD1 = ' '.join(PALABRAS_1 * 40)   # 400 words
GOOD2 = ' '.join(PALABRAS_2 * 40)   # 400 distinct words

DETECTOR = SimpleNamespace(predict=lambda t: ('__label__eu', 0.99))


class FakeSource:
    """Fake source: yields fixed RawDocs (reusable across runs)."""

    def __init__(self, docs):
        self.docs = docs

    def iter(self):
        yield from self.docs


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
    }


def fake_docs():
    return FakeSource([
        RawDoc('http://w/1', GOOD1, True, 'fake', 'CC0'),
        RawDoc('http://w/2', 'kaixo bakarrik', True, 'fake', 'CC0'),   # short
        RawDoc('http://w/3', GOOD2, True, 'fake', 'CC0'),
        RawDoc('http://w/4', GOOD1.upper(), True, 'fake', 'CC0'),      # dup of 1
    ])


def expected_bytes():
    return (to_uint8(clean_plain_text(GOOD1))
            + to_uint8(clean_plain_text(GOOD2)))


def test_end_to_end_corpus_manifest_state(tmp_path):
    cfg = make_cfg(tmp_path)
    validator = DocumentValidator(cfg, detector=DETECTOR)
    state = run(cfg, sources_iter=[('fake', fake_docs())], validator=validator)

    # corpus.bin: only the 2 valid docs, in order
    data = (tmp_path / 'corpus.bin').read_bytes()
    assert data == expected_bytes()
    assert state.corpus_bytes == len(data)

    # manifest: 2 valid lines
    lines = [json.loads(l) for l in
             (tmp_path / 'manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [l['url'] for l in lines] == ['http://w/1', 'http://w/3']
    assert lines[0]['fuente'] == 'fake'
    assert lines[0]['licencia'] == 'CC0'
    assert lines[0]['sha256'] == digest_text(GOOD1)
    assert lines[0]['bytes'] == len(to_uint8(clean_plain_text(GOOD1)))
    assert lines[1]['sha256'] == digest_text(GOOD2)

    # state roundtrip from disk
    st2 = CrawlState.load(tmp_path / 'state.json')
    assert st2.approved == 2
    assert dict(st2.counters) == {'short': 1, 'dup': 1}
    assert st2.corpus_bytes == len(data)

    # dedup persisted with the 2 approved hashes
    hashes = [json.loads(l)['sha256'] for l in
              (tmp_path / 'dedup.jsonl').read_text().splitlines()]
    assert set(hashes) == {digest_text(GOOD1), digest_text(GOOD2)}


def test_segunda_pasada_no_duplica_nada(tmp_path):
    """Resume/idempotency: re-running with the same state writes nothing new."""
    cfg = make_cfg(tmp_path)
    validator = DocumentValidator(cfg, detector=DETECTOR)
    run(cfg, sources_iter=[('fake', fake_docs())], validator=validator)
    size_after_first = (tmp_path / 'corpus.bin').stat().st_size
    manifest_first = (tmp_path / 'manifest.jsonl').read_text()

    # second pass (same docs): all are dup/short -> corpus unchanged
    state = run(cfg, sources_iter=[('fake', fake_docs())], validator=validator)
    assert (tmp_path / 'corpus.bin').stat().st_size == size_after_first
    assert (tmp_path / 'manifest.jsonl').read_text() == manifest_first
    assert state.approved == 2                       # unchanged
    assert state.counters['dup'] == 4                # 1 (1st) + 3 (2nd, cumulative)
    assert state.counters['short'] == 2              # short on both passes
