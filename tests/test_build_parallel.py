"""Tests for the parallel build writer lock: corpus and manifest integrity."""
import json
import threading
from pathlib import Path
from types import SimpleNamespace

from scripts.build_corpus import run
from src.validate import DocumentValidator

DETECTOR = SimpleNamespace(predict=lambda t: ('__label__eu', 0.99))


def make_cfg(tmp_path: Path) -> dict:
    return {
        'politeness': {'delay_s': 0.0, 'timeout_s': 2, 'retries': 1},
        'validation': {'min_words': 5, 'fasttext_prob': 0.95,
                       'fasttext_model': 'no-existe',
                       'bilingual_stopword_ratio': 0.05},
        'corpus': {
            'bin': str(tmp_path / 'corpus.bin'),
            'manifest': str(tmp_path / 'manifest.jsonl'),
            'state': str(tmp_path / 'state.json'),
            'dedup': str(tmp_path / 'dedup.jsonl'),
            'raw_tmp': str(tmp_path / 'tmp'),
            'checkpoint_every': 7,
        },
    }


class SlowSource:
    """Source with N distinct docs; adds jitter to induce race conditions."""

    def __init__(self, prefix: str, n: int):
        self.prefix = prefix
        self.n = n

    def iter(self):
        from src.sources import RawDoc
        for i in range(self.n):
            threading.Event().wait(0.0005)  # inter-thread jitter
            yield RawDoc(
                url=f'http://x/{self.prefix}/{i}',
                text_or_html=f'{self.prefix} doc numero {i} '.join(
                    ['etxea gizona neska'] * 4),
                is_plain_text=True, source=self.prefix, license='CC0')


def test_writer_lock_2_hilos_corpus_integro(tmp_path):
    cfg = make_cfg(tmp_path)
    validator = DocumentValidator(cfg, detector=DETECTOR)
    sources = [('alpha', SlowSource('alpha', 120)),
               ('beta', SlowSource('beta', 120))]
    state = run(cfg, sources_iter=sources, validator=validator,
                max_workers=2)

    corpus = (tmp_path / 'corpus.bin').read_bytes()
    assert len(corpus) > 0
    assert state.approved == 240
    assert state.corpus_bytes == len(corpus)

    # manifest: 240 well-formed JSON lines (none interleaved/corrupted)
    lines = (tmp_path / 'manifest.jsonl').read_text(
        encoding='utf-8').splitlines()
    assert len(lines) == 240
    for line in lines:
        d = json.loads(line)          # raises if two threads interleaved writes
        assert d['fuente'] in ('alpha', 'beta')

    # no unexpected rejections
    assert dict(state.counters) == {}

    # resume: identical second pass appends nothing (all dup)
    state2 = run(cfg, sources_iter=sources,
                 validator=DocumentValidator(cfg, detector=DETECTOR),
                 max_workers=2)
    assert state2.approved == 240
    assert state2.counters['dup'] == 240
    assert (tmp_path / 'corpus.bin').stat().st_size == len(corpus)
    assert len((tmp_path / 'manifest.jsonl').read_text(
        encoding='utf-8').splitlines()) == 240
