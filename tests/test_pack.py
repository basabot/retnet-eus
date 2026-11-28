"""Tests for the incremental binary packer (append + counter + resume)."""
from types import SimpleNamespace

from src.crawler import CrawlState
from src.pack import CorpusPacker


def test_append_incremental_y_contador(tmp_path):
    state = SimpleNamespace(corpus_bytes=None)
    packer = CorpusPacker(tmp_path / 'corpus.bin', state)
    assert packer.append(b'abc') == 3
    assert packer.append(b'de') == 2
    assert state.corpus_bytes == 5
    assert packer.total_bytes == 5
    assert (tmp_path / 'corpus.bin').stat().st_size == 5


def test_resume_desde_fichero_existente(tmp_path):
    path = tmp_path / 'corpus.bin'
    state = SimpleNamespace(corpus_bytes=None)
    CorpusPacker(path, state).append(b'12345')
    # resume with fresh state: byte counter is recovered from the existing file
    fresh = SimpleNamespace(corpus_bytes=None)
    packer = CorpusPacker(path, fresh)
    assert fresh.corpus_bytes == 5
    packer.append(b'67')
    assert fresh.corpus_bytes == 7
    assert path.stat().st_size == 7


def test_crawl_state_como_estado(tmp_path):
    st = CrawlState()
    packer = CorpusPacker(tmp_path / 'c.bin', st)
    packer.append(b'xyz')
    assert st.corpus_bytes == 3
