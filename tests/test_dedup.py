"""Tests for SHA-256 deduplication (pure lookup + explicit registration)."""
import pytest

from src.dedup import DedupStore, normalize_for_hash


def test_normalizacion_hash():
    assert (normalize_for_hash('Kaixo  Mundua.  Hau da')
            == normalize_for_hash('kaixo mundua. hau da'))


def test_is_dup_es_consulta_pura(tmp_path):
    store = DedupStore(tmp_path / 'dedup.jsonl')
    t = 'Kaixo mundua proba'
    assert store.is_dup(t) is False
    assert store.is_dup(t) is False  # does not register: remains unseen
    assert store.add(t) == store.digest(t)
    assert store.is_dup(t) is True


def test_duplicado_normalizado(tmp_path):
    store = DedupStore(tmp_path / 'dedup.jsonl')
    store.add('Kaixo  Mundua. Hau proba bat da')
    # same text, different casing and spacing -> dup
    assert store.is_dup('kaixo mundua. hau proba bat da') is True
    assert store.is_dup('Beste testu erabat desberdina da hau') is False


def test_add_despues_de_append_orden_seguro(tmp_path):
    """build_corpus pattern: check -> append -> add (simulated here)."""
    store = DedupStore(tmp_path / 'dedup.jsonl')
    texto = 'Lehenengo testua luzea da'
    assert store.is_dup(texto) is False
    # ... corpus append (omitted) ...
    store.add(texto)
    # simulated crash + resume: hash is already persisted on disk
    store2 = DedupStore(tmp_path / 'dedup.jsonl')
    assert store2.is_dup('lehenengo testua luzea da') is True
    assert store2.is_dup('Bigarren testu desberdina') is False


def test_linea_corrupta_ignorada(tmp_path):
    path = tmp_path / 'dedup.jsonl'
    path.write_text('{"sha256": "abc"}\n{corrupto\n', encoding='utf-8')
    store = DedupStore(path)
    assert store.seen == {'abc'}


# --------------------------------------------------------------- race condition
def test_build_lock_excluyente(tmp_path):
    """Two concurrent builds cannot open the corpus at the same time (measured
    race: 5,570 duplicate SHAs from parallel builds)."""
    from src.dedup import BuildLock, LockHeldError
    lock = BuildLock(tmp_path / "corpus.lock")
    with lock:
        otro = BuildLock(tmp_path / "corpus.lock")
        with pytest.raises(LockHeldError):
            otro.acquire(timeout=0.1)
    # released after exiting with block: can be reacquired
    with BuildLock(tmp_path / "corpus.lock"):
        pass


def test_manifest_sin_sha_duplicados(tmp_path):
    """Post-build invariant: no duplicate sha256 entries in the manifest."""
    import json as _json
    from src.dedup import assert_manifest_unique
    m = tmp_path / "manifest.jsonl"
    m.write_text("\n".join(_json.dumps({"sha256": s, "bytes": 10})
                           for s in ["a", "b", "a"]) + "\n")
    with pytest.raises(AssertionError, match="a"):
        assert_manifest_unique(m)
    m.write_text("\n".join(_json.dumps({"sha256": s, "bytes": 10})
                           for s in ["a", "b", "c"]) + "\n")
    assert assert_manifest_unique(m) == 3
