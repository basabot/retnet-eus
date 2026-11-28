"""Tests for scripts/build_euscrawl: offline (synthetic bz2 tarball).

Verifies streaming from a bz2 tarball (without extracting JSONL to disk),
fastText skipping on declared language (lang=eu), rejection of Spanish/short
docs, and id-based resume (done JSONL).
"""
import io
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

from scripts.build_euscrawl import (EU_LANGS, LangAwareValidator,  # noqa: F401
                                    EusCrawlSource, iter_jsonl_lines,
                                    run_euscrawl)
from src.validate import DocumentValidator, merged_validation_config

GOOD_TEXT = ('Etxea mendiaren ondoan dago eta urte osoan eguzkiak '
             'argitzen du. Basoan badaude zuhaitz handiak eta ibaia '
             'hondartzara doa. ' * 10)          # ~150 words (min 30)
SHORT_TEXT = 'oso laburra da hau'               # < 30 words

RECORDS = [
    {'id': 'eu1', 'lang': 'eu', 'url': 'https://x.eu/eu1',
     'license': 'cc-by-sa 3.0', 'text': GOOD_TEXT},
    {'id': 'es1', 'lang': 'es', 'url': 'https://x.eu/es1',
     'license': 'cc-by-nc-nd', 'text': GOOD_TEXT},
    {'id': 'c1', 'lang': 'eu', 'url': 'https://x.eu/c1',
     'license': 'cc0', 'text': SHORT_TEXT},
]


def make_tarball(path: Path, records):
    """Create a synthetic bz2 tarball containing a .jsonl member."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:bz2') as tf:
        data = ('\n'.join(json.dumps(r) for r in records) + '\n').encode('utf-8')
        info = tarfile.TarInfo('euscrawl-v1-free-jsonl/euscrawl-v1.free.jsonl')
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    path.write_bytes(buf.getvalue())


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
        'sources': {'euscrawl': [{'name': 'euscrawl',
                                  'validation': {'min_words': 30,
                                                 'fasttext_prob': 0.85}}]},
    }


# rejecting detector: fails if invoked (Spanish / forced fastText)
_ES_DETECTOR = SimpleNamespace(
    predict=lambda t: ('__label__es', 0.99))


def test_iter_jsonl_lines_streaming(tmp_path):
    tar = tmp_path / 'c.tbz2'
    make_tarball(tar, RECORDS)
    lines = list(iter_jsonl_lines(tar))
    assert len(lines) == 3
    assert json.loads(lines[0])['id'] == 'eu1'


def test_euscrawl_source_con_resume_y_licencia_real(tmp_path):
    tar = tmp_path / 'c.tbz2'
    make_tarball(tar, RECORDS)
    done = tmp_path / 'done.jsonl'
    spec = {'name': 'euscrawl'}
    src = EusCrawlSource(spec, tar, done)
    docs = list(src.iter())
    assert [d.meta['id'] for d in docs] == ['eu1', 'es1', 'c1']
    # actual record license, not the spec fallback
    assert docs[0].license == 'cc-by-sa 3.0'
    assert docs[1].license == 'cc-by-nc-nd'
    # resume: already-marked ids are not re-emitted
    src2 = EusCrawlSource(spec, tar, done)
    assert list(src2.iter()) == []


def test_euscrawl_pipeline_solo_eu_pasa(tmp_path):
    from src.crawler import CrawlState
    tar = tmp_path / 'c.tbz2'
    make_tarball(tar, RECORDS)
    cfg = make_cfg(tmp_path)
    spec = cfg['sources']['euscrawl'][0]      # carries the min_words 30 override
    validator = LangAwareValidator(merged_validation_config(cfg, spec),
                                   skip_fasttext=True, detector=_ES_DETECTOR)
    src = EusCrawlSource(spec, tar, tmp_path / 'done.jsonl')
    state, stats = run_euscrawl(cfg, spec, src, validator)
    assert stats['accepted'] == 1            # only the eu doc
    assert dict(stats['rejected']) == {'non_eu': 1, 'short': 1}
    lines = [json.loads(l) for l in
             (tmp_path / 'manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [l['url'] for l in lines] == ['https://x.eu/eu1']
    assert lines[0]['licencia'] == 'cc-by-sa 3.0'   # actual record license
    assert lines[0]['fuente'] == 'euscrawl'
    assert state.approved == 1


def test_euscrawl_fasttext_forzado_rechaza_eu(tmp_path):
    """With --fasttext (skip_fasttext=False), eu docs also run through the detector."""
    tar = tmp_path / 'c.tbz2'
    make_tarball(tar, RECORDS[:1])            # only the eu record
    cfg = make_cfg(tmp_path)
    spec = cfg['sources']['euscrawl'][0]      # carries the min_words 30 override
    validator = LangAwareValidator(merged_validation_config(cfg, spec),
                                   skip_fasttext=False, detector=_ES_DETECTOR)
    src = EusCrawlSource(spec, tar, tmp_path / 'done.jsonl')
    _, stats = run_euscrawl(cfg, spec, src, validator)
    assert stats['accepted'] == 0
    assert dict(stats['rejected']) == {'non_eu': 1}


def test_euscrawl_cursor_en_state(tmp_path):
    from src.crawler import CrawlState
    tar = tmp_path / 'c.tbz2'
    make_tarball(tar, RECORDS)
    cfg = make_cfg(tmp_path)
    spec = cfg['sources']['euscrawl'][0]      # carries the min_words 30 override
    state = CrawlState.load(str(tmp_path / 'state.json'))
    src = EusCrawlSource(spec, tar, tmp_path / 'done.jsonl', state=state)
    validator = LangAwareValidator(merged_validation_config(cfg, spec),
                                   skip_fasttext=True, detector=_ES_DETECTOR)
    run_euscrawl(cfg, spec, src, validator)
    assert state.cursors['euscrawl']['last_id'] == 'c1'
