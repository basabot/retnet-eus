"""Offline unit tests for scripts/build_latxa.py (strict open-license streaming builder)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_latxa import (
    build_latxa_corpus,
    is_open_license,
    is_poetry_blocked,
)
from src.evalstrat import StratifiedDevEvaluator


def test_is_open_license_commercial_policy():
    """open-commercial allows CC0/PD/CC-BY/CC-BY-SA and rejects NC, ND, and empty."""
    for ok in (
        "cc-by-sa 3.0",
        "CC-BY-SA 4.0",
        "cc-by-sa",
        "cc by 4.0",
        "CC0 1.0",
        "public domain",
        "Public Domain",
        "MIT",
        "Apache-2.0",
    ):
        assert is_open_license(ok, "open-commercial") is True, f"should accept {ok!r}"

    for bad in (
        "",
        None,
        "<NONE>",
        "unknown",
        "all rights reserved",
        "cc-by-nc-nd",
        "cc-by-nc-nd 3.0",
        "cc-by-nc 4.0",
        "cc-by-nc-sa 4.0",
        "cc-by-nd 4.0",
        "copyright 2024",
    ):
        assert is_open_license(bad, "open-commercial") is False, f"should reject {bad!r}"


def test_is_open_license_nc_policy():
    """open-nc allows CC-BY-NC(-SA) while still rejecting ND and empty licenses."""
    assert is_open_license("cc-by-nc 4.0", "open-nc") is True
    assert is_open_license("cc-by-nc-sa 4.0", "open-nc") is True
    assert is_open_license("cc-by-nc-nd 3.0", "open-nc") is False
    assert is_open_license("", "open-nc") is False


def test_poetry_domain_filter():
    """Blocks BDB, Armiarma, and Phase 3 markers to keep the base model poetry-blind."""
    assert is_poetry_blocked({"url": "https://bdb.bertsozale.eus/web/bertso/view/1"}, "Kaixo") is True
    assert is_poetry_blocked({"url": "https://klasikoak.armiarma.eus/idazlanak/X.htm"}, "Kaixo") is True
    assert is_poetry_blocked({"meta": {"domain": "basquepoetry.eus"}}, "Kaixo") is True
    assert is_poetry_blocked({"url": "https://berria.eus/albistea/1"}, "[BERTSOA]\nHitzak") is True
    assert is_poetry_blocked({"url": "https://eu.wikipedia.org/wiki/Donostia"}, "Donostia Gipuzkoako hiriburua da.") is False


def test_build_latxa_streaming_dedup_resume_and_evalstrat(tmp_path):
    """End-to-end offline test: strict license filtering, zero dev->train leakage, resume, and evalstrat."""
    long_wiki_dev = (
        "Donostia Gipuzkoako hiriburua eta Euskal Herriko hiri nagusietako bat da. "
        "Kontxako badia, Urgull mendia eta Urumea ibaia bere ezaugarri ezagunenak dira. "
    ) * 10
    long_wiki_train = (
        "Bilbo Bizkaiko hiriburua da eta Nerbioi ibaiaren ertzean kokatuta dago. "
        "Guggenheim museoak nazioarteko proiekzio handia eman dio hiriari azken hamarkadetan. "
    ) * 10
    long_press_dev = (
        "Euskal kulturaren eta literaturaren inguruko jardunaldiak ospatuko dira datorren astean "
        "Iruñean eta Gasteizen, hainbat idazle eta ikertzaileren parte hartzearekin. "
    ) * 10
    long_press_train = (
        "Zientzia eta teknologia berrien garapenak bultzada handia jaso du aurten Euskal Herriko "
        "unibertsitate eta ikerketa zentro nagusietan, adimen artifizialaren arloan batez ere. "
    ) * 10
    long_parleus_dev = (
        "Legebiltzarreko saio honetan hizkuntza politikaren eta hezkuntza sistemaren erronka "
        "nagusiak aztertuko ditugu, herritar guztien eskubideak bermatzeko helburuarekin. "
    ) * 10

    shards_by_folder = {
        "wikipedia": ["wikipedia/train_00000.jsonl.gz", "wikipedia/valid_00000.jsonl.gz", "wikipedia/test_00000.jsonl.gz"],
        "zelaihandi": ["zelaihandi/train_00000.jsonl.gz", "zelaihandi/valid_00000.jsonl.gz"],
        "parleus": ["parleus/valid_00000.jsonl.gz"],
    }
    records_by_shard = {
        "wikipedia/valid_00000.jsonl.gz": [
            {"id": "w1", "url": "https://eu.wikipedia.org/wiki/Donostia", "text": long_wiki_dev,
             "meta": {"license": "cc-by-sa 3.0", "source": "wikipedia"}},
        ],
        "wikipedia/train_00000.jsonl.gz": [
            # Exact duplicate of dev doc -> MUST be dropped (0% dev->train leakage)
            {"id": "w1_dup", "url": "https://eu.wikipedia.org/wiki/Donostia_copy", "text": long_wiki_dev,
             "meta": {"license": "cc-by-sa 3.0"}},
            # Clean unique train doc -> accepted
            {"id": "w2", "url": "https://eu.wikipedia.org/wiki/Bilbo", "text": long_wiki_train,
             "meta": {"license": "cc-by-sa 3.0"}},
        ],
        "zelaihandi/valid_00000.jsonl.gz": [
            {"id": "z1", "url": "https://argia.eus/1", "text": long_press_dev,
             "meta": {"license": "cc-by-sa 4.0", "source": "argia"}},
        ],
        "zelaihandi/train_00000.jsonl.gz": [
            # NC-ND license -> MUST be rejected under open-commercial
            {"id": "z_ncnd", "url": "https://example.eus/nc", "text": long_press_train,
             "meta": {"license": "cc-by-nc-nd 3.0"}},
            # Poetry domain -> MUST be rejected
            {"id": "z_bdb", "url": "https://bdb.bertsozale.eus/web/bertso/view/123", "text": long_press_train,
             "meta": {"license": "cc-by-sa 4.0"}},
            # Clean open press doc -> accepted
            {"id": "z2", "url": "https://zientzia.eus/1", "text": long_press_train,
             "meta": {"license": "cc-by-sa 4.0", "source": "zientziaeus"}},
        ],
        "parleus/valid_00000.jsonl.gz": [
            # Public proceedings without meta.license -> accepted via default public-domain license
            {"id": "p1", "url": "https://legebiltzarra.eus/1", "text": long_parleus_dev, "meta": {}},
        ],
    }

    stats = build_latxa_corpus(
        out_dir=tmp_path,
        configs=("wikipedia", "zelaihandi", "parleus"),
        license_policy="open-commercial",
        min_words=10,
        shard_lister=lambda folder: shards_by_folder[folder],
        record_streamer=lambda shard: iter(records_by_shard[shard]),
    )

    assert stats["estratos"]["wiki"]["dev_docs"] == 1
    assert stats["estratos"]["wiki"]["train_docs"] == 1  # dev duplicate was dropped!
    assert stats["estratos"]["prensa"]["dev_docs"] == 1
    assert stats["estratos"]["prensa"]["train_docs"] == 1  # NC-ND & BDB rejected!
    assert stats["estratos"]["parlamento"]["dev_docs"] == 1
    assert stats["rejected"]["dup"] == 1
    assert stats["rejected"]["poetry_domain"] == 1
    assert stats["rejected"]["license:cc-by-nc-nd 3.0"] == 1
    assert abs(sum(stats["weights"].values()) - 1.0) < 1e-6

    # Verify binary files match manifest sizes exactly
    assert (tmp_path / "corpus_train.bin").stat().st_size == stats["train_bytes"]
    assert (tmp_path / "corpus_dev.bin").stat().st_size == stats["dev_bytes"]

    # Verify StratifiedDevEvaluator loads the generated dev split cleanly
    ev = StratifiedDevEvaluator(
        tmp_path / "corpus_dev.bin",
        tmp_path / "manifest_dev.jsonl",
        weights=stats["weights"],
        seq_len=64,
        windows_per_estratum=2,
    )
    assert set(ev.spans.keys()) == {"wiki", "prensa", "parlamento"}

    # Verify idempotent resume (re-running skips all shards without adding bytes)
    stats2 = build_latxa_corpus(
        out_dir=tmp_path,
        configs=("wikipedia", "zelaihandi", "parleus"),
        license_policy="open-commercial",
        min_words=10,
        shard_lister=lambda folder: shards_by_folder[folder],
        record_streamer=lambda shard: (_ for _ in ()).throw(AssertionError("should skip done shards")),
    )
    assert stats2["train_bytes"] == stats["train_bytes"]
    assert stats2["dev_bytes"] == stats["dev_bytes"]
