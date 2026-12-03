"""Phase 3 tests (bertsolaritza): meter, rhyme/potto, and BDB/Armiarma scrapers."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_bertsos_armiarma import parse_armiarma_html
from scripts.build_bertsos_bdb import classify_bdb_quality, parse_bdb_html
from scripts.pack_bertsos import pack_bertsos
from src.bertso_eval import (
    METER_PATTERNS,
    check_potto_and_poor_rhyme,
    count_syllables,
    evaluate_stanza,
    extract_rhyme_words,
    normalize_meter_name,
    score_bertso,
    split_stanzas,
)

# Synthetic fixture in the BDB page layout (Zortziko handia). The verse and all
# metadata were written for this test suite: no BDB transcription is reproduced.
_BDB_HTML = """
<html><body>
<h1>BDB Bertsolaritzaren datu-basea</h1>
<div class="panel-body"><dl class="dl-horizontal">
 <dt>Kategoria</dt><dd>Bat-batekoa</dd>
 <dt>Lana</dt><dd>Bakarka gaia-emanda</dd>
 <dt>Jarritako gaia</dt><dd>Aspaldiko lagunak plazan elkartu zarete.</dd>
</dl></div>
<div class="panel-body"><dl class="dl-horizontal">
 <dt>Doinua</dt><dd>Adibide doinua</dd>
 <dt>Neurria / Estrofaren izena</dt><dd>Zortziko handia (hg) / Lau puntuko handia (ip)</dd>
</dl></div>
<div id="transkripzioa">
 <h4>2000-01-01 Adibidea Txapelketa 11:30 [Bertsoa] / Jone  Adibide "Txoriñoa"</h4>
 <p>
  <span class="emaitza_sekzioa">Neurria:</span> Zortziko handia (hg) / Lau puntuko handia (ip)<br/>
  <span class="emaitza_sekzioa">Kokapena:</span> XDZ - Xenpelar Dokumentazio Zentroa
 </p>
 <hr/>
 Lagun zaharrak bildu dira gaur<br/>
 plazara bertso kantari,<br/>
 gazte denborak gogoan hartuz<br/>
 ibili ginen dantzari,<br/>
 urteak joan dira eta orain<br/>
 bakoitza bere gidari,<br/>
 baina plazak deitzen gaitu gaur<br/>
 elkarren lagun zaindari.<br/><br/>
 Ilunabarra heldu denean<br/>
 amaitu dugu kantua,<br/>
 bihar goizean lanera goaz<br/>
 bakoitzak bere kontua,<br/>
 baina gaur dena gogoan dugu<br/>
 anai artean tratua,<br/>
 laster elkartuko gara berriz<br/>
 gure bihotza batua!
</div>
</body></html>
"""

# Real Armiarma fixture (Xenpelar) with external navigation
_ARMIARMA_HTML = """
<html><body>
<table><tr><td>
  <table><tr>
    <td><a class="linkgorri1" href="X1.htm">aurrekoa</a></td>
    <td><a class="linkgorri1" href="X3.htm">hurrengoa</a></td>
  </tr></table>
  <table><tr><td>
    <p><font class="titulua" size="4"><b>OIARTZUNGO NESKATXEN BENTAJAK</b></font><br/>
    <p><font size="2">Iparragirren bozian ditut</font><br/>
    <p><font size="2">bertso berriak paratu,</font><br/>
    <p><font size="2">Gipuzkoako euskal erriya</font><br/>
    <p><font size="2">al banezake nonbratu;</font><br/>
    <p><font size="2"></font><br/>
    <p><font size="2">Konsejutxo bat lendabiziko</font><br/>
    <p><font size="2">ezkongai dauden danentzat:</font><br/>
    <p><font size="2">esposatzia tratu pisuba</font><br/>
    <p><font size="2">dala iruritutzen zat;</font><br/>
    <p><font size="2">1854</font><br/>
  </td></tr></table>
</td></tr></table>
</body></html>
"""


def test_count_syllables_zortziko_handia():
    """Syllable counting with diphthongs and synalepha on the synthetic fixture."""
    assert count_syllables("Lagun zaharrak bildu dira gaur") == 10
    assert count_syllables("plazara bertso kantari,") == 8
    assert count_syllables("elkarren lagun zaindari.") == 8
    assert count_syllables("anai artean tratua,") == 8  # diphthong ai: no synalepha after it


def test_rhyme_valida_potto_y_rima_pobre():
    """PTK/BDG and sibilant equivalences are valid; real potto and poor rhyme are caught."""
    # Clean -atu rhyme
    potto, poor = check_potto_and_poor_rhyme(["saiatu", "nekatu", "ukatu", "topatu"])
    assert potto is False and poor is False

    # Valid phonetic equivalence (t/d and s/z) is NOT a poor rhyme
    potto, poor = check_potto_and_poor_rhyme(["bota", "koda", "mota", "loda"])
    assert potto is False and poor is False
    potto, poor = check_potto_and_poor_rhyme(["gizon", "ison", "txison", "zison"])
    assert potto is False and poor is False

    # Real potto (repeated word)
    potto, _ = check_potto_and_poor_rhyme(["saiatu", "nekatu", "saiatu", "topatu"])
    assert potto is True

    # Broken rhyme / single final vowel only (no 2-vowel nucleus) -> poor rhyme
    potto, poor = check_potto_and_poor_rhyme(["mendi", "etxe", "bide", "harri"])
    assert potto is False and poor is True


def test_parse_bdb_html_extrae_versos_no_metadatos():
    """Regression: BDB extracts author, meter, and verses after <hr/>, never metadata."""
    rec = parse_bdb_html(_BDB_HTML, "https://bdb.bertsozale.eus/web/bertso/view/adibidea")
    assert rec is not None
    assert "Txoriñoa" in rec["egilea"]
    assert "Zortziko handia" in rec["neurria"]
    assert rec["gaia"] == "Aspaldiko lagunak plazan elkartu zarete."
    assert rec["doinua"] == "Adibide doinua"
    assert rec["lana"] == "Bakarka gaia-emanda"
    assert "Neurria:" not in rec["testua"]
    assert "Kokapena:" not in rec["testua"]
    stanzas = split_stanzas(rec["testua"])
    assert len(stanzas) == 2
    assert len(stanzas[0]) == 8 and len(stanzas[1]) == 8
    ev0 = evaluate_stanza(stanzas[0])
    assert ev0["rhyme_words"] == ["kantari", "dantzari", "gidari", "zaindari"]
    assert ev0["has_potto"] is False and ev0["has_poor_rhyme"] is False
    classify_bdb_quality(rec)
    assert rec["quality_tier"] == "2"


def test_parse_armiarma_html_sin_navegacion():
    """Regression: Armiarma extracts title and stanzas without 'aurrekoa'/'hurrengoa' or year."""
    rec = parse_armiarma_html(_ARMIARMA_HTML, "https://armiarma/X2.htm", "Xenpelar")
    assert rec is not None
    assert rec["izenburua"] == "OIARTZUNGO NESKATXEN BENTAJAK"
    assert "aurrekoa" not in rec["testua"].lower()
    assert "hurrengoa" not in rec["testua"].lower()
    assert "1854" not in rec["testua"]
    stanzas = split_stanzas(rec["testua"])
    assert len(stanzas) == 2
    assert score_bertso(rec) >= 0


def test_pack_bertsos_filtra_corruptos_y_duplicados(tmp_path):
    """pack_bertsos discards corrupted BDB metadata and duplicate ids."""
    raw = tmp_path / "raw.jsonl"
    good = parse_bdb_html(_BDB_HTML, "https://bdb/1")
    assert good is not None
    good["quality_tier"] = "2"
    corrupt = {
        "id": "https://bdb/bad",
        "egilea": "BDB Bertsolaritzaren datu",
        "testua": "Neurria:\nZortziko handia\nKokapena:\nXDZ - Xenpelar",
        "quality_tier": "2",
    }
    raw.write_text(
        "\n".join([json.dumps(good), json.dumps(good), json.dumps(corrupt)]) + "\n",
        encoding="utf-8",
    )
    out_bin = tmp_path / "out.bin"
    out_man = tmp_path / "out_man.jsonl"
    stats = pack_bertsos(str(raw), str(out_bin), str(out_man))
    assert stats["packed"] == 2  # 2 clean stanzas from the BDB poem
    assert stats["unique_docs"] == 1
    assert stats["skipped_corrupt"] == 1
    assert stats["skipped_dup"] == 1
    content = out_bin.read_bytes().decode("utf-8")
    assert "[NEURRIA: Zortziko handia" in content
    assert "[LERROAK: 8]" in content
    assert "[OINAK: kantari, dantzari, gidari, zaindari]" in content
    assert "[BERTSOA]\nLagun zaharrak" in content


_ZH = [  # canonical zortziko handia (10/8 x4)
    "Lagun zaharrak bildu dira gaur",
    "plazara bertso kantari,",
    "gazte denborak gogoan hartuz",
    "ibili ginen dantzari,",
    "urteak joan dira eta orain",
    "bakoitza bere gidari,",
    "baina plazak deitzen gaitu gaur",
    "elkarren lagun zaindari.",
]
_ZH_NEURRIA = "Zortziko handia (hg) / Lau puntuko handia (ip)"


def _pack_one(tmp_path, testua: str, neurria: str = _ZH_NEURRIA):
    raw = tmp_path / "raw.jsonl"
    raw.write_text(json.dumps({
        "id": "https://bdb/t1", "egilea": "X", "neurria": neurria,
        "testua": testua, "quality_tier": "2"}) + "\n", encoding="utf-8")
    out_bin, out_man = tmp_path / "o.bin", tmp_path / "m.jsonl"
    stats = pack_bertsos(str(raw), str(out_bin), str(out_man))
    recs = [json.loads(ln) for ln in out_man.read_text(encoding="utf-8").splitlines()]
    return stats, recs, out_bin.read_bytes()


def test_normalize_meter_name_no_confunde_hamalauko_con_lauko():
    """"hamaLAUKO handia" contains "lauko handi": the kopla rule must be whole-word."""
    assert normalize_meter_name("Hamalauko handia (hg) / Zazpi punctuko handia (ip)") == "hamalauko_handia"
    assert normalize_meter_name("Hamalauko txikia (hg) / Zazpi punctuko txikia (ip)") == "hamalauko_txikia"
    assert normalize_meter_name("Lauko handia (hg) / Bi punctuko handia (ip)") == "kopla_handia"
    assert normalize_meter_name("Kopla txikia") == "kopla_txikia"


def test_pack_fusiona_fragmentos_cortos_a_traves_de_txanda(tmp_path):
    """A bertso split 6+2 by a mid-verse [TXANDA] speaker marker is reassembled as one 8-line unit."""
    testua = ("[TXANDA: A. Egaña]\n" + "\n".join(_ZH[:6])
              + "\n\n[TXANDA: I. Zelaia]\n" + "\n".join(_ZH[6:]))
    stats, recs, content = _pack_one(tmp_path, testua)
    assert stats["packed"] == 1 and stats["merged_units"] == 1
    assert recs[0]["meter_key"] == "zortziko_handia" and recs[0]["num_lines"] == 8
    assert recs[0]["txanda"] == "A. Egaña"
    assert content.decode("utf-8").count("\n") >= 8
    assert "[LERROAK: 8]" in content.decode("utf-8")


def test_pack_recupera_verso_en_falso_txanda(tmp_path):
    """A single-word 5+-syllable Basque verse line mis-tagged as [TXANDA: ...] is restored, not dropped."""
    zt_head = [
        "Goizeko eguzkiak",
        "argitzen du mendi,",
        "haize leunak dakar",
        "usain goxo beti,",
        "bide zahar honetan",
        "nabil ni kantari,",
    ]
    testua = ("[TXANDA: A. Egaña]\n" + "\n".join(zt_head)
              + "\n\n[TXANDA: Txapelketetarako]\nprest nago gaur berri.")
    stats, recs, content = _pack_one(
        tmp_path, testua, neurria="Zortziko txikia (hg) / Lau puntuko txikia (ip)")
    decoded = content.decode("utf-8")
    assert stats["packed"] == 1 and stats["merged_units"] == 1
    assert recs[0]["meter_key"] == "zortziko_txikia" and recs[0]["num_lines"] == 8
    assert recs[0]["txanda"] == "A. Egaña"
    assert "Txapelketetarako\nprest nago gaur berri." in decoded

    # Scraper regression: parse_bdb_html must not tag a 7-syllable single-word verse as [TXANDA:]
    html = """
    <html><body><div id="transkripzioa">
     <h4>2020-01-01 [Bertsoa] / A. Egaña, I. Zelaia</h4>
     <p><span class="emaitza_sekzioa">Neurria:</span> Zortziko txikia<br/></p>
     <hr/>
     A. Egaña<br/>
     Goizeko eguzkiak<br/>argitzen du mendi,<br/>haize leunak dakar<br/>
     usain goxo beti,<br/>bide zahar honetan<br/>nabil ni kantari,<br/>
     Txapelketetarako<br/>prest nago gaur berri.
    </div></body></html>
    """
    rec = parse_bdb_html(html, "https://bdb/synthetic_txanda")
    assert rec is not None
    assert "[TXANDA: Txapelketetarako]" not in rec["testua"]
    assert "Txapelketetarako\nprest nago gaur berri." in rec["testua"]


def test_pack_elimina_nota_parentetica(tmp_path):
    """A parenthetical stage note inside an otherwise perfect stanza is dropped (9 -> 8 lines)."""
    testua = "\n".join(_ZH[:4] + ["(Adibide bati buruz)"] + _ZH[4:])
    stats, recs, content = _pack_one(tmp_path, testua)
    assert stats["packed"] == 1
    assert recs[0]["meter_key"] == "zortziko_handia" and recs[0]["num_lines"] == 8
    assert "Adibide bati" not in content.decode("utf-8")
    assert "[LERROAK: 8]" in content.decode("utf-8")


def test_pack_repara_n_mas_uno_sin_nota(tmp_path):
    """A 9-line unit is repaired by dropping the single line whose removal makes
    ``infer_meter`` agree with the source label (and counted in ``dropped_lines``)."""
    # Insert a 2-syllable interjection that fits neither the 10 nor the 8 slot:
    # removing it is the only single-line deletion yielding a valid 10/8 stanza.
    stray = "Agur!"
    testua = "\n".join(_ZH[:3] + [stray] + _ZH[3:])
    stats, recs, content = _pack_one(tmp_path, testua)
    assert stats["dropped_lines"] == 1 and stats["packed"] == 1
    assert recs[0]["meter_key"] == "zortziko_handia" and recs[0]["num_lines"] == 8
    assert "Agur!" not in content.decode("utf-8")


def test_pack_nunca_emite_neurria_inconsistente_con_lerroak(tmp_path):
    """A 6-line fragment labeled zortziko_handia becomes ``unknown`` instead of
    a header claiming a meter whose length contradicts ``[LERROAK]``."""
    stats, recs, content = _pack_one(tmp_path, "\n".join(_ZH[:6]))
    assert recs[0]["meter_key"] == "unknown" and recs[0]["num_lines"] == 6
    assert "[NEURRIA:" not in content.decode("utf-8")
    assert "[LERROAK: 6]" in content.decode("utf-8")
    # Invariant: every known-meter unit has exactly len(pattern) lines.
    for r in recs:
        if r["meter_key"] in METER_PATTERNS:
            assert r["num_lines"] == len(METER_PATTERNS[r["meter_key"]])


def test_bdb_anota_turnos_ofizioka():
    """In multi-bertsolari sessions (ofizioka), detects and tags [TXANDA: X]."""
    html = """
    <html><body><div id="transkripzioa">
     <h4>2000-01-01 [Bertsoa] / Ane Adibide, Jon Probatzaile</h4>
     <p><span class="emaitza_sekzioa">Neurria:</span> Zortziko handia<br/></p>
     <hr/>
     Probatzaile<br/>
     Lagun zaharrak bildu dira gaur<br/>
     plazara bertso kantari,<br/>
     gazte denborak gogoan hartuz<br/>
     ibili ginen dantzari,<br/>
     Txoriñoa<br/>
     urteak joan dira eta orain<br/>
     bakoitza bere gidari,<br/>
     baina plazak deitzen gaitu gaur<br/>
     elkarren lagun zaindari.
    </div></body></html>
    """
    rec = parse_bdb_html(html, "https://bdb/ofizio")
    assert rec is not None
    assert "[TXANDA: Probatzaile]" in rec["testua"]
    assert "[TXANDA: Txoriñoa]" in rec["testua"]


def test_reward_y_decodificacion_guiada_o1():
    """compute_bertso_reward rewards clean meter/rhyme and generate_guided_bertso runs in O(1)."""
    import torch
    from src.bertso_decode import (
        build_bertso_prompt,
        compute_bertso_reward,
        generate_guided_bertso,
    )
    from src.model import ModelConfig, build_model

    good_stanza = "\n".join([
        "Lagun zaharrak bildu dira gaur",
        "plazara bertso kantari,",
        "gazte denborak gogoan hartuz",
        "ibili ginen dantzari,",
        "urteak joan dira eta orain",
        "bakoitza bere gidari,",
        "baina plazak deitzen gaitu gaur",
        "elkarren lagun zaindari.",
    ])
    bad_stanza = "\n".join(["a", "saiatu", "b", "saiatu", "c", "saiatu", "d", "saiatu"])
    r_good = compute_bertso_reward(good_stanza, meter="zortziko_handia")
    r_bad = compute_bertso_reward(bad_stanza, meter="zortziko_handia")
    assert r_good["reward"] > 5.0 and r_bad["reward"] < 0.0
    assert r_good["has_potto"] is False and r_bad["has_potto"] is True
    assert r_good["exact_syllables"] >= 7
    assert r_good["is_valid_bertso"] is True and r_bad["is_valid_bertso"] is False

    torch.manual_seed(0)
    m = build_model(ModelConfig(hidden_dim=32, num_layers=1, num_heads=4,
                                ffn_dim=64, retention_mode="gated")).float()
    # Prompt without [BERTSOA] exercises Stage A Chain-of-Rhyme [OINAK] planning + Stage B early abandon
    prompt = build_bertso_prompt(meter="kopla_handia", gaia="Negua")
    assert "[BERTSOA]" not in prompt
    res = generate_guided_bertso(m, prompt, meter="kopla_handia",
                                 num_candidates=2, max_line_bytes=20, seed=0)
    assert len(res["lines"]) == 4
    assert isinstance(res["reward"], float)


def test_calibrated_verifier_optional_synalepha_pairs_and_prose_negative_control():
    """Calibrated verifier accepts optional synalepha + paired/Xenpelar rhymes and rejects Basque prose."""
    from src.bertso_decode import compute_bertso_reward
    from src.bertso_eval import (
        check_rhyme_quality,
        infer_meter,
        syllable_distance,
        syllable_range,
    )

    # Optional synalepha: sung line matches 10 syllables
    lo, hi = syllable_range("milagro aundiz ikusiko da")
    assert lo <= 10 <= hi and syllable_distance("milagro aundiz ikusiko da", 10) == 0

    # Classic Xenpelar syllable rhyme (-Sa) is valid; rich (-atu) is both valid and rich
    q_xen = check_rhyme_quality(["pasa", "gauza", "ametsa", "baneza"])
    assert q_xen["valid_rhyme"] is True and q_xen["has_potto"] is False
    q_rich = check_rhyme_quality(["saiatu", "nekatu", "ukatu", "topatu"])
    assert q_rich["valid_rhyme"] is True and q_rich["rich_rhyme"] is True
    # Paired rhyme (2-4 / 6-8) is valid, not flagged poor
    q_pair = check_rhyme_quality(["saiatu", "nekatu", "ustia", "guztia"])
    assert q_pair["valid_rhyme"] is True

    # Meter inference distinguishes zortziko_handia vs kopla_txikia vs prose
    zh = [
        "Lagun zaharrak bildu dira gaur", "plazara bertso kantari,",
        "gazte denborak gogoan hartuz", "ibili ginen dantzari,",
        "urteak joan dira eta orain", "bakoitza bere gidari,",
        "baina plazak deitzen gaitu gaur", "elkarren lagun zaindari.",
    ]
    assert infer_meter(zh) == "zortziko_handia"
    prose_8 = [
        "Donostiako Udalak eta Ekonomia Sustapeneko sailburuak",
        "orain arte egindako ekarpena aurkeztu dute gaur goizean.",
        "Horretarako herritarrek proposatutako neurriak aztertuko",
        "dira datorren astean egingo den osoko bilkuran.",
        "Bestalde, garraio publikoaren erabilera sustatzeko kanpaina",
        "berri bat jarriko da martxan auzo guztietan zehar.",
        "Udal gobernuak adierazi du aurrekontua handituko dela",
        "datozen urteetan proiektu estrategiko hauek gauzatzeko.",
    ]
    assert infer_meter(prose_8) is None
    assert compute_bertso_reward("\n".join(prose_8), meter="zortziko_handia")["is_valid_bertso"] is False


def test_empty_lines_do_not_shift_rhyme_parity():
    """Regression: empty lines must stay at their line indices so odd/even rhyme parity is preserved."""
    from src.bertso_decode import compute_bertso_reward
    # Line 2 is empty; line 3 (odd!) ends in 'saiatu' and MUST NOT be extracted as an even rhyme word
    text = "Lehenengo lerro luzea\n\nHirugarren lerroa saiatu\nLaugarren lerroa nekatu\n"
    res = compute_bertso_reward(text, meter="kopla_handia")
    assert res["eval"]["rhyme_words"] == ["nekatu"]
    assert res["is_valid_bertso"] is False


def test_hamabiko_meters_normalize_and_infer():
    """Parametric meters (hamabikoa, hamalauko berdina, etc.) normalize and infer cleanly."""
    from src.bertso_eval import METER_PATTERNS, infer_meter, normalize_meter_name

    assert normalize_meter_name("Hamabiko handia (hg) / Sei puntuko handia (ip)") == "hamabiko_handia"
    assert normalize_meter_name("Sei puntuko txikia (ip)") == "hamabiko_txikia"
    assert normalize_meter_name("Lauko handia (hg) / Bi puntuko handia (ip)") == "kopla_handia"
    assert normalize_meter_name("Lauko txikia (hg) / Bi puntuko txikia (ip)") == "kopla_txikia"
    assert normalize_meter_name(
        "Hamalauko berdina, 7 puntuz eta 8 silabaz (hg) / Zazpi puntuko berdina 16 silabaz (ip)"
    ) == "hamalauko_berdina"
    # Non-8-syllable berdina variants must NOT map to 8-syllable zortziko_berdina
    assert normalize_meter_name("Zortziko berdina, 4 puntuz eta 7 silabaz (hg)") is None
    assert normalize_meter_name("Zortziko berdina (hg)") is None
    assert len(METER_PATTERNS["hamabiko_handia"]) == 12
    assert len(METER_PATTERNS["hamabiko_txikia"]) == 12
    assert METER_PATTERNS["hamalauko_berdina"] == [8] * 14

    stanza_12 = [
        "Lagun zaharrak bildu dira gaur", "plazara bertso kantari,",
        "gazte denborak gogoan hartuz", "ibili ginen dantzari,",
        "urteak joan dira eta orain", "bakoitza bere gidari,",
        "baina plazak deitzen gaitu gaur", "elkarren lagun zaindari,",
        "bihar goizean lanera goaz", "bakoitzak bere kontua,",
        "baina gaur dena gogoan dugu", "gure bihotza batua.",
    ]
    assert infer_meter(stanza_12) == "hamabiko_handia"


def test_bdb_speaker_prefixes_colon_initials_and_bis():
    """Regression: BDB speaker labels ('I. Zelaia:', 'A. Arzallus', 'Egaña: ...') and (bis) are normalized."""
    html = """
    <html><body><div id="transkripzioa">
     <h4>2005-12-18 [Bertsoa] / Amets Arzallus, Andoni Egaña</h4>
     <p><span class="emaitza_sekzioa">Neurria:</span> Zortziko handia<br/></p>
     <hr/>
     A. Arzallus<br/><br/>
     Lagun zaharrak bildu dira gaur<br/>
     plazara bertso kantari (bis)<br/>
     gazte denborak gogoan hartuz<br/>
     ibili ginen dantzari,<br/>
     urteak joan dira eta orain<br/>
     bakoitza bere gidari,<br/>
     baina plazak deitzen gaitu gaur<br/>
     elkarren lagun zaindari.<br/><br/>
     Egaña: Lagun zaharrak bildu dira gaur<br/>
     plazara bertso kantari,<br/>
     gazte denborak gogoan hartuz<br/>
     ibili ginen dantzari,<br/>
     urteak joan dira eta orain<br/>
     bakoitza bere gidari,<br/>
     baina plazak deitzen gaitu gaur<br/>
     elkarren lagun zaindari.<br/><br/>
     I. Zelaia:<br/>
     Lagun zaharrak bildu dira gaur<br/>
     plazara bertso kantari,<br/>
     gazte denborak gogoan hartuz<br/>
     ibili ginen dantzari,<br/>
     urteak joan dira eta orain<br/>
     bakoitza bere gidari,<br/>
     baina plazak deitzen gaitu gaur<br/>
     elkarren lagun zaindari.
    </div></body></html>
    """
    rec = parse_bdb_html(html, "https://bdb/speakers")
    assert rec is not None
    assert "(bis)" not in rec["testua"]
    stanzas = split_stanzas(rec["testua"])
    assert len(stanzas) == 3
    assert stanzas[0][0] == "[TXANDA: A. Arzallus]" and len(stanzas[0]) == 9
    assert stanzas[1][0] == "[TXANDA: Egaña]" and len(stanzas[1]) == 9
    assert stanzas[2][0] == "[TXANDA: I. Zelaia]" and len(stanzas[2]) == 9
    # Verse line 2 ends with 'kantari', not '(bis)'
    assert stanzas[0][2] == "plazara bertso kantari"


def test_lerroak_header_and_diversity_metrics():
    """build_bertso_prompt emits [LERROAK: N] and diversity detects mode collapse."""
    from src.bertso_decode import build_bertso_prompt
    from src.bertso_eval import aggregate_bertso_results, compute_diversity_metrics

    p_zh = build_bertso_prompt(meter="zortziko_handia", gaia="Negua")
    assert "[LERROAK: 8]" in p_zh
    p_ht = build_bertso_prompt(meter="hamarreko_txikia", gaia="Negua")
    assert "[LERROAK: 10]" in p_ht
    p_custom = build_bertso_prompt(meter="zortziko_handia", num_lines=12)
    assert "[LERROAK: 12]" in p_custom

    diverse = compute_diversity_metrics(
        ["mendi altuan elurra dago gaur", "itsaso zabal urdinean ontzi bat"],
        [["gaur", "haur"], ["bat", "zat"]],
    )
    collapsed = compute_diversity_metrics(
        ["mendi altuan elurra dago gaur", "mendi altuan elurra dago gaur"],
        [["gaur", "gaur"], ["gaur", "gaur"]],
    )
    assert diverse["distinct_2"] > collapsed["distinct_2"]
    assert diverse["unique_rhyme_ratio"] == 1.0
    assert collapsed["unique_rhyme_ratio"] == 0.25
    assert collapsed["mean_pairwise_jaccard"] == 1.0
    assert diverse["mean_pairwise_jaccard"] == 0.0

    agg = aggregate_bertso_results([
        {"meter": "zortziko_handia", "text": "a b c d", "reward": 8.0,
         "exact_syllables": 8, "total_lines": 8, "is_valid_bertso": True,
         "valid_rhyme": True, "rich_rhyme": True, "has_potto": False,
         "rhyme_words": ["saiatu", "nekatu"], "elapsed_s": 0.5, "state_clones": 32},
        {"meter": "zortziko_txikia", "text": "e f g h", "reward": 2.0,
         "exact_syllables": 4, "total_lines": 8, "is_valid_bertso": False,
         "valid_rhyme": False, "rich_rhyme": False, "has_potto": True,
         "rhyme_words": ["saiatu", "saiatu"], "elapsed_s": 0.3, "state_clones": 16},
    ])
    assert agg["valid_bertso_rate"] == 0.5
    assert agg["line_syllable_acc"] == 0.75
    assert agg["potto_rate"] == 0.5
    assert agg["mean_state_clones"] == 24.0
    assert set(agg["per_meter"]) == {"zortziko_handia", "zortziko_txikia"}


def test_eval_bertso_suite_three_modes_offline():
    """eval_bertso_suite runs pure, oinak, and hybrid modes on a tiny model."""
    import torch
    from scripts.eval_bertso_suite import (
        build_dev_prompt_benchmark,
        evaluate_retnet_mode,
    )
    from src.model import ModelConfig, build_model

    prompts = build_dev_prompt_benchmark(
        bertsos_bin="nonexistent.bin",
        bertsos_manifest="nonexistent.jsonl",
        meters=("kopla_handia", "kopla_txikia"),
        per_meter=1,
        seed=0,
    )
    assert len(prompts) == 2
    assert prompts[0]["num_lines"] == 4

    torch.manual_seed(0)
    model = build_model(ModelConfig(
        hidden_dim=32, num_layers=1, num_heads=4, ffn_dim=64,
        retention_mode="delta",
    )).float()
    for mode in ("pure", "oinak", "hybrid"):
        res = evaluate_retnet_mode(
            model, prompts, mode=mode, candidates=2, max_new_bytes=40, seed=0)
        s = res["summary"]
        assert s["mode"] == mode
        assert s["n"] == 2
        assert "diversity" in s and "distinct_2" in s["diversity"]
        if mode == "hybrid":
            assert s["mean_state_clones"] == 8.0  # 4 lines * 2 candidates
        else:
            assert s["mean_state_clones"] == 0.0


def test_eval_hf_bpb_and_bertso_offline(tmp_path):
    """eval_hf_bpb computes exact UTF-8 BPB (including sliding window) and scores bertsos offline."""
    import math
    import torch
    import torch.nn as nn
    from scripts.eval_hf_bpb import (
        _clean_hf_stanza,
        _trim_utf8_window,
        evaluate_causal_lm_bertsos,
        evaluate_causal_lm_bpb,
    )

    # UTF-8 edge trimming (leading continuation byte + truncated 2-byte char at end)
    raw_eu = "Euskara da gure etxea eta ñ".encode("utf-8")
    trimmed = _trim_utf8_window(b"\x80" + raw_eu[:-1])
    assert trimmed == "Euskara da gure etxea eta "

    cleaned = _clean_hf_stanza("```\n1. Lehen lerroa\n2. Bigarren lerroa\n3. Hiru\n4. Lau\n```", 4)
    assert cleaned.splitlines() == ["Lehen lerroa", "Bigarren lerroa", "Hiru", "Lau"]

    # Dummy byte-level tokenizer + uniform-logits CausalLM -> exact BPB must equal 8.0 bits/byte!
    class _DummyByteTok:
        eos_token_id = 0
        pad_token_id = 0

        def __call__(self, text, add_special_tokens=False, return_tensors="pt"):
            ids = list(text.encode("utf-8"))
            t = torch.tensor([ids], dtype=torch.long)
            return {"input_ids": t, "attention_mask": torch.ones_like(t)}

        def decode(self, ids, skip_special_tokens=False):
            return bytes(int(i) % 256 for i in ids).decode("utf-8", errors="ignore")

    class _DummyUniformLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = nn.Parameter(torch.zeros(1))

        def forward(self, input_ids):
            B, L = input_ids.shape
            logits = torch.zeros(B, L, 256, device=input_ids.device)

            class _Out:
                pass
            o = _Out()
            o.logits = logits
            return o

        def generate(self, input_ids, **kwargs):
            stanza = (
                "Lagun zaharrak bildu dira gaur\n"
                "plazara bertso kantari,\n"
                "gazte denborak gogoan hartuz\n"
                "ibili ginen dantzari.\n"
            ).encode("utf-8")
            tail = torch.tensor([list(stanza)], dtype=torch.long, device=input_ids.device)
            return torch.cat([input_ids, tail], dim=1)

    dev_bin = tmp_path / "dev.bin"
    dev_man = tmp_path / "dev_man.jsonl"
    payload = ("Euskara eta bertsolaritza bizi-bizi daude gaur egun. " * 20).encode("utf-8")
    dev_bin.write_bytes(payload)
    dev_man.write_text(
        json.dumps({"offset": 0, "bytes": len(payload), "estrato": "wiki"}) + "\n",
        encoding="utf-8",
    )

    lm = _DummyUniformLM()
    tok = _DummyByteTok()
    # max_ctx=32 forces multiple overlapping sliding windows over byte_window=128
    bpb_res = evaluate_causal_lm_bpb(
        lm, tok, dev_bin, dev_man, weights={"wiki": 1.0},
        byte_window=128, windows_per_estratum=2, max_ctx=32)
    assert math.isclose(bpb_res["bpb_agregado"], 8.0, abs_tol=1e-4)
    assert "contamination_note" in bpb_res

    b_res = evaluate_causal_lm_bertsos(
        lm, tok,
        prompts=[{"prompt_id": 0, "meter": "kopla_handia", "num_lines": 4, "gaia": "Erlea"}],
        few_shot=True, max_new_tokens=120, temperature=0.0,
    )
    assert b_res["summary"]["valid_bertso_rate"] == 1.0
    assert b_res["summary"]["mode"] == "hf_few_shot"


def test_batched_candidate_lines_state_sync_on_force_newline_and_abandon():
    """Batched _sample_candidate_lines keeps recurrent state synced with buf on force_newline, abandon, and greedy K."""
    import torch
    from src.bertso_decode import _feed_bytes, _sample_candidate_lines, generate_guided_bertso
    from src.model import ModelConfig, build_model

    torch.manual_seed(0)
    m = build_model(ModelConfig(
        hidden_dim=32, num_layers=1, num_heads=4, ffn_dim=64,
        max_seq_len=128, retention_mode="gated",
    )).float().eval()
    dev = torch.device("cpu")
    states = m.init_recurrent_states(1, dev)
    logits, states, cur_pos = _feed_bytes(m, b"[BERTSOA]\n", states, 0, dev)

    # 1. force_newline at byte budget: state and logits must match exact _feed_bytes(buf)
    cands = _sample_candidate_lines(
        m, states, logits, cur_pos, k=3, target_syl=10, is_rhyme=False,
        used_rhyme_words=[], target_syl_tail=None, max_line_bytes=4,
        temperature=0.0, top_p=0.9, newline_boost=0.0, seed=7, line_idx=0, device=dev)
    for c in cands:
        assert c["buf"][-1] == 10
        ref_logits, ref_states, ref_pos = _feed_bytes(
            m, bytes(c["buf"]), [s.clone() for s in states], cur_pos, dev)
        assert c["pos"] == ref_pos
        assert (c["states"][0] - ref_states[0]).abs().max().item() < 1e-5
        assert (c["logits"] - ref_logits).abs().max().item() < 1e-5

    # 2. Greedy K=1 == K=4 line by line
    prompt = "[NEURRIA: Kopla handia]\n[LERROAK: 4]\n[BERTSOA]\n"
    r1 = generate_guided_bertso(m, prompt, meter="kopla_handia", num_candidates=1,
                                max_line_bytes=12, temperature=0.0, seed=0)
    r4 = generate_guided_bertso(m, prompt, meter="kopla_handia", num_candidates=4,
                                max_line_bytes=12, temperature=0.0, seed=0)
    assert r1["lines"] == r4["lines"]


def test_strict_valid_bertso_and_all_rhyme_metric():
    """Strict validity requires 100% matching rhyme lines and 100% exact syllables."""
    from src.bertso_decode import compute_bertso_reward

    # 3 of 4 rhyme lines match (-ra) and 1 does not (-rik) -> valid (relaxed), NOT strict
    partial_rhyme = "\n".join([
        "Lagun zaharrak bildu dira gaur", "plazara goaz lanera,",
        "gazte denborak gogoan hartuz", "horrenbeste arrazoirik,",
        "urteak joan dira eta orain", "orain beterik bezela,",
        "baina plazak deitzen gaitu gaur", "etorri gure herrira.",
    ])
    r_part = compute_bertso_reward(partial_rhyme, meter="zortziko_handia")
    assert r_part["valid_rhyme"] is True
    assert r_part["all_rhyme"] is False
    assert r_part["is_valid_bertso"] is True
    assert r_part["is_strict_valid_bertso"] is False

    # _ZH has 7/8 exact syllables (line 7 is 9 syl) -> valid (relaxed), NOT strict
    r_zh = compute_bertso_reward("\n".join(_ZH), meter="zortziko_handia")
    assert r_zh["all_rhyme"] is True
    assert r_zh["is_valid_bertso"] is True
    assert r_zh["is_strict_valid_bertso"] is False

    # All 4 rhyme lines match (-ari) and all 8 lines exact -> both valid and strict valid
    strict_zh = list(_ZH)
    strict_zh[6] = "baina plazak deitzen gaitu berriz"  # 10 syllables exact
    r_full = compute_bertso_reward("\n".join(strict_zh), meter="zortziko_handia")
    assert r_full["exact_syllables"] == 8
    assert r_full["all_rhyme"] is True
    assert r_full["is_valid_bertso"] is True
    assert r_full["is_strict_valid_bertso"] is True


def test_sft_oinak_dropout_and_rft_strict_valid_filter():
    """SFT oinak_dropout strips [OINAK:] cleanly and RFT rejects invalid high-reward rollouts."""
    import random
    from scripts.finetune_bertsos import _rft_accepts, _strip_oinak_line, make_sft_batch

    unit = (
        b"[KALITATEA: 2]\n[NEURRIA: Kopla handia]\n[LERROAK: 4]\n"
        b"[OINAK: saiatu, nekatu]\n[BERTSOA]\nlerro bat\nlerro bi\n"
    )
    stripped = _strip_oinak_line(unit)
    assert b"[OINAK:" not in stripped
    assert b"[LERROAK: 4]\n[BERTSOA]\n" in stripped

    x, y = make_sft_batch([unit], [0], seq_len=128, mask_header=True,
                          oinak_dropout=1.0, rng=random.Random(0))
    # First unmasked target must be the 'l' of "lerro bat" right after "[BERTSOA]\n"
    unmasked = [int(v) for v in y[0].tolist() if v != -100]
    assert bytes(unmasked).startswith(b"lerro bat")

    # High-reward unrhymed bertso (reward=9.5, is_valid_bertso=False) MUST be rejected by default
    unrhymed = {"is_valid_bertso": False, "reward": 9.5}
    valid = {"is_valid_bertso": True, "reward": 9.5}
    assert _rft_accepts(unrhymed, min_reward=6.0) is False
    assert _rft_accepts(valid, min_reward=6.0) is True
    assert _rft_accepts(unrhymed, min_reward=6.0, allow_invalid=True) is True


def test_rhyme_lexicon_trie_exact_syllables_synalepha_and_zero_potto(tmp_path):
    """RhymeLexicon builds exact-syllable potto-free byte tries (incl. synalepha and UTF-8) and excludes dev split."""
    import zlib
    from src.bertso_decode import (
        RhymeLexicon,
        _dominant_rhyme_tails,
        _prefix_allows_synalepha,
        _word_starts_vowel_h,
    )
    from src.bertso_eval import syllable_distance, syllable_range, syllable_rhyme_tail

    # 1. Exact O(1) synalepha arithmetic matches full syllable_range(prefix + ' ' + word)
    prefixes = [
        "hor egiten naiz",       # ends in consonant
        "etxe handia eta",       # ends in single vowel (synalepha allowed)
        "nik nahi dut beti",     # ends in single vowel
        "gure zelai",            # ends in strict diphthong 'ai' (no synalepha)
        "horrela da,",           # ends in punctuation (no synalepha)
    ]
    words = ["saiatu", "ukatu", "hondatu", "aldatu", "azaña", "etxera", "aurrera", "harri"]
    for pref in prefixes:
        p_lo, p_hi = syllable_range(pref)
        allow_syn = _prefix_allows_synalepha(pref)
        for w in words:
            w_lo, w_hi = syllable_range(w)
            syn = 1 if (allow_syn and _word_starts_vowel_h(w)) else 0
            assert (max(1, p_lo + w_lo - syn), p_hi + w_hi) == syllable_range(f"{pref} {w}")

    # 2. Trie contains ONLY exact-syllable, non-excluded words with matching tail (incl. UTF-8 'ñ')
    lex = RhymeLexicon.from_words(["saiatu", "nekatu", "ukatu", "topatu", "hondatu", "azaña", "etxera"])
    trie = lex.build_trie(
        "hor egiten naiz", target_syl=8, syl_tail="tu",
        excluded={"saiatu"}, max_words=50,
    )
    assert trie is not None

    def _collect(node, acc=b""):
        res = []
        if node.is_end:
            res.append(acc.decode("utf-8"))
        for b, ch in node.children.items():
            res.extend(_collect(ch, acc + bytes([b])))
        return res

    found = set(_collect(trie))
    assert "saiatu" not in found       # excluded (zero potto)
    assert "etxera" not in found       # wrong tail
    assert {"nekatu", "ukatu", "topatu", "hondatu"}.issubset(found)
    for w in found:
        assert syllable_rhyme_tail(w) == "tu"
        assert syllable_distance(f"hor egiten naiz {w}", 8) == 0

    # 3. Dominant tail picks mode over an inconsistent [OINAK] plan
    dom_syl, dom_rich = _dominant_rhyme_tails(["malko", "saiatu", "nekatu", "ukatu"])
    assert dom_syl == "tu" and dom_rich == "atu"

    # 4. train_only=True excludes dev split records (crc32(id) % 10 == 0)
    dev_id = next(f"doc-{i}" for i in range(100) if zlib.crc32(f"doc-{i}".encode()) % 10 == 0)
    trn_id = next(f"doc-{i}" for i in range(100) if zlib.crc32(f"doc-{i}".encode()) % 10 != 0)
    man = tmp_path / "man.jsonl"
    man.write_text("\n".join([
        json.dumps({"id": dev_id, "oinak": ["devonlykopa", "devonlykopa"]}),
        json.dumps({"id": trn_id, "oinak": ["trainword", "trainword"]}),
    ]) + "\n", encoding="utf-8")
    lex_tr = RhymeLexicon.from_manifest(man, min_freq=1, train_only=True)
    assert len(lex_tr) == 1
    assert lex_tr.count_tail(syllable_rhyme_tail("trainword")) == 1
    assert lex_tr.count_tail(syllable_rhyme_tail("devonlykopa")) == 0


def test_guided_decoding_with_rhyme_lexicon_keeps_state_synced():
    """generate_guided_bertso with RhymeLexicon runs cleanly offline and keeps state/buf synced."""
    import torch
    from src.bertso_decode import (
        RhymeLexicon,
        _feed_bytes,
        _sample_candidate_lines,
        build_bertso_prompt,
        generate_guided_bertso,
    )
    from src.model import ModelConfig, build_model

    torch.manual_seed(0)
    m = build_model(ModelConfig(
        hidden_dim=32, num_layers=1, num_heads=4, ffn_dim=64,
        max_seq_len=256, retention_mode="gated",
    )).float().eval()
    dev = torch.device("cpu")
    lex = RhymeLexicon.from_words(["saiatu", "nekatu", "ukatu", "topatu", "bukatu", "geratu"])

    # Verify trie-constrained candidate state matches exact _feed_bytes(buf)
    states = m.init_recurrent_states(1, dev)
    logits, states, cur_pos = _feed_bytes(m, b"[BERTSOA]\nhor egiten naiz ", states, 0, dev)
    # Trigger immediately by starting with a space at syllable 5 (rem=3)
    cands = _sample_candidate_lines(
        m, states, logits, cur_pos, k=4, target_syl=8, is_rhyme=True,
        used_rhyme_words=["saiatu"], target_syl_tail="tu", max_line_bytes=16,
        temperature=0.8, top_p=0.9, newline_boost=2.0, seed=3, line_idx=1,
        device=dev, target_rich_tail="atu", rhyme_lexicon=lex,
    )
    for c in cands:
        assert c["buf"][-1] == 10
        ref_logits, ref_states, ref_pos = _feed_bytes(
            m, bytes(c["buf"]), [s.clone() for s in states], cur_pos, dev)
        assert c["pos"] == ref_pos
        assert (c["states"][0] - ref_states[0]).abs().max().item() < 1e-5
        assert (c["logits"] - ref_logits).abs().max().item() < 1e-5

    # Full guided generation with guided [OINAK] batch + lexicon runs cleanly
    prompt = build_bertso_prompt(meter="kopla_handia", gaia="Negua")
    res = generate_guided_bertso(
        m, prompt, meter="kopla_handia", num_candidates=4, max_line_bytes=24,
        temperature=0.85, seed=0, rhyme_lexicon=lex,
    )
    assert len(res["lines"]) == 4
    assert "is_strict_valid_bertso" in res


def test_rhyme_phonetics_palatalization_classic_orthography_and_glides():
    """Phonetic normalizer aligns batua vs classic/oral Basque (in/ñ, il/ll, iy/i, v/b, c/qu/ch, tt/dd)."""
    from src.bertso_eval import check_rhyme_quality, syllable_rhyme_tail

    # Palatalization: oina/oña, baina/baña/azaña/alajaina, mina/miña, samiñean/eginean/egunean
    for words in (
        ["oina", "oña", "oiña"],
        ["baina", "baña", "baiña", "azaña", "alajaina"],
        ["mina", "miña"],
        ["egunean", "zortzigarrenean", "samiñean", "eginean"],
        ["maila", "mailla", "malla"],
        ["madrilla", "billa", "armilla", "pantorrila"],
        ["isillik", "zintzilik", "bizirik", "merezirik"],
        # Classic/oral glide iy+V -> i+V and word-final y -> i
        ["erriya", "herria", "berriya", "berria"],
        ["biziya", "bizia", "guziya", "guzia"],
        ["mendiyan", "mendian", "erdiyan", "erdian"],
        ["biyar", "bihar"],
        ["whisky", "wiski"],
        # Classic orthography & loanwords (v/b, ch/tx, qu/k, c/k, c+e/i->s, geminates tt/dd)
        ["maravilla", "marabilla"],
        ["echian", "etxian"],
        ["baquia", "bakia"],
        ["beca", "beka"],
        ["vasco", "basko"],
        ["kitto", "mito"],
        ["maddi", "madi"],
    ):
        q = check_rhyme_quality(words)
        assert q["all_rhyme"] is True, f"Expected all_rhyme for {words}"
        assert q["rich_rhyme"] is True, f"Expected rich_rhyme for {words}"

    # Word-final -in/-il without a following vowel must NOT collapse (zain != izan, zail != behar)
    assert syllable_rhyme_tail("zain") != syllable_rhyme_tail("izan")
    assert syllable_rhyme_tail("zail") != syllable_rhyme_tail("behar")


# ------------------------------------------------------------------ SFT loop fail-safes
def _synthetic_sft_env(tmp_path: Path, bodies: list[int], header_pad: int = 0):
    """Write a tiny ``bertsos.bin`` + manifest; ``bodies[i]`` = body lines of unit i."""
    blob = bytearray()
    records = []
    for i, n_lines in enumerate(bodies):
        header = (f"[NEURRIA: zortziko_handia]\n[GAIA: gai sintetikoa {i}"
                  f"{'x' * header_pad}]\n[BERTSOA]\n")
        body = "".join(f"lerro sintetiko bat da hau {j}\n" for j in range(n_lines))
        unit = (header + body + "<|endoftext|>\n").encode("utf-8")
        records.append({"id": f"doc{i}", "start_byte": len(blob),
                        "byte_len": len(unit)})
        blob.extend(unit)
    bin_path = tmp_path / "bertsos.bin"
    bin_path.write_bytes(bytes(blob))
    man_path = tmp_path / "bertsos_manifest.jsonl"
    man_path.write_text("".join(json.dumps(r) + "\n" for r in records),
                        encoding="utf-8")
    return bin_path, man_path


def _sft_args(tmp_path: Path, bin_path: Path, man_path: Path, **over):
    import argparse
    import torch
    base = dict(
        bertsos_bin=str(bin_path), bertsos_manifest=str(man_path),
        out_dir=str(tmp_path / "out"), seed=0, optimizer="adamw",
        scheduler="cosine", weight_decay=0.05, lr=1e-3, warmup_steps=1,
        max_steps=2, seq_len=128, batch_size=2, mask_header=True,
        oinak_dropout=0.0, z_loss=0.0, grad_clip=1.0, dtype=torch.float32,
        log_every=0, eval_every=0)
    base.update(over)
    return argparse.Namespace(**base)


def _tiny_sft_model():
    from src.model import ModelConfig, build_model
    import torch
    return build_model(ModelConfig(hidden_dim=32, num_layers=1, num_heads=4,
                                   ffn_dim=64, max_seq_len=256),
                       dtype=torch.float32)


def test_sft_aborts_on_non_finite_loss_before_saving(tmp_path):
    """A NaN loss stops SFT before optimizer.step(); no checkpoint is written."""
    import pytest
    import torch
    from scripts.finetune_bertsos import run_sft

    bin_path, man_path = _synthetic_sft_env(tmp_path, bodies=[2] * 40)
    args = _sft_args(tmp_path, bin_path, man_path)
    model = _tiny_sft_model()
    with torch.no_grad():
        model.head.weight.fill_(float("nan"))
    with pytest.raises(FloatingPointError, match="step 1"):
        run_sft(args, model, torch.device("cpu"))
    assert not list(Path(args.out_dir).glob("*.pt"))


def test_sft_last_checkpoint_is_saved_before_final_eval(tmp_path, monkeypatch):
    """A crash in the final SFT evaluation must not lose the fine-tuned weights."""
    import pytest
    import torch
    import scripts.finetune_bertsos as fb

    bin_path, man_path = _synthetic_sft_env(tmp_path, bodies=[2] * 40)
    args = _sft_args(tmp_path, bin_path, man_path)
    real_eval = fb.eval_sft
    calls = {"n": 0}

    def _eval(*a, **k):
        calls["n"] += 1
        if calls["n"] > 1:           # 1st call = pre-training baseline
            raise RuntimeError("sft dev eval exploded")
        return real_eval(*a, **k)

    monkeypatch.setattr(fb, "eval_sft", _eval)
    with pytest.raises(RuntimeError, match="sft dev eval exploded"):
        fb.run_sft(args, _tiny_sft_model(), torch.device("cpu"))
    assert (Path(args.out_dir) / "bertso_sft.pt").exists()


# ------------------------------------------------------------------ SFT truncation visibility
def test_sft_truncation_stats_counts_lost_lines_and_bodies():
    """make_sft_batch keeps unit[:seq_len+1]; the stats must expose what is cut."""
    from scripts.finetune_bertsos import sft_truncation_stats

    def unit(n_lines: int, header: bytes = b"") -> bytes:
        return header + b"[BERTSOA]\n" + b"aaaa\n" * n_lines + b"<|endoftext|>\n"

    fits = unit(1)                                   # 29 B
    eos_only = unit(3)                               # 39 B: 3 lines end at byte 25
    two_lost = unit(5)                               # 49 B: lines 4-5 cut
    no_body = unit(2, header=b"[GAIA: " + b"x" * 40 + b"]\n")   # body starts at 59
    st = sft_truncation_stats([fits, eos_only, two_lost, no_body], seq_len=28)
    assert st["units"] == 4
    assert st["truncated_units"] == 3                # all but `fits` exceed 29 B
    assert st["body_lines"] == 1 + 3 + 5 + 2
    # kept window = 29 B -> body bytes 10..28 -> 3 complete 5-byte lines
    assert st["body_lines_lost"] == 0 + 0 + 2 + 2
    assert st["units_without_body"] == 1
    assert st["max_unit_bytes"] == len(no_body)

    st_ok = sft_truncation_stats([fits, eos_only, two_lost, no_body], seq_len=128)
    assert st_ok["truncated_units"] == 0
    assert st_ok["body_lines_lost"] == 0
    assert st_ok["units_without_body"] == 0


def test_run_sft_warns_when_seq_len_truncates_units(tmp_path, caplog):
    """The silent-truncation trap (audit A.1) must be logged at WARNING."""
    import logging
    import torch
    from scripts.finetune_bertsos import run_sft

    bin_path, man_path = _synthetic_sft_env(tmp_path, bodies=[12] * 40)
    args = _sft_args(tmp_path, bin_path, man_path, seq_len=128, max_steps=1)
    with caplog.at_level(logging.INFO, logger="scripts.finetune_bertsos"):
        run_sft(args, _tiny_sft_model(), torch.device("cpu"))
    warns = [r for r in caplog.records
             if r.levelno == logging.WARNING and "truncat" in r.message]
    assert warns, "truncated SFT units must produce a WARNING"
    assert "body lines" in warns[0].message


def test_run_sft_does_not_warn_when_units_fit(tmp_path, caplog):
    import logging
    import torch
    from scripts.finetune_bertsos import run_sft

    bin_path, man_path = _synthetic_sft_env(tmp_path, bodies=[2] * 40)
    args = _sft_args(tmp_path, bin_path, man_path, seq_len=256, max_steps=1)
    with caplog.at_level(logging.INFO, logger="scripts.finetune_bertsos"):
        run_sft(args, _tiny_sft_model(), torch.device("cpu"))
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_make_sft_batch_dynamic_padding_matches_full_seq_len_loss():
    """Dynamic batch padding trims trailing -100 pads with identical causal loss."""
    import torch
    import torch.nn.functional as F
    from scripts.finetune_bertsos import make_sft_batch

    u_short = b"[GAIA: a]\n[BERTSOA]\nlerro bat\n"
    u_mid = b"[GAIA: a]\n[BERTSOA]\nlerro bat\nlerro bi gehiago\n"
    seq_len = 128
    x_dyn, y_dyn = make_sft_batch([u_short, u_mid], [0, 1], seq_len=seq_len)
    assert x_dyn.shape == (2, len(u_mid) - 1)
    assert x_dyn.shape[1] < seq_len

    # Compare against manually full-padded [B, seq_len] tensors
    x_full = torch.full((2, seq_len), 10, dtype=torch.uint8)
    y_full = torch.full((2, seq_len), -100, dtype=torch.long)
    x_full[:, :x_dyn.shape[1]] = x_dyn
    y_full[:, :y_dyn.shape[1]] = y_dyn

    model = _tiny_sft_model().eval()
    with torch.no_grad():
        l_dyn = F.cross_entropy(model(x_dyn).reshape(-1, 256).float(),
                                y_dyn.reshape(-1), ignore_index=-100)
        l_full = F.cross_entropy(model(x_full).reshape(-1, 256).float(),
                                 y_full.reshape(-1), ignore_index=-100)
    assert abs(l_dyn.item() - l_full.item()) < 1e-6


def test_rft_aborts_on_non_finite_loss_and_saves_before_final_eval(tmp_path, monkeypatch):
    """run_rft mirrors run_sft fail-safes: abort on NaN, save before final eval."""
    import pytest
    import torch
    import scripts.finetune_bertsos as fb

    bin_path, man_path = _synthetic_sft_env(tmp_path, bodies=[2] * 40)
    fake_rollout = {
        "is_valid_bertso": True,
        "reward": 9.0,
        "lines": ["lerro bat", "lerro bi"],
        "text": "lerro bat\nlerro bi",
    }
    monkeypatch.setattr(fb, "generate_guided_bertso", lambda *a, **k: fake_rollout)

    rft_extra = dict(rft_samples=2, rft_candidates=2, rft_min_reward=6.0,
                     rft_allow_invalid=False, temperature=0.8)

    # 1. NaN loss aborts before optimizer.step() and writes no checkpoint
    args_nan = _sft_args(tmp_path / "nan", bin_path, man_path, **rft_extra)
    m_nan = _tiny_sft_model()
    with torch.no_grad():
        m_nan.head.weight.fill_(float("nan"))
    with pytest.raises(FloatingPointError, match="step 1"):
        fb.run_rft(args_nan, m_nan, torch.device("cpu"))
    assert not list(Path(args_nan.out_dir).glob("*.pt"))

    # 2. Final checkpoint is persisted before the final eval_sft
    args_ok = _sft_args(tmp_path / "ok", bin_path, man_path, **rft_extra)
    real_eval = fb.eval_sft
    calls = {"n": 0}

    def _boom_eval(*a, **k):
        calls["n"] += 1
        if calls["n"] > 1:
            raise RuntimeError("rft dev eval exploded")
        return real_eval(*a, **k)

    monkeypatch.setattr(fb, "eval_sft", _boom_eval)
    with pytest.raises(RuntimeError, match="rft dev eval exploded"):
        fb.run_rft(args_ok, _tiny_sft_model(), torch.device("cpu"))
    assert (Path(args_ok.out_dir) / "bertso_rft.pt").exists()


def test_downstream_bertso_clis_expose_arch_opt_in_flags():
    """finetune/eval/generate scripts accept --qk-norm-pre-rope (and muon gates for finetune), default False."""
    from scripts.eval_bertso_suite import build_arg_parser as eval_parser
    from scripts.finetune_bertsos import build_arg_parser as ft_parser
    from scripts.generate_bertso import build_arg_parser as gen_parser

    ft_def = ft_parser().parse_args([])
    assert ft_def.qk_norm_pre_rope is False and ft_def.muon_gates_adamw is False
    ft_on = ft_parser().parse_args(["--qk-norm-pre-rope", "--muon-gates-adamw"])
    assert ft_on.qk_norm_pre_rope is True and ft_on.muon_gates_adamw is True

    for parser_fn in (eval_parser, gen_parser):
        assert parser_fn().parse_args([]).qk_norm_pre_rope is False
        assert parser_fn().parse_args(["--qk-norm-pre-rope"]).qk_norm_pre_rope is True


def test_make_sft_batch_masks_header_even_when_truncated_before_marker(tmp_path):
    """A header longer than seq_len must be fully masked (-100), never leaked into loss."""
    import torch
    from scripts.finetune_bertsos import make_sft_batch, run_sft

    long_hdr = b"[NEURRIA: zortziko_handia]\n[GAIA: " + b"a" * 200 + b"]\n[BERTSOA]\nlerro bat\n"
    x, y = make_sft_batch([long_hdr], [0], seq_len=64, mask_header=True)
    assert x.shape == (1, 64)
    assert (y == -100).all(), "truncated header bytes must stay masked (-100)"

    # run_sft skips all-masked batches cleanly instead of crashing on 0/0 NaN CE
    bin_path, man_path = _synthetic_sft_env(tmp_path, bodies=[2] * 20, header_pad=200)
    args = _sft_args(tmp_path, bin_path, man_path, seq_len=64, max_steps=2)
    res = run_sft(args, _tiny_sft_model(), torch.device("cpu"))
    assert res["steps"] == 2
    assert (Path(args.out_dir) / "bertso_sft.pt").exists()


def test_capa_a_cesura_morph_potto_suffixal_rhyme_and_stanza_tiers(tmp_path):
    """Capa A: cesura 5+5, morphological potto, suffixal rhyme, and per-stanza [KALITATEA]."""
    from src.bertso_eval import (
        check_morphological_potto,
        classify_stanza_quality,
        has_cesura,
        is_suffixal_rhyme,
        stanza_repetition_ratio,
    )

    # 1. Cesura 5+5 on 10-syllable odd lines
    assert has_cesura("Lagun zaharrak bildu dira gaur") is True
    assert has_cesura("gazte denborak gogoan hartuz") is True
    assert has_cesura("baina plazak deitzen gaitu berriz") is False  # splits 'deitzen' across 5

    # 2. Morphological potto catches stem reuse without false positives on kontra/ondoren
    assert check_morphological_potto(["etxea", "etxean", "kalea", "bidea"]) is True
    assert check_morphological_potto(["dauka", "luke", "dabillen", "daukan"]) is True
    assert check_morphological_potto(["konta", "kontra", "bota", "ta"]) is False
    assert check_morphological_potto(["ondoen", "ondoren", "lehen", "hemen"]) is False

    # 3. Suffixal rhyme detects uniform grammatical endings while preserving lexical rich rhyme
    assert is_suffixal_rhyme(["pensatzen", "kantatzen", "adoratzen", "kontsolatzen"]) is True
    assert is_suffixal_rhyme(["trajean", "gorputzean", "okotzean", "ortzean"]) is True
    assert is_suffixal_rhyme(["kantari", "dantzari", "gidari", "zaindari"]) is False
    assert is_suffixal_rhyme(["garia", "harria", "herria", "argia"]) is False

    # 4. Intra-stanza repetition
    assert stanza_repetition_ratio(_ZH) <= 0.15
    repetitive = ["mendia mendia mendia mendia"] * 4
    assert stanza_repetition_ratio(repetitive) > 0.5

    # 5. Per-stanza classification: tier 1 (clean 8/8), tier 2 (9-syl or suffixal), tier 3 (potto)
    zh_exact = list(_ZH)
    zh_exact[6] = "baina plazak deitzen gaitu berriz"  # 10 syllables (line 7 of _ZH is 9-syl)
    q1 = classify_stanza_quality(zh_exact, meter_key="zortziko_handia")
    assert q1["tier"] == "1" and q1["cesura_ratio"] >= 0.75
    assert classify_stanza_quality(_ZH, meter_key="zortziko_handia")["tier"] == "2"

    suffixal_stanza = [
        "Lagun zaharrak bildu dira gaur",
        "plazan gogotik kantatzen,",
        "gazte denborak gogoan hartuz",
        "elkarrekin gaur dantzatzen,",
        "urteak joan dira eta orain",
        "istorioak kontatzen,",
        "baina bihotzak beti jarraitzen",
        "du euskarari lotzen.",
    ]
    q2 = classify_stanza_quality(suffixal_stanza, meter_key="zortziko_handia")
    assert q2["tier"] == "2" and q2["suffixal_rhyme"] is True

    potto_stanza = list(zh_exact)
    potto_stanza[7] = "elkarren lagun kantari."
    q3 = classify_stanza_quality(potto_stanza, meter_key="zortziko_handia")
    assert q3["tier"] == "3" and "potto" in q3["reasons"]

    # 6. pack_bertsos assigns [KALITATEA] per stanza (even inside the same BDB document with [GAIA])
    raw = tmp_path / "raw.jsonl"
    raw.write_text(json.dumps({
        "id": "https://bdb/mix",
        "egilea": "Bertsolari",
        "neurria": _ZH_NEURRIA,
        "gaia": "Aspaldiko lagunak plazan elkartu zarete.",
        "quality_tier": "3",  # document-level label must be overridden per stanza
        "testua": "\n".join(zh_exact) + "\n\n" + "\n".join(potto_stanza),
    }) + "\n", encoding="utf-8")
    out_bin, out_man = tmp_path / "o.bin", tmp_path / "m.jsonl"
    stats = pack_bertsos(str(raw), str(out_bin), str(out_man))
    recs = [json.loads(ln) for ln in out_man.read_text(encoding="utf-8").splitlines()]
    assert [r["tier"] for r in recs] == ["1", "3"]
    assert stats["tier_counts"] == {"1": 1, "2": 0, "3": 1}
    blob = out_bin.read_bytes().decode("utf-8")
    assert "[KALITATEA: 1]\n[EGILEA: Bertsolari]" in blob
    assert "[KALITATEA: 3]\n[EGILEA: Bertsolari]" in blob


def test_capa_a_reward_and_aggregate_penalize_suffixal_and_morph_potto():
    """compute_bertso_reward + aggregate_bertso_results expose cesura, morph_potto & suffixal_rhyme."""
    from src.bertso_decode import compute_bertso_reward
    from src.bertso_eval import aggregate_bertso_results

    zh_exact = list(_ZH)
    zh_exact[6] = "baina plazak deitzen gaitu berriz"
    r_clean = compute_bertso_reward("\n".join(zh_exact), meter="zortziko_handia")
    assert r_clean["cesura_acc"] == 0.75
    assert r_clean["morph_potto"] is False
    assert r_clean["suffixal_rhyme"] is False

    # Same 8/8 meter + rich rhyme, but purely grammatical -tzen suffixal rhyme
    suf_lines = [
        "Lagun zaharrak bildu dira gaur",
        "plazan gogotik kantatzen,",
        "gazte denborak gogoan hartuz",
        "elkarrekin gaur dantzatzen,",
        "urteak joan dira eta orain",
        "istorioak kontatzen,",
        "baina plazak deitzen gaitu berriz",
        "elkarri gaur laguntzen.",
    ]
    r_suf = compute_bertso_reward("\n".join(suf_lines), meter="zortziko_handia")
    assert r_suf["suffixal_rhyme"] is True
    assert r_suf["reward"] < r_clean["reward"]

    # Non-exact morphological potto (dauka / daukan) must score below clean
    mp_lines = [
        "Lagun zaharrak bildu dira gaur",
        "bihotzak indar hau dauka,",
        "gazte denborak gogoan hartuz",
        "aurrera egiteko gauza,",
        "urteak joan dira eta orain",
        "gogoan beti nik daukan,",
        "baina plazak deitzen gaitu berriz",
        "mundu hau ez da hain laua.",
    ]
    r_mp = compute_bertso_reward("\n".join(mp_lines), meter="zortziko_handia")
    assert r_mp["morph_potto"] is True and r_mp["has_potto"] is False

    agg = aggregate_bertso_results([
        {"meter": "zortziko_handia", "text": "\n".join(zh_exact), **r_clean},
        {"meter": "zortziko_handia", "text": "\n".join(suf_lines), **r_suf},
    ])
    assert agg["mean_cesura_acc"] == 0.75
    assert agg["suffixal_rhyme_rate"] == 0.5
    assert agg["morph_potto_rate"] == 0.0


def test_capa_b_semantic_fluency_and_pmi_gaia_offline():
    """Layer-B external scorer computes fluency_bpb and positive PMI_gaia when topic aids prediction."""
    import torch
    from scripts.eval_hf_bpb import build_arg_parser, score_bertsos_semantic

    # Verify CLI exposes --score-suite-json
    args = build_arg_parser().parse_args(["--model", "dummy", "--score-suite-json", "x.json"])
    assert args.score_suite_json == "x.json"

    class _ByteTok:
        def __call__(self, text, add_special_tokens=False, return_tensors="pt"):
            return {"input_ids": torch.tensor([list(text.encode("utf-8"))], dtype=torch.long)}

    class _TopicAwareLM:
        """Mock CausalLM that assigns higher prob to 'negua' when 'Gaia:' contains 'negua'."""
        def __call__(self, input_ids):
            B, T = input_ids.shape
            logits = torch.zeros((B, T, 256), dtype=torch.float32)
            txt = bytes(input_ids[0].tolist()).decode("utf-8", errors="ignore")
            has_negua_gaia = "Gaia:" in txt and "negua" in txt.split("Bertsoa:", 1)[0].lower()
            for t in range(T - 1):
                nxt = int(input_ids[0, t + 1].item())
                logits[0, t, nxt] = 4.0 if has_negua_gaia else 1.0
            return logits

    samples = [
        {"prompt_id": 0, "meter": "zortziko_handia",
         "gaia": "Negua iritsi da herrira.", "text": "Negua hotza da mendian\nelurra kalean."},
        {"prompt_id": 1, "meter": "zortziko_handia",
         "gaia": "Uda beroa hondartzan.", "text": "Negua hotza da mendian\nelurra kalean."},
    ]
    res = score_bertsos_semantic(_TopicAwareLM(), _ByteTok(), samples, device=torch.device("cpu"))
    assert res["summary"]["n"] == 2
    assert res["summary"]["n_with_gaia"] == 2
    on_topic, off_topic = res["samples"][0], res["samples"][1]
    assert on_topic["pmi_gaia_bpb"] > 0.0
    assert on_topic["cond_bpb"] < on_topic["fluency_bpb"]
    assert abs(off_topic["pmi_gaia_bpb"]) < 1e-4
    assert res["summary"]["positive_pmi_rate"] == 0.5
