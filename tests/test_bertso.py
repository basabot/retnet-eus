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
    check_potto_and_poor_rhyme,
    count_syllables,
    evaluate_stanza,
    extract_rhyme_words,
    score_bertso,
    split_stanzas,
)

# Real BDB fixture (Mañukorta, Tolosa 1986, Zortziko handia)
_BDB_HTML = """
<html><body>
<h1>BDB Bertsolaritzaren datu-basea</h1>
<div class="panel-body"><dl class="dl-horizontal">
 <dt>Kategoria</dt><dd>Bat-batekoa</dd>
 <dt>Lana</dt><dd>Bakarka gaia-emanda</dd>
 <dt>Jarritako gaia</dt><dd>Lorerik bilatu ezin duen erlea zara zu.</dd>
</dl></div>
<div class="panel-body"><dl class="dl-horizontal">
 <dt>Doinua</dt><dd>Zeru altuan zegoen Jaunak</dd>
 <dt>Neurria / Estrofaren izena</dt><dd>Zortziko handia (hg) / Lau puntuko handia (ip)</dd>
</dl></div>
<div id="transkripzioa">
 <h4>1986-03-09 Tolosa Txapelketa 11:30 [Bertsoa] / Gregorio  Larrañaga "Mañukorta"</h4>
 <p>
  <span class="emaitza_sekzioa">Neurria:</span> Zortziko handia (hg) / Lau puntuko handia (ip)<br/>
  <span class="emaitza_sekzioa">Kokapena:</span> XDZ - Xenpelar Dokumentazio Zentroa
 </p>
 <hr/>
 Ni burrundaka mendirik mendi<br/>
 hor egiten naiz saiatu,<br/>
 hega txikikin nere hegara<br/>
 egun guztian nekatu,<br/>
 baina hala ta ere nere burua<br/>
 nik ezin neike ukatu,<br/>
 lanian saiatzen naiz baino<br/>
 lorerik ezin topatu.<br/><br/>
 Buru gainetik ez dit aldetzen<br/>
 hartuta dedan ustia,<br/>
 udaberrian aztertuko det<br/>
 zelai eskina guztia,<br/>
 lorerik ezin topatu eta<br/>
 malkotan nago bustia,<br/>
 nolan arraio egin nezake<br/>
 nik negurako eztia?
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
    """Syllable counting with diphthongs and synalepha on real verses."""
    assert count_syllables("Ni burrundaka mendirik mendi") == 10
    assert count_syllables("hor egiten naiz saiatu,") == 8
    assert count_syllables("lorerik ezin topatu.") == 8
    assert count_syllables("zelai eskina guztia,") == 8  # diphthong ai + synalepha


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
    rec = parse_bdb_html(_BDB_HTML, "https://bdb.bertsozale.eus/web/bertso/view/g4i2g")
    assert rec is not None
    assert "Mañukorta" in rec["egilea"]
    assert "Zortziko handia" in rec["neurria"]
    assert rec["gaia"] == "Lorerik bilatu ezin duen erlea zara zu."
    assert rec["doinua"] == "Zeru altuan zegoen Jaunak"
    assert rec["lana"] == "Bakarka gaia-emanda"
    assert "Neurria:" not in rec["testua"]
    assert "Kokapena:" not in rec["testua"]
    stanzas = split_stanzas(rec["testua"])
    assert len(stanzas) == 2
    assert len(stanzas[0]) == 8 and len(stanzas[1]) == 8
    ev0 = evaluate_stanza(stanzas[0])
    assert ev0["rhyme_words"] == ["saiatu", "nekatu", "ukatu", "topatu"]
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
    assert "[OINAK: saiatu, nekatu, ukatu, topatu]" in content
    assert "[BERTSOA]\nNi burrundaka" in content


def test_bdb_anota_turnos_ofizioka():
    """In multi-bertsolari sessions (ofizioka), detects and tags [TXANDA: X]."""
    html = """
    <html><body><div id="transkripzioa">
     <h4>1986-03-09 [Bertsoa] / Gregorio Larrañaga, Sebastian Lizaso</h4>
     <p><span class="emaitza_sekzioa">Neurria:</span> Zortziko handia<br/></p>
     <hr/>
     Lizaso<br/>
     Biok lagunak bainan ezberdin<br/>
     tratatu izan gaituzte,<br/>
     erretiroa gogokoa dut<br/>
     ezetzik inork ez uste,<br/>
     Mañukorta<br/>
     Hau lanera ni jubilauta<br/>
     hortan ba degu aldia,<br/>
     hala ere maite gaur bezelako<br/>
     eguzkidun egualdia.
    </div></body></html>
    """
    rec = parse_bdb_html(html, "https://bdb/ofizio")
    assert rec is not None
    assert "[TXANDA: Lizaso]" in rec["testua"]
    assert "[TXANDA: Mañukorta]" in rec["testua"]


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
        "Ni burrundaka mendirik mendi",
        "hor egiten naiz saiatu,",
        "hega txikikin nere hegara",
        "egun guztian nekatu,",
        "baina hala ta ere nere burua",
        "nik ezin neike ukatu,",
        "lanian saiatzen naiz baino",
        "lorerik ezin topatu.",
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
        "Ni burrundaka mendirik mendi", "hor egiten naiz saiatu,",
        "hega txikikin nere hegara", "egun guztian nekatu,",
        "baina hala ta ere nere burua", "nik ezin neike ukatu,",
        "lanian saiatzen naiz baino", "lorerik ezin topatu.",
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
        "Ni burrundaka mendirik mendi", "hor egiten naiz saiatu,",
        "hega txikikin nere hegara", "egun guztian nekatu,",
        "baina hala ta ere nere burua", "nik ezin neike ukatu,",
        "lanian saiatzen naiz baino", "lorerik ezin topatu,",
        "udaberrian aztertuko det", "zelai eskina guztia,",
        "malkotan nago ezin topatu", "nik negurako eztia.",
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
     Ni burrundaka mendirik mendi<br/>
     hor egiten naiz saiatu (bis)<br/>
     hega txikikin nere hegara<br/>
     egun guztian nekatu,<br/>
     baina hala ta ere nere burua<br/>
     nik ezin neike ukatu,<br/>
     lanian saiatzen naiz baino<br/>
     lorerik ezin topatu.<br/><br/>
     Egaña: Ni burrundaka mendirik mendi<br/>
     hor egiten naiz saiatu,<br/>
     hega txikikin nere hegara<br/>
     egun guztian nekatu,<br/>
     baina hala ta ere nere burua<br/>
     nik ezin neike ukatu,<br/>
     lanian saiatzen naiz baino<br/>
     lorerik ezin topatu.<br/><br/>
     I. Zelaia:<br/>
     Ni burrundaka mendirik mendi<br/>
     hor egiten naiz saiatu,<br/>
     hega txikikin nere hegara<br/>
     egun guztian nekatu,<br/>
     baina hala ta ere nere burua<br/>
     nik ezin neike ukatu,<br/>
     lanian saiatzen naiz baino<br/>
     lorerik ezin topatu.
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
    # Verse line 2 ends with 'saiatu', not '(bis)'
    assert stanzas[0][2] == "hor egiten naiz saiatu"
