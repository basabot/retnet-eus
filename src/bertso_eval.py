"""Deterministic Basque bertso evaluation engine (meter, rhyme, and potto).

Follows Basque bertsolarismo phonetic conventions (Agirrezabal / Bertsozale):
  - Syllable range ``syllable_range(line) -> (lo, hi)`` treating inter-word
    synalepha and oral hiatus contraction as optional in sung performance.
  - Per-stanza evaluation (never conflating distinct stanzas).
  - Phonetic equivalence classes: stops ``p/b``, ``t/d``, ``k/g``, sibilants
    ``tx/ts/tz/s/z/x -> S``, nasals ``n/m -> n``, liquids ``rr/l/r -> r``.
  - Two-tier rhyme check: valid syllable rhyme (final consonant + vowel + coda,
    supporting monorhyme and adjacent pairs) and rich rhyme (2-vowel tail).
  - Potto: exact repetition of the same rhyming word within a single stanza.
"""
from __future__ import annotations

import re

__all__ = [
    "METER_PATTERNS",
    "METER_DISPLAY",
    "syllable_range",
    "syllable_distance",
    "count_syllables",
    "has_cesura",
    "split_stanzas",
    "normalize_rhyme_phonetics",
    "syllable_rhyme_tail",
    "rhyme_tail",
    "extract_rhyme_words",
    "check_morphological_potto",
    "is_suffixal_rhyme",
    "stanza_repetition_ratio",
    "check_rhyme_quality",
    "check_potto_and_poor_rhyme",
    "check_potto",
    "infer_meter",
    "normalize_meter_name",
    "evaluate_stanza",
    "classify_stanza_quality",
    "score_bertso",
    "compute_diversity_metrics",
    "aggregate_bertso_results",
]

_METER_FAMILIES: tuple[tuple[str, str, int], ...] = (
    ("kopla", "bi puntuko", 4),
    ("zortziko", "lau puntuko", 8),
    ("hamarreko", "bost puntuko", 10),
    ("hamabiko", "sei puntuko", 12),
    ("hamalauko", "zazpi puntuko", 14),
    ("hamaseiko", "zortzi puntuko", 16),
)


def _build_meter_tables() -> tuple[dict[str, list[int]], dict[str, str]]:
    patterns: dict[str, list[int]] = {}
    display: dict[str, str] = {}
    for hg_name, ip_name, n_lines in _METER_FAMILIES:
        pairs = n_lines // 2
        patterns[f"{hg_name}_handia"] = [10, 8] * pairs
        patterns[f"{hg_name}_txikia"] = [7, 6] * pairs
        if n_lines == 4:
            display[f"{hg_name}_handia"] = "Kopla handia"
            display[f"{hg_name}_txikia"] = "Kopla txikia"
        else:
            hg_cap = hg_name.capitalize()
            ip_cap = ip_name.capitalize()
            display[f"{hg_name}_handia"] = f"{hg_cap} handia (hg) / {ip_cap} handia (ip)"
            display[f"{hg_name}_txikia"] = f"{hg_cap} txikia (hg) / {ip_cap} txikia (ip)"
            patterns[f"{hg_name}_berdina"] = [8] * n_lines
            display[f"{hg_name}_berdina"] = (
                f"{hg_cap} berdina, {pairs} puntuz eta 8 silabaz (hg) / "
                f"{ip_cap} berdina 16 silabaz (ip)"
            )
    return patterns, display


METER_PATTERNS, METER_DISPLAY = _build_meter_tables()

_YEAR_RE = re.compile(r"^\d{4}$")
_STRICT_DIPH_RE = re.compile(r"ai|ei|oi|ui|au|eu")
_SYNALEPHE_RE = re.compile(
    r"(?<!ai)(?<!ei)(?<!oi)(?<!ui)(?<!au)(?<!eu)(?<=[aeiou])\s+h?[aeiou]"
)
_ORAL_HIATUS_RE = re.compile(r"ia|ie|io|ua|ue|uo|ea|oa")


def _strip_accents(s: str) -> str:
    return (s.replace("á", "a").replace("é", "e").replace("í", "i")
            .replace("ó", "o").replace("ú", "u").replace("ü", "u"))


def syllable_range(line: str) -> tuple[int, int]:
    """Return ``(lo, hi)`` valid sung syllable counts for a Basque verse line.

    ``hi`` keeps inter-word boundaries and oral hiatuses separate; ``lo``
    applies optional synalephas and oral hiatus contractions common in sung
    bertsolarismo.
    """
    line_lower = _strip_accents(line.lower().strip())
    if not line_lower:
        return (0, 0)
    vowels = len(re.findall(r"[aeiou]", line_lower))
    if vowels == 0:
        return (0, 0)
    diph = len(_STRICT_DIPH_RE.findall(line_lower))
    syn = len(_SYNALEPHE_RE.findall(line_lower))
    oral = len(_ORAL_HIATUS_RE.findall(line_lower))
    hi = max(1, vowels - diph)
    lo = max(1, vowels - diph - syn - oral)
    return (lo, hi)


def syllable_distance(line: str, target: int) -> int:
    """Return ``0`` if ``target`` falls inside ``syllable_range(line)``, else gap."""
    lo, hi = syllable_range(line)
    if lo <= target <= hi:
        return 0
    return target - hi if target > hi else lo - target


def count_syllables(line: str) -> int:
    """Count syllables using standard diphthongs and inter-word synalephas."""
    line_lower = _strip_accents(line.lower().strip())
    if not line_lower:
        return 0
    vowels = len(re.findall(r"[aeiou]", line_lower))
    if vowels == 0:
        return 0
    diphthongs = len(_STRICT_DIPH_RE.findall(line_lower))
    synalephas = len(_SYNALEPHE_RE.findall(line_lower))
    return max(1, vowels - diphthongs - synalephas)


def has_cesura(line: str, split_at: int = 5, target: int = 10) -> bool:
    """Return True iff ``line`` admits a word-boundary cesura (*etena*) at ``split_at``.

    In Basque ``*_handia`` meters, 10-syllable odd lines divide rhythmically
    into ``5 + 5`` hemistichs without splitting a word across the pause.
    Because the pause blocks synalepha across the boundary, both halves are
    checked independently against ``split_at`` and ``target - split_at``.
    """
    words = [w for w in line.strip().split() if w]
    if len(words) < 2:
        return False
    right_target = target - split_at
    for k in range(1, len(words)):
        lo_l, hi_l = syllable_range(" ".join(words[:k]))
        if lo_l <= split_at <= hi_l:
            lo_r, hi_r = syllable_range(" ".join(words[k:]))
            if lo_r <= right_target <= hi_r:
                return True
        if lo_l > split_at:
            break
    return False


def split_stanzas(bertso_text: str) -> list[list[str]]:
    """Split text into stanzas separated by blank lines."""
    stanzas: list[list[str]] = []
    cur: list[str] = []
    for raw in bertso_text.replace("\r\n", "\n").split("\n"):
        line = raw.strip()
        if not line:
            if cur:
                stanzas.append(cur)
                cur = []
            continue
        if _YEAR_RE.match(line):
            continue
        cur.append(line)
    if cur:
        stanzas.append(cur)
    return stanzas


def normalize_rhyme_phonetics(word: str) -> str:
    """Normalize Basque bertsolaritza phonetic & orthographic equivalence classes.

    Covers both euskara batua and classic/dialectal transcriptions (BDB/Armiarma):
      - Classic orthography & loanwords: ``ch -> tx``, ``qu(+e/i) -> k``,
        ``c(+e/i) -> s``, ``c -> k``, ``v -> b``, ``w -> u``, silent ``h -> ""``.
      - Oral/classic glide: ``iy(+V) -> i`` (``erriya/herria``, ``mendiyan/mendian``)
        and word-final ``y -> i`` (``whisky/wiski``).
      - Palatalization: ``([aeou])in(?=[aeiou]) -> \\1n`` and ``ñ -> n``
        (``oina/oña``, ``baina/baña/azaña``, ``mina/miña``);
        ``([aeou])il(?=[aeiou]) -> \\1l`` and ``ll -> l``
        (``maila/mailla``, ``madrilla/pantorrila``, ``isillik/zintzilik``).
      - Standard classes: stops ``b/p -> p``, ``d/t -> t``, ``g/k -> k``,
        nasals ``m/n/ñ -> n``, liquids ``rr/ll/l/r -> r``, geminates
        ``tt/dd -> t``, ``nn -> n``, and sibilants ``tx/ts/tz/s/z/x -> S``.
    """
    w = _strip_accents(word.lower())
    w = re.sub(r"[^a-zñ]", "", w)
    w = w.replace("ch", "tx")
    w = re.sub(r"qu(?=[ei])", "k", w)
    w = re.sub(r"c(?=[ei])", "s", w)
    w = w.replace("c", "k").replace("v", "b").replace("w", "u")
    w = w.replace("h", "")
    w = re.sub(r"iy(?=[aeiou])", "i", w)
    w = re.sub(r"y$", "i", w)
    w = w.replace("ñ", "n").replace("ll", "l")
    w = re.sub(r"([aeou])in(?=[aeiou])", r"\1n", w)
    w = re.sub(r"([aeou])il(?=[aeiou])", r"\1l", w)
    w = w.replace("b", "p").replace("d", "t").replace("g", "k")
    w = w.replace("m", "n").replace("rr", "r").replace("l", "r")
    w = re.sub(r"t{2,}", "t", w)
    w = re.sub(r"n{2,}", "n", w)
    w = re.sub(r"r{2,}", "r", w)
    for sib in ("tx", "ts", "tz", "s", "z", "x"):
        w = w.replace(sib, "S")
    return w


def syllable_rhyme_tail(word: str) -> str:
    """Normalized final-syllable rhyme core (onset consonant + vowel nucleus + coda).

    For words ending in a vowel pair (e.g. ``-ia``, ``-ea``, ``-ua`` such as
    ``ustia`` / ``guztia``), walks back across the vowel cluster plus its onset
    consonant (``-tia``) so open vowel-pair rhymes are never truncated to 1 char.
    """
    w = normalize_rhyme_phonetics(word)
    vowel_pos = [i for i, ch in enumerate(w) if ch in "aeiou"]
    if not vowel_pos:
        return w
    start = vowel_pos[-1]
    while start > 0 and w[start - 1] in "aeiou":
        start -= 1
    if start > 0 and w[start - 1] not in "aeiou":
        start -= 1
    return w[start:]


def rhyme_tail(word: str, n_vowels: int = 2) -> str:
    """Extract the phonetic tail starting from the last ``n_vowels`` vowels."""
    w = normalize_rhyme_phonetics(word)
    vowel_pos = [i for i, ch in enumerate(w) if ch in "aeiou"]
    if not vowel_pos:
        return w
    start = vowel_pos[-n_vowels] if len(vowel_pos) >= n_vowels else vowel_pos[0]
    return w[start:]


def _last_word(line: str) -> str:
    tokens = line.split()
    if not tokens:
        return ""
    return re.sub(r"[^\wñÑ]", "", tokens[-1]).lower()


def extract_rhyme_words(bertso_text: str | list[str],
                        even_only: bool = True,
                        preserve_empty: bool = False) -> list[str]:
    """Extract final words of rhyming lines (even lines = puntuak by default).

    When ``preserve_empty=True``, empty lines are kept in line-index counting so
    that missing lines do not shift odd/even rhyme parity.
    """
    if isinstance(bertso_text, str):
        raw_lines = [ln.strip() for ln in bertso_text.strip().split("\n")]
        lines = (raw_lines if preserve_empty
                 else [ln for ln in raw_lines if ln and not _YEAR_RE.match(ln)])
    else:
        lines = ([ln.strip() for ln in bertso_text] if preserve_empty
                 else [ln.strip() for ln in bertso_text if ln.strip()])

    # Skip a standalone speaker label (single capitalized word) in bertsoaldiak
    if (not preserve_empty and len(lines) >= 5
            and len(lines[0].split()) == 1 and lines[0][0].isupper()
            and not any(ch in lines[0] for ch in ",.;:!?")):
        lines = lines[1:]

    words: list[str] = []
    for i, line in enumerate(lines):
        if even_only and (i + 1) % 2 != 0:
            continue
        w = _last_word(line)
        if w:
            words.append(w)
    return words


# Conservative Basque inflectional suffixes (longest first) for morphological
# potto detection. Stripped only while keeping a stem of >= 4 characters.
_BASQUE_INFLECTION_SUFFIXES: tuple[str, ...] = (
    "etatik", "engatik", "engana", "etara", "etako", "ekiko", "engan",
    "tatik", "tzeko", "tzean", "tzera", "gatik", "tako", "tara", "tzea",
    "tzen", "tuta", "tuko", "teko", "tzat", "etik", "etan", "ekin", "aren",
    "gabe", "ten", "tik", "ari", "era", "ean", "ara", "ako", "kin", "ren",
    "tu", "ra", "ko", "an", "ak", "ek", "en", "ez", "az", "ik", "a",
)

# Grammatical/inflectional suffixes whose full repetition across all rhyme words
# marks a cheap suffixal rhyme (*errima atzizkiduna / merkea*).
_CHEAP_RHYME_SUFFIXES: tuple[str, ...] = (
    "etatik", "etara", "etako", "tzeko", "tzean", "tzera", "gatik",
    "tzen", "tzea", "tuta", "tuko", "teko", "etan", "etik", "ekin",
    "aren", "ean", "era", "tik", "ten", "tu",
)

# High-frequency Basque function words ignored in intra-stanza repetition checks.
_FUNCTION_WORDS: frozenset[str] = frozenset({
    "baina", "baino", "bainan", "hori", "hura", "haiek", "hauek", "horiek",
    "zela", "dela", "dira", "dago", "dute", "zuen", "ziren", "duten", "duen",
    "bere", "gure", "zure", "nere", "nire", "euren", "beren", "haien",
    "nola", "zein", "zergatik", "noiz", "non", "nora", "nondik",
    "esan", "egin", "izan", "behar", "nahi", "ezin", "ahal", "gabe",
    "beti", "orain", "gero", "hemen", "hortik", "handik", "arte", "baino",
    "guzti", "guztia", "dena", "denak", "beste", "batez", "baten", "batek",
    "bata", "baina", "ere", "eta", "edo", "ala", "baldin", "bada", "baña",
})


# Suffixes that in Basque morphophonology attach only after a vowel (prevents
# false stem collisions such as "kontra" -> "kont" colliding with "konta").
_VOWEL_ATTACHED_SUFFIXES: frozenset[str] = frozenset({"ra", "ren", "kin"})
_LEXICALIZED_NO_STEM: frozenset[str] = frozenset({"ondoren", "kontra"})


def _basque_stem(word: str) -> str:
    """Conservative Basque inflectional stem (minimum stem length 4)."""
    w = _strip_accents(re.sub(r"[^a-zñ]", "", word.lower()))
    if w in _LEXICALIZED_NO_STEM:
        return w
    for suf in _BASQUE_INFLECTION_SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            stem = w[:-len(suf)]
            if suf in _VOWEL_ATTACHED_SUFFIXES and stem[-1] not in "aeiou":
                continue
            return stem
    return w


def check_morphological_potto(rhyme_words: list[str]) -> bool:
    """Return True if two rhyme words share the same word or inflectional stem.

    Catches both exact potto (``etxea / etxea``) and morphological potto
    (``etxea / etxean``, ``laguna / lagunak``, ``egina / egin``).
    """
    if len(rhyme_words) < 2:
        return False
    clean = [_strip_accents(re.sub(r"[^a-zñ]", "", w.lower())) for w in rhyme_words if w]
    if len(clean) != len(set(clean)):
        return True
    stems = [_basque_stem(w) for w in clean]
    for i in range(len(stems)):
        if len(stems[i]) < 4:
            continue
        for j in range(i + 1, len(stems)):
            if stems[i] == stems[j]:
                return True
    return False


def is_suffixal_rhyme(rhyme_words: list[str]) -> bool:
    """Return True when all rhyme words end in the same productive grammatical suffix.

    In Basque bertsolaritza, rhyming identical verb/case inflections
    (e.g. ``kantatzen / dantzatzen / esaten / joaten`` or ``etxean / kalean /
    mendian / bidean``) is technically valid/rich by vowel tail but artistically
    cheap (*errima atzizkiduna / merkea*).
    """
    clean = [_strip_accents(re.sub(r"[^a-zñ]", "", w.lower())) for w in rhyme_words if w]
    if len(clean) < 3:
        return False
    for suf in _CHEAP_RHYME_SUFFIXES:
        # Require all words to share the suffix AND have a non-trivial stem (>= 2 chars)
        if all(w.endswith(suf) and len(w) - len(suf) >= 2 for w in clean):
            return True
    return False


def stanza_repetition_ratio(lines: list[str]) -> float:
    """Fraction of repeated content words (len >= 4, non-function) inside one stanza."""
    toks = [
        _strip_accents(w)
        for ln in lines
        for w in _word_tokens(ln)
        if len(w) >= 4 and _strip_accents(w) not in _FUNCTION_WORDS
    ]
    if len(toks) < 4:
        return 0.0
    return 1.0 - (len(set(toks)) / len(toks))


def check_rhyme_quality(rhyme_words: list[str]) -> dict:
    """Evaluate potto, valid syllable rhyme, and rich 2-vowel rhyme.

    Accepts both standard monorhyme (>=50% of all pairs matching) and paired
    adjacent rhymes (e.g. 2-4 / 6-8).
    """
    if len(rhyme_words) < 2:
        return {"has_potto": False, "valid_rhyme": False,
                "rich_rhyme": False, "all_rhyme": False, "all_rich_rhyme": False,
                "has_poor_rhyme": len(rhyme_words) > 0}

    has_potto = len(rhyme_words) != len(set(rhyme_words))
    t_syl = [syllable_rhyme_tail(w) for w in rhyme_words]
    t_rich = [rhyme_tail(w, n_vowels=2) for w in rhyme_words]
    n = len(rhyme_words)
    tot = n * (n - 1) // 2

    syl_pairs = sum(
        len(t_syl[i]) >= 2 and t_syl[i] == t_syl[j]
        for i in range(n) for j in range(i + 1, n)
    )
    rich_pairs = sum(
        t_rich[i] == t_rich[j]
        for i in range(n) for j in range(i + 1, n)
    )
    adj_valid = (
        n >= 4 and all(
            len(t_syl[i]) >= 2 and t_syl[i] == t_syl[i + 1]
            for i in range(0, n - 1, 2)
        )
    )
    adj_rich = (
        n >= 4 and all(
            t_rich[i] == t_rich[i + 1]
            for i in range(0, n - 1, 2)
        )
    )

    valid_rhyme = (syl_pairs / max(1, tot) >= 0.5) or adj_valid
    rich_rhyme = (rich_pairs / max(1, tot) >= 0.5) or adj_rich
    all_rhyme = tot > 0 and syl_pairs == tot
    all_rich_rhyme = tot > 0 and rich_pairs == tot
    return {
        "has_potto": has_potto,
        "valid_rhyme": valid_rhyme,
        "rich_rhyme": rich_rhyme,
        "all_rhyme": all_rhyme,
        "all_rich_rhyme": all_rich_rhyme,
        "has_poor_rhyme": not valid_rhyme,
    }


def check_potto_and_poor_rhyme(rhyme_words: list[str]) -> tuple[bool, bool]:
    """Return ``(has_potto, has_poor_rhyme)`` within a stanza."""
    if len(rhyme_words) < 2:
        return False, False
    q = check_rhyme_quality(rhyme_words)
    return q["has_potto"], q["has_poor_rhyme"]


def check_potto(rhyme_words: list[str]) -> bool:
    """Return whether the rhyming words contain a potto."""
    potto, _ = check_potto_and_poor_rhyme(rhyme_words)
    return potto


def normalize_meter_name(raw_neurria: str | None) -> str | None:
    """Map a BDB/header ``neurria`` string to a canonical key in ``METER_PATTERNS``."""
    if not raw_neurria:
        return None
    s = raw_neurria.lower().strip()
    if s in METER_PATTERNS:
        return s
    # Family names first (e.g. "Kopla txikia", "Hamalauko handia"). The explicit
    # kopla rule below must be whole-word: "hamaLAUKO handia" contains "lauko handi".
    for hg_name, ip_name, n_lines in _METER_FAMILIES:
        if hg_name in s or (n_lines >= 8 and ip_name in s):
            if "handi" in s:
                return f"{hg_name}_handia"
            if "txiki" in s:
                return f"{hg_name}_txikia"
            if n_lines >= 8 and "berdin" in s and ("8 silab" in s or "16 silab" in s):
                return f"{hg_name}_berdina"
    if re.search(r"\blauko\s+handi", s) or "bi puntuko handi" in s:
        return "kopla_handia"
    if re.search(r"\blauko\s+txiki", s) or "bi puntuko txiki" in s:
        return "kopla_txikia"
    return None


def infer_meter(lines: list[str], min_line_ratio: float = 0.75) -> str | None:
    """Infer canonical meter key from line count and calibrated ``syllable_range``.

    Returns ``None`` if no known meter matches at least ``min_line_ratio`` of
    the lines (preventing mislabeling irregular or non-standard stanzas).
    """
    clean = [ln.strip() for ln in lines if ln.strip()]
    n = len(clean)
    best_meter = None
    best_score = -1.0
    for name, pattern in METER_PATTERNS.items():
        if len(pattern) != n:
            continue
        exact = sum(syllable_distance(ln, t) == 0 for ln, t in zip(clean, pattern))
        ratio = exact / n
        if ratio >= min_line_ratio and ratio > best_score:
            best_score = ratio
            best_meter = name
    return best_meter


def evaluate_stanza(lines: list[str], preserve_empty: bool = False) -> dict:
    """Evaluate a stanza: syllable counts/ranges, rhymes, potto, and inferred meter."""
    syllables = [count_syllables(ln) for ln in lines]
    ranges = [syllable_range(ln) for ln in lines]
    rhymes = extract_rhyme_words(lines, even_only=True, preserve_empty=preserve_empty)
    q = check_rhyme_quality(rhymes) if len(rhymes) >= 2 else {
        "has_potto": False, "valid_rhyme": False,
        "rich_rhyme": False, "all_rhyme": False, "all_rich_rhyme": False,
        "has_poor_rhyme": True,
    }
    return {
        "lines": len(lines),
        "syllables": syllables,
        "syllable_ranges": ranges,
        "rhyme_words": rhymes,
        "has_potto": q["has_potto"],
        "valid_rhyme": q["valid_rhyme"],
        "rich_rhyme": q["rich_rhyme"],
        "all_rhyme": q["all_rhyme"],
        "all_rich_rhyme": q["all_rich_rhyme"],
        "has_poor_rhyme": q["has_poor_rhyme"],
        "inferred_meter": infer_meter(lines),
    }


def classify_stanza_quality(lines: list[str],
                            meter_key: str | None = None) -> dict:
    """Classify a single stanza into quality tier ``'1'`` (high), ``'2'`` (standard), or ``'3'`` (flawed).

    Evaluated per stanza (not per full document) using deterministic Basque
    bertsolaritza technical criteria:
      - ``'3'`` (flawed): exact potto, poor rhyme, or broken meter (<75% exact lines).
      - ``'1'`` (high): known meter, 100% exact syllables, >=75% cesura ``5+5``
        on 10-syllable lines, ``all_rhyme`` + ``rich_rhyme``, no literal or
        morphological potto, non-suffixal rhyme, and low intra-stanza repetition.
      - ``'2'`` (standard): valid stanza that does not meet every tier-1 criterion.
    """
    clean = [ln.strip() for ln in lines if ln.strip()]
    ev = evaluate_stanza(clean)
    meter = (meter_key if (meter_key in METER_PATTERNS
                           and len(clean) == len(METER_PATTERNS[meter_key]))
             else ev["inferred_meter"])

    exact_ratio = 0.0
    cesura_ratio = 1.0
    if meter is not None:
        pattern = METER_PATTERNS[meter]
        exact = sum(syllable_distance(ln, t) == 0 for ln, t in zip(clean, pattern))
        exact_ratio = exact / len(pattern)
        ten_lines = [ln for ln, t in zip(clean, pattern) if t == 10]
        if ten_lines:
            cesura_ratio = sum(has_cesura(ln, 5, 10) for ln in ten_lines) / len(ten_lines)

    rhymes = ev["rhyme_words"]
    morph_potto = check_morphological_potto(rhymes)
    suffixal = is_suffixal_rhyme(rhymes)
    rep_ratio = stanza_repetition_ratio(clean)

    reasons: list[str] = []
    if ev["has_potto"]:
        reasons.append("potto")
    if ev["has_poor_rhyme"]:
        reasons.append("poor_rhyme")
    if meter is None:
        reasons.append("unknown_meter")
    elif exact_ratio < 0.75:
        reasons.append("broken_meter")

    if ev["has_potto"] or ev["has_poor_rhyme"] or (meter is not None and exact_ratio < 0.75):
        tier = "3"
    else:
        if meter is None or exact_ratio < 1.0:
            reasons.append("non_exact_syllables")
        if cesura_ratio < 0.75:
            reasons.append("weak_cesura")
        if not ev["all_rhyme"]:
            reasons.append("partial_rhyme")
        if not ev["rich_rhyme"]:
            reasons.append("simple_rhyme")
        if morph_potto:
            reasons.append("morph_potto")
        if suffixal:
            reasons.append("suffixal_rhyme")
        if rep_ratio > 0.15:
            reasons.append("high_repetition")

        tier = "1" if not reasons else "2"

    return {
        "tier": tier,
        "meter": meter,
        "exact_ratio": round(exact_ratio, 4),
        "cesura_ratio": round(cesura_ratio, 4),
        "morph_potto": morph_potto,
        "suffixal_rhyme": suffixal,
        "repetition_ratio": round(rep_ratio, 4),
        "reasons": reasons,
        "eval": ev,
    }


def score_bertso(bertso: dict) -> int:
    """Assign a quality score by evaluating the bertso stanza by stanza."""
    score = 0
    if str(bertso.get("quality_tier")) == "1" or bertso.get("is_anthology"):
        score += 50

    testua = bertso.get("testua", "")
    if not testua:
        return score

    stanzas = split_stanzas(testua)
    any_potto = False
    any_poor = False
    for st in stanzas:
        if len(st) < 4:
            continue
        ev = evaluate_stanza(st)
        any_potto = any_potto or ev["has_potto"]
        any_poor = any_poor or ev["has_poor_rhyme"]

    if any_potto:
        score -= 100
    if any_poor:
        score -= 50
    return score


def _word_tokens(text: str) -> list[str]:
    return re.findall(r"[a-zñáéíóúü]+", text.lower())


def compute_diversity_metrics(texts: list[str],
                              rhyme_lists: list[list[str]] | None = None
                              ) -> dict[str, float]:
    """Corpus-level lexical & rhyme diversity metrics across generated stanzas.

    Detects mode collapse (e.g., *Language Models are Lazy Poets*):
      - ``distinct_1`` / ``distinct_2`` / ``distinct_3``: unique n-grams / total n-grams.
      - ``unique_rhyme_ratio``: unique rhyme words / total rhyme word slots.
      - ``unique_stanza_ratio``: unique normalized stanzas / total stanzas.
      - ``mean_pairwise_jaccard``: average token-set Jaccard overlap across pairs
        (0 = completely distinct vocabulary per stanza, 1 = identical copies).
    """
    all_unigrams: list[str] = []
    all_bigrams: list[tuple[str, str]] = []
    all_trigrams: list[tuple[str, str, str]] = []
    token_sets: list[set[str]] = []
    norm_stanzas: list[str] = []

    for txt in texts:
        toks = _word_tokens(txt)
        all_unigrams.extend(toks)
        all_bigrams.extend(zip(toks, toks[1:]))
        all_trigrams.extend(zip(toks, toks[1:], toks[2:]))
        token_sets.append(set(toks))
        norm_stanzas.append(" ".join(toks))

    d1 = len(set(all_unigrams)) / len(all_unigrams) if all_unigrams else 0.0
    d2 = len(set(all_bigrams)) / len(all_bigrams) if all_bigrams else 0.0
    d3 = len(set(all_trigrams)) / len(all_trigrams) if all_trigrams else 0.0
    uniq_stanza = len(set(norm_stanzas)) / len(norm_stanzas) if norm_stanzas else 0.0

    rhyme_words: list[str] = []
    if rhyme_lists is not None:
        for rl in rhyme_lists:
            rhyme_words.extend(w.lower() for w in rl if w)
    uniq_rhyme = len(set(rhyme_words)) / len(rhyme_words) if rhyme_words else 0.0

    # Pairwise Jaccard overlap (capped at first 200 stanzas for O(1) cost)
    capped = token_sets[:200]
    jacc_sum = 0.0
    pairs = 0
    for i in range(len(capped)):
        si = capped[i]
        for j in range(i + 1, len(capped)):
            sj = capped[j]
            union = len(si | sj)
            jacc_sum += (len(si & sj) / union) if union else 0.0
            pairs += 1
    mean_jacc = jacc_sum / pairs if pairs else 0.0

    return {
        "distinct_1": round(d1, 4),
        "distinct_2": round(d2, 4),
        "distinct_3": round(d3, 4),
        "unique_rhyme_ratio": round(uniq_rhyme, 4),
        "unique_stanza_ratio": round(uniq_stanza, 4),
        "mean_pairwise_jaccard": round(mean_jacc, 4),
    }


def aggregate_bertso_results(records: list[dict]) -> dict:
    """Aggregate formal validity, prosody, and diversity over evaluated stanzas.

    Each record must contain ``meter``, ``text``, ``reward``, ``exact_syllables``,
    ``total_lines``, ``is_valid_bertso``, ``valid_rhyme``, ``rich_rhyme``,
    ``has_potto``, and optionally ``rhyme_words``, ``elapsed_s``, ``state_clones``.
    """
    n = len(records)
    if n == 0:
        return {"n": 0}

    def _agg_slice(items: list[dict]) -> dict:
        k = len(items)
        tot_lines = sum(int(r.get("total_lines", 0)) for r in items)
        exact_lines = sum(int(r.get("exact_syllables", 0)) for r in items)
        out = {
            "n": k,
            "valid_bertso_rate": round(sum(1 for r in items if r.get("is_valid_bertso")) / k, 4),
            "strict_valid_bertso_rate": round(sum(1 for r in items if r.get("is_strict_valid_bertso")) / k, 4),
            "line_syllable_acc": round(exact_lines / max(1, tot_lines), 4),
            "valid_rhyme_rate": round(sum(1 for r in items if r.get("valid_rhyme")) / k, 4),
            "all_rhyme_rate": round(sum(1 for r in items if r.get("all_rhyme")) / k, 4),
            "rich_rhyme_rate": round(sum(1 for r in items if r.get("rich_rhyme")) / k, 4),
            "potto_rate": round(sum(1 for r in items if r.get("has_potto")) / k, 4),
            "mean_reward": round(sum(float(r.get("reward", 0.0)) for r in items) / k, 4),
        }
        if any("cesura_acc" in r for r in items):
            out["mean_cesura_acc"] = round(
                sum(float(r.get("cesura_acc", 0.0)) for r in items) / k, 4)
        if any("morph_potto" in r for r in items):
            out["morph_potto_rate"] = round(
                sum(1 for r in items if r.get("morph_potto")) / k, 4)
        if any("suffixal_rhyme" in r for r in items):
            out["suffixal_rhyme_rate"] = round(
                sum(1 for r in items if r.get("suffixal_rhyme")) / k, 4)
        if any("repetition_ratio" in r for r in items):
            out["mean_repetition_ratio"] = round(
                sum(float(r.get("repetition_ratio", 0.0)) for r in items) / k, 4)
        if any("elapsed_s" in r for r in items):
            out["mean_latency_s"] = round(
                sum(float(r.get("elapsed_s", 0.0)) for r in items) / k, 4)
        if any("state_clones" in r for r in items):
            out["mean_state_clones"] = round(
                sum(int(r.get("state_clones", 0)) for r in items) / k, 2)
        return out

    overall = _agg_slice(records)
    by_meter: dict[str, list[dict]] = {}
    for r in records:
        by_meter.setdefault(str(r.get("meter", "unknown")), []).append(r)

    texts = [str(r.get("text", "")) for r in records]
    rhymes = [list(r.get("rhyme_words", [])) for r in records]
    overall["diversity"] = compute_diversity_metrics(texts, rhymes)
    overall["per_meter"] = {m: _agg_slice(rs) for m, rs in sorted(by_meter.items())}
    return overall
