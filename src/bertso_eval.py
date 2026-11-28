"""Deterministic bertso evaluation engine (syllable meter, rhyme, and potto).

Follows standard bertsolaritza phonetic conventions (Agirrezabal / Bertsozale):
  - Syllable counting with Basque diphthongs (ai, ei, oi, ui, au, eu) and
    inter-word synalepha (vowel + optional 'h' + vowel).
  - Stanza-by-stanza (bertso) evaluation without mixing separate stanzas.
  - Valid phonetic equivalences in rhyme: stops p/b, t/d, k/g and sibilants
    tx/ts/tz/s/z/x (not poor rhyme; poor rhyme = matching only on the final
    vowel without sharing a 2-vowel phonetic core).
  - Potto = exact repetition of the same rhyme word within the same bertso.
"""
from __future__ import annotations

import re

__all__ = [
    "count_syllables",
    "split_stanzas",
    "normalize_rhyme_phonetics",
    "rhyme_tail",
    "extract_rhyme_words",
    "check_potto_and_poor_rhyme",
    "check_potto",
    "evaluate_stanza",
    "score_bertso",
]

_VOWELS = set("aeiouáéíóúü")
_YEAR_RE = re.compile(r"^\d{4}$")


def _strip_accents(s: str) -> str:
    return (s.replace("á", "a").replace("é", "e").replace("í", "i")
            .replace("ó", "o").replace("ú", "u").replace("ü", "u"))


def count_syllables(line: str) -> int:
    """Count syllables in a Basque verse line (diphthongs + synalepha)."""
    line_lower = _strip_accents(line.lower().strip())
    if not line_lower:
        return 0
    vowels = re.findall(r"[aeiou]", line_lower)
    base_count = len(vowels)
    if base_count == 0:
        return 0
    diphthongs = len(re.findall(r"ai|ei|oi|ui|au|eu", line_lower))
    # Synalepha between a simple final vowel (not second element of a diphthong) and an initial vowel
    synalephas = len(re.findall(
        r"(?<!ai)(?<!ei)(?<!oi)(?<!ui)(?<!au)(?<!eu)(?<=[aeiou])\s+h?[aeiou]",
        line_lower,
    ))
    return max(1, base_count - diphthongs - synalephas)


def split_stanzas(bertso_text: str) -> list[list[str]]:
    """Split text into stanzas (bertsos) separated by blank lines."""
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
    """Normalize valid Basque rhyme phonetic equivalences (PTK/BDG and sibilants)."""
    w = _strip_accents(word.lower())
    w = re.sub(r"[^a-zñ]", "", w)
    w = w.replace("b", "p").replace("d", "t").replace("g", "k")
    for sib in ("tx", "ts", "tz", "s", "z", "x"):
        w = w.replace(sib, "S")
    w = w.replace("h", "")
    return w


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
                        even_only: bool = True) -> list[str]:
    """Extract line-final words (even lines / puntuak by default)."""
    if isinstance(bertso_text, str):
        lines = [ln.strip() for ln in bertso_text.strip().split("\n")
                 if ln.strip() and not _YEAR_RE.match(ln.strip())]
    else:
        lines = [ln.strip() for ln in bertso_text if ln.strip()]

    # If the first line is a standalone bertsolari name (single word without
    # punctuation in a bertsoaldi), skip it to preserve even/odd line parity.
    if len(lines) >= 5 and len(lines[0].split()) == 1 and lines[0][0].isupper():
        if not any(ch in lines[0] for ch in ",.;:!?"):
            lines = lines[1:]

    words: list[str] = []
    for i, line in enumerate(lines):
        if even_only and (i + 1) % 2 != 0:
            continue
        w = _last_word(line)
        if w:
            words.append(w)
    return words


def check_potto_and_poor_rhyme(rhyme_words: list[str]) -> tuple[bool, bool]:
    """Detect potto and poor rhyme (errima pobrea) within a bertso.

    - ``has_potto``: exact same word repeated in rhyme position.
    - ``has_poor_rhyme``: majority of pairs do NOT share a 2-vowel phonetic
      tail (e.g., matching only the final vowel or not rhyming). Phonetic
      equivalences p/b, t/d, k/g, and sibilants are accepted as valid rhymes,
      not poor rhyme.
    """
    if len(rhyme_words) < 2:
        return False, False

    has_potto = len(rhyme_words) != len(set(rhyme_words))

    tails2 = [rhyme_tail(w, n_vowels=2) for w in rhyme_words]
    total_pairs = 0
    matching_pairs = 0
    for i in range(len(tails2)):
        for j in range(i + 1, len(tails2)):
            total_pairs += 1
            if tails2[i] == tails2[j]:
                matching_pairs += 1

    # If fewer than half of the pairs share a 2-vowel phonetic core, rhyme is poor or broken.
    has_poor_rhyme = (matching_pairs / max(1, total_pairs)) < 0.5
    return has_potto, has_poor_rhyme


def check_potto(rhyme_words: list[str]) -> bool:
    """Compatibility wrapper returning only whether a potto is present."""
    potto, _ = check_potto_and_poor_rhyme(rhyme_words)
    return potto


def evaluate_stanza(lines: list[str]) -> dict:
    """Evaluate a stanza (bertso): syllables per line, rhymes, potto, and poor rhyme."""
    syllables = [count_syllables(ln) for ln in lines]
    rhymes = extract_rhyme_words(lines, even_only=True)
    has_potto, has_poor = check_potto_and_poor_rhyme(rhymes)
    return {
        "lines": len(lines),
        "syllables": syllables,
        "rhyme_words": rhymes,
        "has_potto": has_potto,
        "has_poor_rhyme": has_poor,
    }


def score_bertso(bertso: dict) -> int:
    """Assign a quality score by evaluating stanza by stanza."""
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
