"""Line-level guided decoding via O(1) state cloning and calibrated RLVR reward.

Combines three properties of RETNET-EUS:
  1. Compact O(1) recurrent state (~2.4 MB at 85M, independent of length):
     cloning state at each ``\\n`` enables fast line-by-line search with early
     abandon when partial syllable counts exceed the meter target.
  2. Aligned Chain-of-Rhyme ``[OINAK]`` planning: when ``oinak`` are not
     supplied manually, the model generates ``[OINAK: w1, w2, ...]\\n[BERTSOA]\\n``
     first and the decoder enforces those planned rhymes during verse generation.
  3. Calibrated Basque prosody verifier (:mod:`src.bertso_eval`): optional
     synalepha ``syllable_range``, 2-tier phonetic rhyme, and strict potto ban.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Iterable
import zlib

import torch
import torch.nn.functional as F

from src.bertso_eval import (
    METER_DISPLAY,
    METER_PATTERNS,
    check_morphological_potto,
    check_rhyme_quality,
    evaluate_stanza,
    has_cesura,
    is_suffixal_rhyme,
    rhyme_tail,
    stanza_repetition_ratio,
    syllable_distance,
    syllable_range,
    syllable_rhyme_tail,
)
from src.model import RetNetModel

__all__ = [
    "METER_PATTERNS",
    "RhymeLexicon",
    "build_bertso_prompt",
    "parse_oinak_from_text",
    "compute_bertso_reward",
    "generate_guided_bertso",
]

_OINAK_RE = re.compile(r"\[OINAK:\s*([^\]]+)\]")
_STRICT_DIPH_END = ("ai", "ei", "oi", "ui", "au", "eu")


def _strip_accents(s: str) -> str:
    return (s.replace("á", "a").replace("é", "e").replace("í", "i")
            .replace("ó", "o").replace("ú", "u").replace("ü", "u"))


def _prefix_allows_synalepha(prefix: str) -> bool:
    """True iff ``prefix + ' ' + word`` triggers an inter-word synalepha when ``word`` starts with ``h?[aeiou]``."""
    p = _strip_accents(prefix.lower().rstrip())
    if not p or p[-1] not in "aeiou":
        return False
    return not p.endswith(_STRICT_DIPH_END)


def _word_starts_vowel_h(word: str) -> bool:
    w = _strip_accents(word.lower())
    if not w:
        return False
    if w[0] in "aeiou":
        return True
    return len(w) >= 2 and w[0] == "h" and w[1] in "aeiou"


@dataclass(frozen=True)
class _RhymeEntry:
    word: str
    raw_bytes: bytes
    syl_lo: int
    syl_hi: int
    starts_vowel_h: bool
    syl_tail: str
    rich_tail: str
    freq: int


class _ByteTrieNode:
    __slots__ = ("children", "is_end")

    def __init__(self) -> None:
        self.children: dict[int, _ByteTrieNode] = {}
        self.is_end: bool = False


class RhymeLexicon:
    """Train-only Basque rhyme vocabulary indexed by phonetic tail for O(1) constrained decoding.

    Builds compact byte-level tries on the fly filtered by exact remaining
    syllable count, phonetic rhyme tail (syllable + rich 2-vowel), and zero-potto
    exclusion set. Never requires shipping copyrighted verse corpora.
    """

    def __init__(self, entries: list[_RhymeEntry]) -> None:
        self._by_syl_tail: dict[str, list[_RhymeEntry]] = {}
        self._by_rich_tail: dict[str, list[_RhymeEntry]] = {}
        self._by_word: dict[str, _RhymeEntry] = {}
        for e in sorted(entries, key=lambda x: (-x.freq, x.word)):
            self._by_word[e.word] = e
            self._by_syl_tail.setdefault(e.syl_tail, []).append(e)
            if len(e.rich_tail) >= 2:
                self._by_rich_tail.setdefault(e.rich_tail, []).append(e)

    @classmethod
    def from_words(cls, words: Iterable[str] | dict[str, int]) -> "RhymeLexicon":
        """Build a lexicon from an iterable of words or a ``{word: freq}`` mapping."""
        counts = Counter(words) if not isinstance(words, dict) else Counter(words)
        entries: list[_RhymeEntry] = []
        for raw_w, freq in counts.items():
            w = re.sub(r"[^\wñÑ]", "", str(raw_w).strip()).lower()
            if len(w) < 2 or not w.isalpha():
                continue
            st = syllable_rhyme_tail(w)
            if len(st) < 2:
                continue
            lo, hi = syllable_range(w)
            if hi <= 0:
                continue
            entries.append(_RhymeEntry(
                word=w,
                raw_bytes=w.encode("utf-8"),
                syl_lo=lo,
                syl_hi=hi,
                starts_vowel_h=_word_starts_vowel_h(w),
                syl_tail=st,
                rich_tail=rhyme_tail(w, 2),
                freq=int(freq),
            ))
        return cls(entries)

    @classmethod
    def from_manifest(
        cls,
        manifest_path: str | Path = "data/bertsos_manifest.jsonl",
        min_freq: int = 3,
        train_only: bool = True,
    ) -> "RhymeLexicon":
        """Extract rhyme words from ``bertsos_manifest.jsonl`` (train split only by default)."""
        counts: Counter[str] = Counter()
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if train_only:
                    bid = str(rec.get("id", rec.get("start_byte", "")))
                    if (zlib.crc32(bid.encode("utf-8")) % 10) == 0:
                        continue
                for w in rec.get("oinak", []):
                    # Strip only edge punctuation so hyphenated compounds aren't fused
                    w_clean = str(w).strip().strip(".,;:!?\"'()[]«»…").lower()
                    if len(w_clean) >= 2 and w_clean.isalpha():
                        counts[w_clean] += 1
        filtered = {w: c for w, c in counts.items() if c >= min_freq}
        return cls.from_words(filtered)

    def __len__(self) -> int:
        return len(self._by_word)

    def count_tail(self, syl_tail: str) -> int:
        return len(self._by_syl_tail.get(syl_tail, ()))

    def _matching_entries(
        self,
        bucket: list[_RhymeEntry],
        pre_lo: int,
        pre_hi: int,
        allow_syn: bool,
        target_syl: int,
        excluded: set[str],
        max_words: int,
    ) -> list[_RhymeEntry]:
        out: list[_RhymeEntry] = []
        for e in bucket:
            if e.word in excluded:
                continue
            syn = 1 if (allow_syn and e.starts_vowel_h) else 0
            lo = max(1, pre_lo + e.syl_lo - syn)
            hi = pre_hi + e.syl_hi
            if lo <= target_syl <= hi:
                out.append(e)
                if len(out) >= max_words:
                    break
        return out

    def build_trie(
        self,
        prefix: str,
        target_syl: int,
        syl_tail: str,
        rich_tail: str | None = None,
        excluded: set[str] | None = None,
        preferred: list[str] | None = None,
        max_words: int = 400,
        min_rich_words: int = 12,
    ) -> _ByteTrieNode | None:
        """Build a byte trie of rhyme words that complete ``prefix`` with exact ``target_syl``."""
        excl = excluded or set()
        pre_lo, pre_hi = syllable_range(prefix)
        allow_syn = _prefix_allows_synalepha(prefix)

        chosen: list[_RhymeEntry] = []
        if rich_tail and len(rich_tail) >= 2:
            rich_bucket = self._by_rich_tail.get(rich_tail, [])
            rich_matches = self._matching_entries(
                rich_bucket, pre_lo, pre_hi, allow_syn, target_syl, excl, max_words)
            # Only restrict to rich_tail when there are enough options to stay fluent
            if len(rich_matches) >= min_rich_words:
                chosen = rich_matches
        if not chosen:
            syl_bucket = self._by_syl_tail.get(syl_tail, [])
            chosen = self._matching_entries(
                syl_bucket, pre_lo, pre_hi, allow_syn, target_syl, excl, max_words)

        seen_w = {e.word for e in chosen}
        if preferred:
            for pw in preferred:
                w = re.sub(r"[^\wñÑ]", "", pw.strip()).lower()
                if not w or w in excl or w in seen_w or not w.isalpha():
                    continue
                if syllable_rhyme_tail(w) != syl_tail:
                    continue
                w_lo, w_hi = syllable_range(w)
                syn = 1 if (allow_syn and _word_starts_vowel_h(w)) else 0
                if max(1, pre_lo + w_lo - syn) <= target_syl <= pre_hi + w_hi:
                    chosen.append(_RhymeEntry(
                        word=w, raw_bytes=w.encode("utf-8"),
                        syl_lo=w_lo, syl_hi=w_hi,
                        starts_vowel_h=_word_starts_vowel_h(w),
                        syl_tail=syl_tail, rich_tail=rhyme_tail(w, 2), freq=1,
                    ))
                    seen_w.add(w)

        if not chosen:
            return None
        root = _ByteTrieNode()
        for e in chosen:
            node = root
            for b in e.raw_bytes:
                nxt = node.children.get(b)
                if nxt is None:
                    nxt = _ByteTrieNode()
                    node.children[b] = nxt
                node = nxt
            node.is_end = True
        return root


def build_bertso_prompt(
    meter: str = "zortziko_handia",
    gaia: str | None = None,
    egilea: str | None = None,
    oinak: list[str] | None = None,
    tier: str = "1",
    include_bertsoa_tag: bool = False,
    num_lines: int | None = None,
) -> str:
    """Build canonical control header aligned with ``pack_bertsos.py``.

    Conditioned on both meter (``[NEURRIA]``) and explicit stanza length
    (``[LERROAK: N]``).

    - If ``oinak`` is provided (or ``include_bertsoa_tag=True``), appends
      ``[OINAK: ...]`` (if given) and closes with ``[BERTSOA]\\n``.
    - Otherwise stops right before ``[OINAK:`` so the model generates its own
      ``[OINAK: ...]\\n[BERTSOA]\\n`` Chain-of-Rhyme prefix.
    """
    lines = [f"[KALITATEA: {tier}]"]
    if egilea:
        lines.append(f"[EGILEA: {egilea}]")
    lines.append(f"[NEURRIA: {METER_DISPLAY.get(meter, meter)}]")
    n_lines = num_lines if num_lines is not None else len(METER_PATTERNS.get(meter, ()))
    if n_lines > 0:
        lines.append(f"[LERROAK: {n_lines}]")
    if gaia:
        lines.append(f"[GAIA: {gaia}]")
    if oinak:
        lines.append(f"[OINAK: {', '.join(oinak)}]")
        lines.append("[BERTSOA]")
    elif include_bertsoa_tag:
        lines.append("[BERTSOA]")
    return "\n".join(lines) + "\n"


def parse_oinak_from_text(text: str) -> list[str]:
    """Extract planned rhyme words from a ``[OINAK: w1, w2, ...]`` header line."""
    m = _OINAK_RE.search(text)
    if not m:
        return []
    words = []
    for raw in m.group(1).split(","):
        w = re.sub(r"[^\wñÑ]", "", raw.strip()).lower()
        if w:
            words.append(w)
    return words


def _last_clean_word(line: str) -> str:
    toks = line.strip().split()
    if not toks:
        return ""
    return re.sub(r"[^\wñÑ]", "", toks[-1]).lower()


def compute_bertso_reward(text: str, meter: str = "zortziko_handia",
                          oinak: list[str] | None = None) -> dict:
    """Calibrated deterministic reward (RLVR / RFT / GRPO) for a generated bertso.

    Preserves empty line positions so that missing lines never shift odd/even
    rhyme parity. Also parses ``[OINAK: ...]`` automatically if present before
    ``[BERTSOA]``.
    """
    pattern = METER_PATTERNS.get(meter, METER_PATTERNS["zortziko_handia"])
    planned_oinak = list(oinak) if oinak else parse_oinak_from_text(text)

    body = text.split("<|endoftext|>")[0]
    if "[BERTSOA]" in body:
        body = body.split("[BERTSOA]", 1)[1]
    # Strip only leading/trailing newlines, preserving internal empty lines
    raw_lines = [ln.strip() for ln in body.strip("\r\n").split("\n")]
    if not raw_lines or all(not ln for ln in raw_lines):
        return {
            "reward": -5.0, "exact_syllables": 0, "total_lines": len(pattern),
            "has_potto": False, "morph_potto": False, "valid_rhyme": False,
            "all_rhyme": False, "rich_rhyme": False, "suffixal_rhyme": False,
            "has_poor_rhyme": True, "cesura_acc": 0.0, "repetition_ratio": 0.0,
            "is_valid_bertso": False, "is_strict_valid_bertso": False, "eval": None,
        }

    lines = raw_lines[:len(pattern)]
    ev = evaluate_stanza(lines, preserve_empty=True)

    exact_syl = 0
    syl_reward = 0.0
    empty_lines = 0
    ten_total = 0
    cesura_hits = 0
    for ln, target in zip(lines, pattern):
        if target == 10:
            ten_total += 1
        if not ln:
            empty_lines += 1
            syl_reward -= 1.0
            continue
        diff = syllable_distance(ln, target)
        if diff == 0:
            exact_syl += 1
            syl_reward += 1.0
        else:
            syl_reward += max(-0.5, 0.5 - 0.25 * diff)
        if target == 10 and has_cesura(ln, 5, 10):
            cesura_hits += 1

    cesura_acc = (cesura_hits / ten_total) if ten_total > 0 else 1.0
    cesura_reward = 0.25 * cesura_hits

    missing = max(0, len(pattern) - len(lines))
    line_reward = 0.5 if (missing == 0 and empty_lines == 0) else -0.5 * (missing + empty_lines)

    # Two-tier rhyme + potto (literal & morphological) + lexical vs suffixal rhyme
    rhyme_reward = 0.0
    expected_rhymes = len(pattern) // 2
    morph_potto = check_morphological_potto(ev["rhyme_words"])
    suffixal_rhyme = is_suffixal_rhyme(ev["rhyme_words"])
    if len(ev["rhyme_words"]) >= 2:
        if ev["valid_rhyme"]:
            rhyme_reward += 1.5
            if ev["rich_rhyme"]:
                rhyme_reward += 1.0
            if suffixal_rhyme:
                rhyme_reward -= 0.75
        else:
            rhyme_reward -= 1.0
        if ev["has_potto"]:
            rhyme_reward -= 2.5
        elif morph_potto:
            rhyme_reward -= 1.5
        else:
            rhyme_reward += 1.0
    else:
        rhyme_reward -= 1.5

    repetition_ratio = stanza_repetition_ratio(lines)
    rep_pen = -0.5 if repetition_ratio > 0.25 else 0.0

    oinak_bonus = 0.0
    if planned_oinak:
        for got_w, target_w in zip(ev["rhyme_words"], planned_oinak):
            if got_w == target_w.lower():
                oinak_bonus += 0.5

    utf8_pen = -2.0 if "\ufffd" in body else 0.0
    total = (syl_reward + line_reward + rhyme_reward + cesura_reward
             + oinak_bonus + rep_pen + utf8_pen)

    is_valid = (
        missing == 0
        and empty_lines == 0
        and "\ufffd" not in body
        and len(ev["rhyme_words"]) >= expected_rhymes
        and exact_syl >= max(1, len(pattern) - 1)
        and ev["valid_rhyme"]
        and not ev["has_potto"]
    )
    is_strict_valid = (
        is_valid
        and exact_syl == len(pattern)
        and ev["all_rhyme"]
    )
    return {
        "reward": float(total),
        "exact_syllables": exact_syl,
        "total_lines": len(pattern),
        "has_potto": ev["has_potto"],
        "morph_potto": morph_potto,
        "valid_rhyme": ev["valid_rhyme"],
        "all_rhyme": ev["all_rhyme"],
        "rich_rhyme": ev["rich_rhyme"],
        "suffixal_rhyme": suffixal_rhyme,
        "has_poor_rhyme": ev["has_poor_rhyme"],
        "cesura_acc": round(cesura_acc, 4),
        "repetition_ratio": round(repetition_ratio, 4),
        "is_valid_bertso": is_valid,
        "is_strict_valid_bertso": is_strict_valid,
        "planned_oinak": planned_oinak,
        "eval": ev,
    }


def _sample_next_byte(logits_1d: torch.Tensor, temperature: float,
                      top_p: float, gen: torch.Generator) -> tuple[int, float]:
    """Return ``(byte_id, log_prob)`` from fp32 logits ``[256]``."""
    log_probs = F.log_softmax(logits_1d, dim=-1)
    if temperature <= 0.0:
        nxt = int(torch.argmax(logits_1d).item())
        return nxt, float(log_probs[nxt].item())
    probs = F.softmax(logits_1d / temperature, dim=-1)
    if 0.0 < top_p < 1.0:
        sp, sidx = torch.sort(probs, descending=True)
        cum = torch.cumsum(sp, dim=-1)
        sp = sp.masked_fill((cum - sp) > top_p, 0.0)
        sp = sp / sp.sum().clamp_min(1e-12)
        pick = int(torch.multinomial(sp, 1, generator=gen).item())
        nxt = int(sidx[pick].item())
    else:
        nxt = int(torch.multinomial(probs, 1, generator=gen).item())
    return nxt, float(log_probs[nxt].item())


def _feed_bytes(model: RetNetModel, data: bytes, states: list[torch.Tensor],
                start_pos: int, device: torch.device
                ) -> tuple[torch.Tensor, list[torch.Tensor], int]:
    """Feed a byte sequence through ``step_recurrent`` in O(1) memory."""
    logits = None
    pos = start_pos
    for b in data:
        bt = torch.tensor([[b]], dtype=torch.uint8, device=device)
        logits, states = model.step_recurrent(bt, states, pos)
        pos += 1
    assert logits is not None
    return logits, states, pos


def _sample_next_byte_batch(
    sample_rows: torch.Tensor,
    temperature: float,
    top_p: float,
    gen: torch.Generator,
    score_rows: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorised :func:`_sample_next_byte` over a ``[K, 256]`` fp32 batch.

    Samples from ``sample_rows`` (which may carry trie/constraint masks) while
    returning log-probabilities under the *unmasked* ``score_rows`` (defaults to
    ``sample_rows``) so fluency ranking between free and constrained candidates
    remains unbiased.
    """
    log_probs = F.log_softmax(score_rows if score_rows is not None else sample_rows, dim=-1)
    if temperature <= 0.0:
        nxt = sample_rows.argmax(dim=-1)
        return nxt, log_probs.gather(-1, nxt.unsqueeze(-1)).squeeze(-1)
    probs = F.softmax(sample_rows / temperature, dim=-1)
    if 0.0 < top_p < 1.0:
        sp, sidx = torch.sort(probs, descending=True, dim=-1)
        cum = torch.cumsum(sp, dim=-1)
        sp = sp.masked_fill((cum - sp) > top_p, 0.0)
        sp = sp / sp.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        pick = torch.multinomial(sp, 1, generator=gen)          # [K,1]
        nxt = sidx.gather(-1, pick).squeeze(-1)
    else:
        nxt = torch.multinomial(probs, 1, generator=gen).squeeze(-1)
    return nxt, log_probs.gather(-1, nxt.unsqueeze(-1)).squeeze(-1)


def _dominant_rhyme_tails(words: list[str]) -> tuple[str | None, str | None]:
    """Return ``(dominant_syl_tail, dominant_rich_tail)`` from a list of planned rhyme words."""
    syl_counts: Counter[str] = Counter()
    rich_counts: Counter[str] = Counter()
    for w in words:
        st = syllable_rhyme_tail(w)
        if len(st) >= 2:
            syl_counts[st] += 1
            rt = rhyme_tail(w, 2)
            if len(rt) >= 2:
                rich_counts[(st, rt)] += 1
    if not syl_counts:
        return None, None
    dom_syl = syl_counts.most_common(1)[0][0]
    rich_for_dom = [(rt, c) for (st, rt), c in rich_counts.items() if st == dom_syl]
    dom_rich = max(rich_for_dom, key=lambda x: x[1])[0] if rich_for_dom else None
    return dom_syl, dom_rich


def _sample_oinak_prefix(
    model: RetNetModel,
    states: list[torch.Tensor],
    logits: torch.Tensor,
    cur_pos: int,
    k: int,
    expected_rhymes: int,
    temperature: float,
    top_p: float,
    seed: int,
    device: torch.device,
    rhyme_lexicon: RhymeLexicon | None = None,
    max_prefix_bytes: int = 96,
) -> tuple[list[str], str, list[torch.Tensor], torch.Tensor, int] | None:
    """Sample ``k`` candidate ``[OINAK: ...]\\n[BERTSOA]\\n`` prefixes in one ``B=k`` batch.

    Selects the highest-scoring prefix combining phonetic rhyme consistency
    (``all_rhyme`` / ``rich_rhyme`` / zero potto), lexicon tail richness, and LM
    log-probability. Returns ``None`` if no candidate finishes with ``[BERTSOA]\\n``.
    """
    marker = b"[BERTSOA]\n"
    K = max(1, k)
    temp = min(0.8, temperature)
    if K == 1 or temp <= 0.0:
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
        p_states = [s.clone() for s in states]
        p_logits = logits.clone()
        p_pos = cur_pos
        p_buf = bytearray()
        for _ in range(max_prefix_bytes):
            nxt, _ = _sample_next_byte(p_logits[0, 0].float(), temp, top_p, gen)
            p_buf.append(nxt)
            bt = torch.tensor([[nxt]], dtype=torch.uint8, device=device)
            p_logits, p_states = model.step_recurrent(bt, p_states, p_pos)
            p_pos += 1
            if p_buf.endswith(marker):
                break
        pref_txt = bytes(p_buf).decode("utf-8", errors="ignore")
        parsed = parse_oinak_from_text(pref_txt)
        if parsed and bytes(p_buf).endswith(marker):
            return parsed, pref_txt, p_states, p_logits, p_pos
        return None

    b_states = [s.repeat(K, 1, 1, 1) for s in states]
    b_logits = logits.repeat(K, 1, 1)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed * 1000003 + 97)
    bufs = [bytearray() for _ in range(K)]
    sum_logp = [0.0] * K
    done = [False] * K
    snap: list[list[torch.Tensor] | None] = [None] * K
    snap_logits: list[torch.Tensor | None] = [None] * K
    snap_pos = [cur_pos] * K
    pos = cur_pos

    for _ in range(max_prefix_bytes):
        raw_rows = b_logits[:, 0, :].float()
        sample_rows = raw_rows.clone()
        for c in range(K):
            if done[c]:
                sample_rows[c].fill_(-1e9)
                sample_rows[c, 10] = 0.0
        nxt, lp = _sample_next_byte_batch(sample_rows, temp, top_p, gen, score_rows=raw_rows)
        nxt_l = nxt.tolist()
        lp_l = lp.tolist()
        for c in range(K):
            if done[c]:
                nxt_l[c] = 10
                continue
            bufs[c].append(nxt_l[c])
            sum_logp[c] += lp_l[c]
            if bufs[c].endswith(marker):
                done[c] = True
        bt = torch.tensor([nxt_l], dtype=torch.uint8, device=device).transpose(0, 1)
        b_logits, b_states = model.step_recurrent(bt, b_states, pos)
        pos += 1
        for c in range(K):
            if done[c] and snap[c] is None:
                snap[c] = [s[c:c + 1].clone() for s in b_states]
                snap_logits[c] = b_logits[c:c + 1].clone()
                snap_pos[c] = pos
        if all(done):
            break

    best = None
    for c in range(K):
        if not done[c] or snap[c] is None or snap_logits[c] is None:
            continue
        pref_txt = bytes(bufs[c]).decode("utf-8", errors="ignore")
        parsed = parse_oinak_from_text(pref_txt)
        if not parsed:
            continue
        q = check_rhyme_quality(parsed)
        score = sum_logp[c] / max(1, len(bufs[c]))
        if q["all_rhyme"]:
            score += 12.0
            if q["all_rich_rhyme"]:
                score += 4.0
        elif q["valid_rhyme"]:
            score += 5.0
            if q["rich_rhyme"]:
                score += 2.0
        else:
            score -= 6.0
        score += 8.0 if not q["has_potto"] else -25.0
        if not q["has_potto"] and check_morphological_potto(parsed):
            score -= 15.0
        if is_suffixal_rhyme(parsed):
            score -= 3.0
        score += 3.0 if len(parsed) == expected_rhymes else -1.5 * abs(len(parsed) - expected_rhymes)
        dom_syl, _ = _dominant_rhyme_tails(parsed)
        if rhyme_lexicon is not None and dom_syl is not None:
            cnt = rhyme_lexicon.count_tail(dom_syl)
            score += 2.0 if cnt >= 15 else -5.0
        if best is None or score > best[0]:
            best = (score, parsed, pref_txt, snap[c], snap_logits[c], snap_pos[c])
    if best is None:
        return None
    _, parsed, pref_txt, st, lg, ps = best
    return parsed, pref_txt, st, lg, ps


def _sample_candidate_lines(
    model: RetNetModel,
    states: list[torch.Tensor],
    logits: torch.Tensor,
    cur_pos: int,
    k: int,
    target_syl: int,
    is_rhyme: bool,
    used_rhyme_words: list[str],
    target_syl_tail: str | None,
    max_line_bytes: int,
    temperature: float,
    top_p: float,
    newline_boost: float,
    seed: int,
    line_idx: int,
    device: torch.device,
    target_rich_tail: str | None = None,
    rhyme_lexicon: RhymeLexicon | None = None,
    preferred_oinak: list[str] | None = None,
) -> list[dict]:
    """Sample ``k`` candidate lines in ONE batch (``B=k``) through ``step_recurrent``.

    Model step and top-p sampling are both vectorised over the ``k`` rows, so
    the per-byte Python/kernel overhead is paid once per step instead of once
    per candidate. All candidates advance in lockstep; a finished candidate
    keeps receiving a dummy ``'\\n'`` so the batch shape stays constant, and its
    post-``'\\n'`` state/logits/position are snapshotted the moment it finishes.
    When ``is_rhyme`` and ``rhyme_lexicon`` + ``target_syl_tail`` are provided
    (and ``k >= 2``), constrained rows enter a syllable-exact, potto-free byte
    trie at staggered closing thresholds while unmasked LM log-probs are still
    used for fluency ranking.
    """
    _PUNCT = (32, 44, 59, 46, 58, 33, 63)
    K = max(1, k)
    b_states = [s.repeat(K, 1, 1, 1) for s in states]      # [K,h,d,d]
    b_logits = logits.repeat(K, 1, 1)                       # [K,1,256]
    gen = torch.Generator(device=device)
    gen.manual_seed(seed * 1000003 + line_idx * 1009)
    bufs = [bytearray() for _ in range(K)]
    sum_logp = [0.0] * K
    done = [False] * K
    abandoned = [False] * K
    snap: list[list[torch.Tensor] | None] = [None] * K
    snap_logits: list[torch.Tensor | None] = [None] * K
    snap_pos = [cur_pos] * K
    pos = cur_pos

    # Partition K rows into free (soft-guided) + trie-constrained rows on rhyming lines
    use_trie = (
        is_rhyme
        and rhyme_lexicon is not None
        and target_syl_tail is not None
        and K >= 2
        and temperature > 0.0
    )
    free_k = max(1, K // 4) if use_trie else K
    used_set = set(used_rhyme_words)
    trie_node: list[_ByteTrieNode | None] = [None] * K
    _TRIGGERS = (4, 3, 2)
    trigger_rem = [
        _TRIGGERS[(c - free_k) % len(_TRIGGERS)] if c >= free_k else 0
        for c in range(K)
    ]
    prefer_rich = [
        ((c - free_k) % 2 == 0) if (c >= free_k and target_rich_tail is not None) else False
        for c in range(K)
    ]

    for step in range(max_line_bytes):
        raw_rows = b_logits[:, 0, :].float()                # [K,256] unmasked LM logits
        sample_rows = raw_rows.clone()
        force_newline = [False] * K
        for c in range(K):
            if done[c]:
                sample_rows[c].fill_(-1e9)
                sample_rows[c, 10] = 0.0                    # dummy '\n' for finished rows
                continue
            if not bufs[c]:
                # Prevent empty lines or premature <|endoftext|> before meter completes
                sample_rows[c, 10] = -1e9   # '\n'
                sample_rows[c, 60] = -1e9   # '<' (<|endoftext|>)

            # If currently inside a rhyme-word trie, strictly mask to valid trie transitions
            node = trie_node[c]
            if node is not None:
                allowed = list(node.children.keys())
                if node.is_end:
                    allowed.append(10)
                if allowed:
                    orig = raw_rows[c]
                    sample_rows[c].fill_(-1e9)
                    for b_ok in allowed:
                        sample_rows[c, b_ok] = orig[b_ok]
                    if node.is_end and newline_boost > 0.0:
                        sample_rows[c, 10] += newline_boost
                else:
                    trie_node[c] = None
                if step == max_line_bytes - 1:
                    force_newline[c] = True
                continue

            # Trigger rhyme-word trie at word boundary once within remaining syllable budget
            if use_trie and c >= free_k and bufs[c] and bufs[c][-1] == 32:
                partial = bytes(bufs[c]).decode("utf-8", errors="ignore").strip()
                if partial:
                    pre_lo, pre_hi = syllable_range(partial)
                    if pre_lo < target_syl and (target_syl - pre_hi) <= trigger_rem[c]:
                        assert rhyme_lexicon is not None and target_syl_tail is not None
                        root = rhyme_lexicon.build_trie(
                            partial,
                            target_syl=target_syl,
                            syl_tail=target_syl_tail,
                            rich_tail=(target_rich_tail if prefer_rich[c] else None),
                            excluded=used_set,
                            preferred=preferred_oinak,
                        )
                        if root is not None and root.children:
                            trie_node[c] = root
                            orig = raw_rows[c]
                            sample_rows[c].fill_(-1e9)
                            for b_ok in root.children:
                                sample_rows[c, b_ok] = orig[b_ok]
                            if step == max_line_bytes - 1:
                                force_newline[c] = True
                            continue

            if (bufs[c] and bufs[c][-1] in _PUNCT) or step >= 12:
                partial = bytes(bufs[c]).decode("utf-8", errors="ignore").strip()
                lo, hi = syllable_range(partial)
                if lo > target_syl + 1:
                    # Early abandon: force line termination to keep the state consistent
                    abandoned[c] = True
                    done[c] = True
                    bufs[c].append(10)
                    sample_rows[c].fill_(-1e9)
                    sample_rows[c, 10] = 0.0
                    continue
                if newline_boost > 0.0 and lo <= target_syl <= hi:
                    can_boost = True
                    if is_rhyme:
                        w_cur = _last_clean_word(partial)
                        if not w_cur or w_cur in used_set:
                            can_boost = False
                        elif (target_syl_tail is not None
                              and syllable_rhyme_tail(w_cur) != target_syl_tail):
                            can_boost = False
                    if can_boost:
                        sample_rows[c, 10] += newline_boost
            if step == max_line_bytes - 1:
                force_newline[c] = True
        nxt, lp = _sample_next_byte_batch(
            sample_rows, temperature, top_p, gen, score_rows=raw_rows)
        nxt_l = nxt.tolist()
        lp_l = lp.tolist()
        for c in range(K):
            if done[c]:
                nxt_l[c] = 10                               # guarantee '\n' fed to state
                continue
            b_, l_ = nxt_l[c], lp_l[c]
            if force_newline[c] and b_ != 10:
                b_, l_ = 10, 0.0      # force line termination at the byte budget
                nxt_l[c] = 10         # keep recurrent state synced with bufs[c]
            bufs[c].append(b_)
            sum_logp[c] += l_
            if b_ == 10:
                done[c] = True
                trie_node[c] = None
            elif trie_node[c] is not None:
                trie_node[c] = trie_node[c].children.get(b_)
        bt = torch.tensor([nxt_l], dtype=torch.uint8, device=device).transpose(0, 1)
        b_logits, b_states = model.step_recurrent(bt, b_states, pos)
        pos += 1
        for c in range(K):
            if done[c] and snap[c] is None:
                snap[c] = [s[c:c + 1].clone() for s in b_states]
                snap_logits[c] = b_logits[c:c + 1].clone()
                snap_pos[c] = pos
        if all(done):
            break
    return [{"buf": bufs[c], "states": snap[c], "logits": snap_logits[c],
             "pos": snap_pos[c], "sum_logp": sum_logp[c], "abandoned": abandoned[c]}
            for c in range(K)]


@torch.no_grad()
def generate_guided_bertso(
    model: RetNetModel,
    prompt: str,
    meter: str = "zortziko_handia",
    num_candidates: int = 8,
    max_line_bytes: int = 64,
    temperature: float = 0.85,
    top_p: float = 0.9,
    oinak: list[str] | None = None,
    plan_oinak: bool = True,
    newline_boost: float = 2.0,
    seed: int = 0,
    device: torch.device | None = None,
    rhyme_lexicon: RhymeLexicon | None = None,
) -> dict:
    """Generate a bertso line by line cloning O(1) state at each ``\\n``.

    - **Guided Chain-of-Rhyme ``[OINAK]``:** if ``prompt`` does not end with
      ``[BERTSOA]\\n`` and ``plan_oinak=True``, samples ``K`` candidate
      ``[OINAK: ...]\\n[BERTSOA]\\n`` prefixes in one batch and selects the
      strongest rhyming, potto-free plan.
    - **Byte-level rhyme trie (when ``rhyme_lexicon`` is supplied):** constrains
      a subset of even-line candidates at staggered syllable thresholds to end
      in a valid, potto-free Basque rhyme word matching ``target_syl_tail``
      (preferring ``target_rich_tail``) with exact target syllables.
    - **Early abandon & newline boost:** aborts candidates exceeding
      ``target_syl + 1`` and boosts ``\\n`` when on-meter and rhyming.
    """
    if meter not in METER_PATTERNS:
        raise ValueError(f"Unknown meter: {meter!r}. Choices: {sorted(METER_PATTERNS)}")
    pattern = METER_PATTERNS[meter]
    was_training = model.training
    model.eval()
    try:
        dev = device or next(model.parameters()).device

        # 1. Prefill prompt byte by byte in O(1) memory
        prompt_bytes = prompt.encode("utf-8")
        states = model.init_recurrent_states(1, dev)
        logits, states, cur_pos = _feed_bytes(model, prompt_bytes, states, 0, dev)

        planned_oinak: list[str] = list(oinak) if oinak else parse_oinak_from_text(prompt)
        generated_prefix = ""

        # 2. Guided Chain-of-Rhyme [OINAK] planning prefix if prompt stops before [BERTSOA]
        if "[BERTSOA]" not in prompt:
            if plan_oinak and not planned_oinak:
                oinak_res = _sample_oinak_prefix(
                    model, states, logits, cur_pos,
                    k=max(1, num_candidates),
                    expected_rhymes=len(pattern) // 2,
                    temperature=temperature, top_p=top_p,
                    seed=seed, device=dev, rhyme_lexicon=rhyme_lexicon,
                )
                if oinak_res is not None:
                    planned_oinak, generated_prefix, states, logits, cur_pos = oinak_res
                else:
                    logits, states, cur_pos = _feed_bytes(
                        model, b"[BERTSOA]\n", states, cur_pos, dev)
                    generated_prefix = "[BERTSOA]\n"
            else:
                logits, states, cur_pos = _feed_bytes(
                    model, b"[BERTSOA]\n", states, cur_pos, dev)
                generated_prefix = "[BERTSOA]\n"

        accepted_lines: list[str] = []
        used_rhyme_words: list[str] = []
        target_syl_tail: str | None = None
        target_rich_tail: str | None = None
        state_clones = 0

        # Seed rhyme target from dominant tail across planned oinak
        if planned_oinak:
            dom_syl, dom_rich = _dominant_rhyme_tails(planned_oinak)
            if dom_syl is not None:
                target_syl_tail = dom_syl
                target_rich_tail = dom_rich

        for line_idx, target_syl in enumerate(pattern):
            is_rhyme = (line_idx + 1) % 2 == 0
            rhyme_slot = (line_idx - 1) // 2
            # All K candidates for this line are generated in ONE batch (B=K), so
            # the per-byte Python/kernel overhead of step_recurrent is paid once
            # per step instead of once per candidate (≈K× faster line search).
            cands = _sample_candidate_lines(
                model, states, logits, cur_pos, max(1, num_candidates), target_syl,
                is_rhyme, used_rhyme_words, target_syl_tail, max_line_bytes,
                temperature, top_p, newline_boost, seed, line_idx, dev,
                target_rich_tail=target_rich_tail,
                rhyme_lexicon=rhyme_lexicon,
                preferred_oinak=planned_oinak,
            )
            state_clones += len(cands)
            best = None
            for cand in cands:
                buf = cand["buf"]
                cand_states, cand_logits, cand_pos = cand["states"], cand["logits"], cand["pos"]
                sum_logp, abandoned = cand["sum_logp"], cand["abandoned"]

                if abandoned:
                    # Keep abandoned candidate only as a very low-score fallback
                    if best is not None:
                        continue

                try:
                    line_txt = bytes(buf).decode("utf-8").strip()
                    valid_utf8 = True
                except UnicodeDecodeError:
                    line_txt = bytes(buf).decode("utf-8", errors="replace").strip()
                    valid_utf8 = False

                avg_lp = sum_logp / max(1, len(buf))
                score = avg_lp
                if (not valid_utf8 or not line_txt
                        or "<|endoftext|>" in line_txt or line_txt.startswith("[")):
                    score -= 30.0
                else:
                    diff = syllable_distance(line_txt, target_syl)
                    score += 3.0 if diff == 0 else -1.5 * diff
                    if target_syl == 10 and has_cesura(line_txt, 5, 10):
                        score += 1.0

                    if is_rhyme:
                        w = _last_clean_word(line_txt)
                        if not w:
                            score -= 10.0
                        elif w in used_rhyme_words:
                            score -= 100.0
                        else:
                            if check_morphological_potto(used_rhyme_words + [w]):
                                score -= 40.0
                            if len(used_rhyme_words) >= 2 and is_suffixal_rhyme(used_rhyme_words + [w]):
                                score -= 1.5
                            tail_ok = True
                            if target_syl_tail is not None:
                                if syllable_rhyme_tail(w) == target_syl_tail:
                                    score += 6.0
                                    if (target_rich_tail is not None
                                            and rhyme_tail(w, 2) == target_rich_tail):
                                        score += 2.0
                                else:
                                    score -= 6.0
                                    tail_ok = False
                            if (tail_ok and planned_oinak
                                    and rhyme_slot < len(planned_oinak)
                                    and w == planned_oinak[rhyme_slot].lower()):
                                score += 4.0

                if best is None or score > best[0]:
                    best = (score, line_txt, cand_states, cand_logits, cand_pos)

            assert best is not None
            _, win_line, states, logits, cur_pos = best
            accepted_lines.append(win_line)
            if is_rhyme:
                w = _last_clean_word(win_line)
                if w:
                    used_rhyme_words.append(w)
                    if target_syl_tail is None:
                        t = syllable_rhyme_tail(w)
                        if len(t) >= 2:
                            target_syl_tail = t
                            target_rich_tail = rhyme_tail(w, 2)

        text = "\n".join(accepted_lines)
        reward_info = compute_bertso_reward(text, meter=meter, oinak=planned_oinak)
        return {
            "prompt": prompt,
            "generated_prefix": generated_prefix,
            "planned_oinak": planned_oinak,
            "text": text,
            "lines": accepted_lines,
            "meter": meter,
            "target_syllables": pattern,
            "reward": reward_info["reward"],
            "exact_syllables": reward_info["exact_syllables"],
            "total_lines": reward_info["total_lines"],
            "valid_rhyme": reward_info["valid_rhyme"],
            "all_rhyme": reward_info["all_rhyme"],
            "rich_rhyme": reward_info["rich_rhyme"],
            "suffixal_rhyme": reward_info["suffixal_rhyme"],
            "has_potto": reward_info["has_potto"],
            "morph_potto": reward_info["morph_potto"],
            "cesura_acc": reward_info["cesura_acc"],
            "repetition_ratio": reward_info["repetition_ratio"],
            "is_valid_bertso": reward_info["is_valid_bertso"],
            "is_strict_valid_bertso": reward_info["is_strict_valid_bertso"],
            "state_clones": state_clones,
            "eval": reward_info["eval"],
        }
    finally:
        model.train(was_training)
