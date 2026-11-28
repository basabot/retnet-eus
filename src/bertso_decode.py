"""Line-level guided decoding with O(1) state cloning and RLVR reward.

Leverages two key properties of RETNET-EUS:
  1. Compact recurrent state (~3.1 MB at 85M, independent of sequence length):
     cloning the state at every newline ``\\n`` takes microseconds, enabling
     line-level rejection sampling / candidate search without reprocessing the
     prefix.
  2. Byte-level representation + symbolic verifier (:mod:`src.bertso_eval`):
     enforces exact syllable counts, phonetic rhyme (``rhyme_tail``), and zero
     ``potto`` in real time, line by line.
"""
from __future__ import annotations

import re

import torch
import torch.nn.functional as F

from src.bertso_eval import (
    count_syllables,
    evaluate_stanza,
    extract_rhyme_words,
    rhyme_tail,
)
from src.model import RetNetModel

__all__ = [
    "METER_PATTERNS",
    "build_bertso_prompt",
    "compute_bertso_reward",
    "generate_guided_bertso",
]

METER_PATTERNS: dict[str, list[int]] = {
    "zortziko_handia": [10, 8, 10, 8, 10, 8, 10, 8],
    "zortziko_txikia": [7, 6, 7, 6, 7, 6, 7, 6],
    "hamarreko_handia": [10, 8, 10, 8, 10, 8, 10, 8, 10, 8],
    "hamarreko_txikia": [7, 6, 7, 6, 7, 6, 7, 6, 7, 6],
    "kopla_handia": [10, 8, 10, 8],
    "kopla_txikia": [7, 6, 7, 6],
}

_METER_DISPLAY: dict[str, str] = {
    "zortziko_handia": "Zortziko handia (hg) / Lau puntuko handia (ip)",
    "zortziko_txikia": "Zortziko txikia (hg) / Lau puntuko txikia (ip)",
    "hamarreko_handia": "Hamarreko handia (hg) / Bost puntuko handia (ip)",
    "hamarreko_txikia": "Hamarreko txikia (hg) / Bost puntuko txikia (ip)",
    "kopla_handia": "Kopla handia",
    "kopla_txikia": "Kopla txikia",
}


def build_bertso_prompt(
    meter: str = "zortziko_handia",
    gaia: str | None = None,
    egilea: str | None = None,
    oinak: list[str] | None = None,
    tier: str = "1",
) -> str:
    """Build the canonical control header ending in ``[BERTSOA]\\n``."""
    lines = [f"[KALITATEA: {tier}]"]
    if egilea:
        lines.append(f"[EGILEA: {egilea}]")
    lines.append(f"[NEURRIA: {_METER_DISPLAY.get(meter, meter)}]")
    if gaia:
        lines.append(f"[GAIA: {gaia}]")
    if oinak:
        lines.append(f"[OINAK: {', '.join(oinak)}]")
    lines.append("[BERTSOA]")
    return "\n".join(lines) + "\n"


def _last_clean_word(line: str) -> str:
    toks = line.strip().split()
    if not toks:
        return ""
    return re.sub(r"[^\wñÑ]", "", toks[-1]).lower()


def compute_bertso_reward(text: str, meter: str = "zortziko_handia",
                          oinak: list[str] | None = None) -> dict:
    """Deterministic verifiable reward (RLVR / GRPO) for a generated bertso."""
    pattern = METER_PATTERNS.get(meter, METER_PATTERNS["zortziko_handia"])
    body = text.split("<|endoftext|>")[0]
    raw_lines = [ln.strip() for ln in body.strip().split("\n") if ln.strip()]
    lines = raw_lines[:len(pattern)]

    if not lines:
        return {"reward": -5.0, "exact_syllables": 0, "total_lines": len(pattern),
                "has_potto": False, "has_poor_rhyme": True, "eval": None}

    ev = evaluate_stanza(lines)
    syls = ev["syllables"]
    exact_syl = 0
    syl_reward = 0.0
    for got, target in zip(syls, pattern):
        diff = abs(got - target)
        if diff == 0:
            exact_syl += 1
            syl_reward += 1.0
        else:
            syl_reward += max(-0.5, 0.5 - 0.25 * diff)

    # Penalty for missing lines
    missing = max(0, len(pattern) - len(lines))
    line_reward = 0.5 if missing == 0 else -0.5 * missing

    # Rhyme and potto
    rhyme_reward = 0.0
    if len(ev["rhyme_words"]) >= 2:
        rhyme_reward += 2.0 if not ev["has_poor_rhyme"] else -1.0
        rhyme_reward += 1.0 if not ev["has_potto"] else -2.5
    else:
        rhyme_reward -= 1.0

    # Optional bonus for matching planned [OINAK] rhyme words
    oinak_bonus = 0.0
    if oinak:
        for got_w, target_w in zip(ev["rhyme_words"], oinak):
            if got_w == target_w.lower():
                oinak_bonus += 0.5

    # Penalty for UTF-8 replacement characters or non-printable garbage
    utf8_pen = -2.0 if "\ufffd" in body else 0.0
    total = syl_reward + line_reward + rhyme_reward + oinak_bonus + utf8_pen
    return {
        "reward": float(total),
        "exact_syllables": exact_syl,
        "total_lines": len(pattern),
        "has_potto": ev["has_potto"],
        "has_poor_rhyme": ev["has_poor_rhyme"],
        "eval": ev,
    }


def _sample_next_byte(logits_1d: torch.Tensor, temperature: float,
                      top_p: float, gen: torch.Generator) -> tuple[int, float]:
    """Return ``(byte_id, log_prob)`` from fp32 logits of shape ``[256]``."""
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
    seed: int = 0,
    device: torch.device | None = None,
) -> dict:
    """Generate a bertso line by line by cloning the O(1) state at each ``\\n``.

    At each line, samples ``num_candidates`` continuations from the cloned
    state, scores them by combining LM fluency (mean log-prob) with
    deterministic :mod:`src.bertso_eval` metrics (exact syllables, rhyme, and
    zero potto), and advances the state with the winning line only.
    """
    if meter not in METER_PATTERNS:
        raise ValueError(f"unknown meter: {meter!r}. Options: {sorted(METER_PATTERNS)}")
    pattern = METER_PATTERNS[meter]
    was_training = model.training
    model.eval()
    try:
        dev = device or next(model.parameters()).device
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed)

        # 1. Byte-by-byte prompt prefill in O(1) memory
        prompt_bytes = prompt.encode("utf-8")
        states = model.init_recurrent_states(1, dev)
        logits = None
        for pos, b in enumerate(prompt_bytes):
            bt = torch.tensor([[b]], dtype=torch.uint8, device=dev)
            logits, states = model.step_recurrent(bt, states, pos)
        cur_pos = len(prompt_bytes)
        assert logits is not None

        accepted_lines: list[str] = []
        used_rhyme_words: list[str] = []
        target_tail: str | None = None

        for line_idx, target_syl in enumerate(pattern):
            is_rhyme = (line_idx + 1) % 2 == 0
            rhyme_slot = (line_idx - 1) // 2
            best = None

            for _ in range(max(1, num_candidates)):
                cand_states = [s.clone() for s in states]
                cand_logits = logits.clone()
                cand_pos = cur_pos
                buf = bytearray()
                sum_logp = 0.0

                for _ in range(max_line_bytes):
                    nxt, lp = _sample_next_byte(
                        cand_logits[0, 0].float(), temperature, top_p, gen)
                    buf.append(nxt)
                    sum_logp += lp
                    bt = torch.tensor([[nxt]], dtype=torch.uint8, device=dev)
                    cand_logits, cand_states = model.step_recurrent(
                        bt, cand_states, cand_pos)
                    cand_pos += 1
                    if nxt == 10:  # '\n'
                        break
                else:
                    # Force line termination '\n' to keep state consistent
                    bt = torch.tensor([[10]], dtype=torch.uint8, device=dev)
                    cand_logits, cand_states = model.step_recurrent(
                        bt, cand_states, cand_pos)
                    cand_pos += 1

                # UTF-8 decoding and deterministic scoring
                try:
                    line_txt = bytes(buf).decode("utf-8").strip()
                    valid_utf8 = True
                except UnicodeDecodeError:
                    line_txt = bytes(buf).decode("utf-8", errors="replace").strip()
                    valid_utf8 = False

                avg_lp = sum_logp / max(1, len(buf))
                score = avg_lp
                if not valid_utf8 or not line_txt or "<|endoftext|>" in line_txt or line_txt.startswith("["):
                    score -= 30.0
                else:
                    got_syl = count_syllables(line_txt)
                    diff = abs(got_syl - target_syl)
                    score += 3.0 if diff == 0 else -1.5 * diff

                    if is_rhyme:
                        w = _last_clean_word(line_txt)
                        if not w:
                            score -= 10.0
                        elif w in used_rhyme_words:
                            score -= 100.0  # strict potto prohibition
                        else:
                            if target_tail is not None:
                                score += 5.0 if rhyme_tail(w, 2) == target_tail else -4.0
                            if oinak and rhyme_slot < len(oinak):
                                if w == oinak[rhyme_slot].lower():
                                    score += 8.0

                if best is None or score > best[0]:
                    best = (score, line_txt, cand_states, cand_logits, cand_pos)

            assert best is not None
            _, win_line, states, logits, cur_pos = best
            accepted_lines.append(win_line)
            if is_rhyme:
                w = _last_clean_word(win_line)
                if w:
                    used_rhyme_words.append(w)
                    if target_tail is None:
                        target_tail = rhyme_tail(w, 2)

        text = "\n".join(accepted_lines)
        reward_info = compute_bertso_reward(text, meter=meter, oinak=oinak)
        return {
            "prompt": prompt,
            "text": text,
            "lines": accepted_lines,
            "meter": meter,
            "target_syllables": pattern,
            "reward": reward_info["reward"],
            "exact_syllables": reward_info["exact_syllables"],
            "eval": reward_info["eval"],
        }
    finally:
        model.train(was_training)
