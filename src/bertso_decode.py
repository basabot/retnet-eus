"""Line-level guided decoding via O(1) state cloning and calibrated RLVR reward.

Combines three properties of RETNET-EUS:
  1. Compact O(1) recurrent state (~3.1 MB at 85M, independent of length):
     cloning state at each ``\\n`` enables fast line-by-line search with early
     abandon when partial syllable counts exceed the meter target.
  2. Aligned Chain-of-Rhyme ``[OINAK]`` planning: when ``oinak`` are not
     supplied manually, the model generates ``[OINAK: w1, w2, ...]\\n[BERTSOA]\\n``
     first and the decoder enforces those planned rhymes during verse generation.
  3. Calibrated Basque prosody verifier (:mod:`src.bertso_eval`): optional
     synalepha ``syllable_range``, 2-tier phonetic rhyme, and strict potto ban.
"""
from __future__ import annotations

import re

import torch
import torch.nn.functional as F

from src.bertso_eval import (
    METER_DISPLAY,
    METER_PATTERNS,
    evaluate_stanza,
    rhyme_tail,
    syllable_distance,
    syllable_range,
    syllable_rhyme_tail,
)
from src.model import RetNetModel

__all__ = [
    "METER_PATTERNS",
    "build_bertso_prompt",
    "parse_oinak_from_text",
    "compute_bertso_reward",
    "generate_guided_bertso",
]

_OINAK_RE = re.compile(r"\[OINAK:\s*([^\]]+)\]")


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
            "has_potto": False, "valid_rhyme": False, "all_rhyme": False,
            "rich_rhyme": False, "has_poor_rhyme": True,
            "is_valid_bertso": False, "is_strict_valid_bertso": False, "eval": None,
        }

    lines = raw_lines[:len(pattern)]
    ev = evaluate_stanza(lines, preserve_empty=True)

    exact_syl = 0
    syl_reward = 0.0
    empty_lines = 0
    for ln, target in zip(lines, pattern):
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

    missing = max(0, len(pattern) - len(lines))
    line_reward = 0.5 if (missing == 0 and empty_lines == 0) else -0.5 * (missing + empty_lines)

    # Two-tier rhyme + potto
    rhyme_reward = 0.0
    expected_rhymes = len(pattern) // 2
    if len(ev["rhyme_words"]) >= 2:
        if ev["valid_rhyme"]:
            rhyme_reward += 1.5
            if ev["rich_rhyme"]:
                rhyme_reward += 1.0
        else:
            rhyme_reward -= 1.0
        rhyme_reward += 1.0 if not ev["has_potto"] else -2.5
    else:
        rhyme_reward -= 1.5

    oinak_bonus = 0.0
    if planned_oinak:
        for got_w, target_w in zip(ev["rhyme_words"], planned_oinak):
            if got_w == target_w.lower():
                oinak_bonus += 0.5

    utf8_pen = -2.0 if "\ufffd" in body else 0.0
    total = syl_reward + line_reward + rhyme_reward + oinak_bonus + utf8_pen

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
        "valid_rhyme": ev["valid_rhyme"],
        "all_rhyme": ev["all_rhyme"],
        "rich_rhyme": ev["rich_rhyme"],
        "has_poor_rhyme": ev["has_poor_rhyme"],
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


def _sample_next_byte_batch(rows: torch.Tensor, temperature: float,
                            top_p: float, gen: torch.Generator
                            ) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorised :func:`_sample_next_byte` over a ``[K, 256]`` fp32 batch.

    Returns ``(byte_ids [K], log_probs [K])`` under the *untruncated* softmax,
    exactly like the serial version (one sort/cumsum/multinomial per step).
    """
    log_probs = F.log_softmax(rows, dim=-1)
    if temperature <= 0.0:
        nxt = rows.argmax(dim=-1)
        return nxt, log_probs.gather(-1, nxt.unsqueeze(-1)).squeeze(-1)
    probs = F.softmax(rows / temperature, dim=-1)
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


def _sample_candidate_lines(model: RetNetModel, states: list[torch.Tensor],
                            logits: torch.Tensor, cur_pos: int, k: int,
                            target_syl: int, is_rhyme: bool,
                            used_rhyme_words: list[str], target_syl_tail: str | None,
                            max_line_bytes: int, temperature: float, top_p: float,
                            newline_boost: float, seed: int, line_idx: int,
                            device: torch.device) -> list[dict]:
    """Sample ``k`` candidate lines in ONE batch (``B=k``) through ``step_recurrent``.

    Model step and top-p sampling are both vectorised over the ``k`` rows, so
    the per-byte Python/kernel overhead is paid once per step instead of once
    per candidate. All candidates advance in lockstep; a finished candidate
    keeps receiving a dummy ``'\\n'`` so the batch shape stays constant, and its
    post-``'\\n'`` state/logits/position are snapshotted the moment it finishes.
    Early abandon (``lo > target+1``) and the rhyme-gated ``'\\n'`` boost are
    applied per row. The RNG stream depends on ``k`` (one generator per line).
    Returns dicts with ``buf/states/logits/pos/sum_logp/abandoned``.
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
    for step in range(max_line_bytes):
        rows = b_logits[:, 0, :].float().clone()            # [K,256]
        force_newline = [False] * K
        for c in range(K):
            if done[c]:
                rows[c].fill_(-1e9)
                rows[c, 10] = 0.0                           # dummy '\n' for finished rows
                continue
            if not bufs[c]:
                # Prevent empty lines or premature <|endoftext|> before meter completes
                rows[c, 10] = -1e9   # '\n'
                rows[c, 60] = -1e9   # '<' (<|endoftext|>)
            if (bufs[c] and bufs[c][-1] in _PUNCT) or step >= 12:
                partial = bytes(bufs[c]).decode("utf-8", errors="ignore").strip()
                lo, hi = syllable_range(partial)
                if lo > target_syl + 1:
                    # Early abandon: force line termination to keep the state consistent
                    abandoned[c] = True
                    done[c] = True
                    bufs[c].append(10)
                    rows[c].fill_(-1e9)
                    rows[c, 10] = 0.0
                    continue
                if newline_boost > 0.0 and lo <= target_syl <= hi:
                    can_boost = True
                    if is_rhyme:
                        w_cur = _last_clean_word(partial)
                        if not w_cur or w_cur in used_rhyme_words:
                            can_boost = False
                        elif (target_syl_tail is not None
                              and syllable_rhyme_tail(w_cur) != target_syl_tail):
                            can_boost = False
                    if can_boost:
                        rows[c, 10] += newline_boost
            if step == max_line_bytes - 1:
                force_newline[c] = True
        nxt, lp = _sample_next_byte_batch(rows, temperature, top_p, gen)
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
) -> dict:
    """Generate a bertso line by line cloning O(1) state at each ``\\n``.

    - **Chain-of-Rhyme ``[OINAK]``:** if ``prompt`` does not end with
      ``[BERTSOA]\\n`` and ``plan_oinak=True``, first samples the model's
      ``[OINAK: ...]\\n[BERTSOA]\\n`` prefix and enforces those planned rhyme
      words during verse search.
    - **Early abandon:** aborts candidate lines as soon as their minimum
      possible syllable count exceeds ``target_syl + 1``.
    - **Newline boost:** gently boosts ``\\n`` when a candidate line is already
      inside ``syllable_range`` (and rhymes on rhyming lines).
    """
    if meter not in METER_PATTERNS:
        raise ValueError(f"Unknown meter: {meter!r}. Choices: {sorted(METER_PATTERNS)}")
    pattern = METER_PATTERNS[meter]
    was_training = model.training
    model.eval()
    try:
        dev = device or next(model.parameters()).device
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed)

        # 1. Prefill prompt byte by byte in O(1) memory
        prompt_bytes = prompt.encode("utf-8")
        states = model.init_recurrent_states(1, dev)
        logits, states, cur_pos = _feed_bytes(model, prompt_bytes, states, 0, dev)

        planned_oinak: list[str] = list(oinak) if oinak else parse_oinak_from_text(prompt)
        generated_prefix = ""

        # 2. Optional Chain-of-Rhyme [OINAK] planning prefix if prompt stops before [BERTSOA]
        if "[BERTSOA]" not in prompt:
            if plan_oinak and not planned_oinak:
                p_states = [s.clone() for s in states]
                p_logits = logits.clone()
                p_pos = cur_pos
                p_buf = bytearray()
                marker = b"[BERTSOA]\n"
                for _ in range(96):
                    nxt, _ = _sample_next_byte(
                        p_logits[0, 0].float(), min(0.8, temperature), top_p, gen)
                    p_buf.append(nxt)
                    bt = torch.tensor([[nxt]], dtype=torch.uint8, device=dev)
                    p_logits, p_states = model.step_recurrent(bt, p_states, p_pos)
                    p_pos += 1
                    if p_buf.endswith(marker):
                        break
                pref_txt = bytes(p_buf).decode("utf-8", errors="ignore")
                parsed = parse_oinak_from_text(pref_txt)
                if parsed and bytes(p_buf).endswith(marker):
                    planned_oinak = parsed
                    generated_prefix = pref_txt
                    states, logits, cur_pos = p_states, p_logits, p_pos
                else:
                    # Fallback: inject [BERTSOA]\n cleanly
                    logits, states, cur_pos = _feed_bytes(
                        model, marker, states, cur_pos, dev)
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

        # Seed rhyme target from first planned oina if valid
        if planned_oinak:
            t0 = syllable_rhyme_tail(planned_oinak[0])
            if len(t0) >= 2:
                target_syl_tail = t0
                target_rich_tail = rhyme_tail(planned_oinak[0], 2)

        for line_idx, target_syl in enumerate(pattern):
            is_rhyme = (line_idx + 1) % 2 == 0
            rhyme_slot = (line_idx - 1) // 2
            # All K candidates for this line are generated in ONE batch (B=K), so
            # the per-byte Python/kernel overhead of step_recurrent is paid once
            # per step instead of once per candidate (≈K× faster line search).
            cands = _sample_candidate_lines(
                model, states, logits, cur_pos, max(1, num_candidates), target_syl,
                is_rhyme, used_rhyme_words, target_syl_tail, max_line_bytes,
                temperature, top_p, newline_boost, seed, line_idx, dev)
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

                    if is_rhyme:
                        w = _last_clean_word(line_txt)
                        if not w:
                            score -= 10.0
                        elif w in used_rhyme_words:
                            score -= 100.0
                        else:
                            if target_syl_tail is not None:
                                if syllable_rhyme_tail(w) == target_syl_tail:
                                    score += 4.5
                                    if (target_rich_tail is not None
                                            and rhyme_tail(w, 2) == target_rich_tail):
                                        score += 1.5
                                else:
                                    score -= 4.0
                            if planned_oinak and rhyme_slot < len(planned_oinak):
                                if w == planned_oinak[rhyme_slot].lower():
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
            "has_potto": reward_info["has_potto"],
            "is_valid_bertso": reward_info["is_valid_bertso"],
            "is_strict_valid_bertso": reward_info["is_strict_valid_bertso"],
            "state_clones": state_clones,
            "eval": reward_info["eval"],
        }
    finally:
        model.train(was_training)
