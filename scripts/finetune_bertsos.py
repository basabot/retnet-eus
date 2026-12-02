#!/usr/bin/env python3
"""Phase 3 fine-tuning (Bertsolaritza): SFT (masked header + [OINAK]) and GRPO (RLVR).

Modes:
  - ``--mode sft``: supervised fine-tuning from a base RetNet checkpoint on
    ``data/bertsos.bin`` (deterministic 90/10 split by document ``id`` with no
    cross-stanza leakage). Masks the fixed header by default (``--mask-header``),
    computing loss only over ``[OINAK]`` planning + ``[BERTSOA]``.
  - ``--mode grpo``: RLVR alignment (DeepSeek-R1 style) from the SFT checkpoint
    using :func:`src.bertso_decode.compute_bertso_reward` as a deterministic
    verifier (exact meter + phonetic rhyme + zero potto) with KL penalty
    against the frozen SFT model.

SFT usage:
    .venv/bin/python scripts/finetune_bertsos.py --mode sft \
        --base-checkpoint data/checkpoints/final.pt --max-steps 300

GRPO usage:
    .venv/bin/python scripts/finetune_bertsos.py --mode grpo \
        --sft-checkpoint data/checkpoints_bertso/bertso_sft.pt --max-steps 50
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import random
import sys
import time
import zlib
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.bertso_decode import (  # noqa: E402
    METER_PATTERNS,
    build_bertso_prompt,
    compute_bertso_reward,
    generate_guided_bertso,
)
from src.bertso_eval import extract_rhyme_words, normalize_meter_name  # noqa: E402
from src.model import ModelConfig, RetNetModel, build_model  # noqa: E402
from src.optim import build_muon_optimizer  # noqa: E402
from src.train import (  # noqa: E402
    CosineWithWarmup,
    WSDWithWarmup,
    _amp_ctx,
    check_finite_step,
    load_checkpoint,
    save_checkpoint,
    split_params_by_decay,
)

log = logging.getLogger(__name__)

_MASK_MARKERS = (b"[OINAK:", b"[BERTSOA]\n")
_DEFAULT_PROMPTS = [
    ("zortziko_handia", "Negua iritsi da herrira eta kaleak hutsik daude."),
    ("zortziko_handia", "Euskara da gure etxea eta etorkizuna."),
    ("zortziko_txikia", "Goizean goiz esnatu zara lanera joateko gogorik gabe."),
    ("zortziko_handia", "Lagun zahar batekin topo egin duzu plazan urte askoren ondoren."),
]


def load_bertso_units(bin_path: str | Path, manifest_path: str | Path
                      ) -> tuple[list[bytes], list[bytes], list[tuple[str, str]]]:
    """Loads units from ``bertsos.bin`` with a deterministic 90/10 split by ``id``."""
    raw = Path(bin_path).read_bytes()
    train_units: list[bytes] = []
    dev_units: list[bytes] = []
    prompts: list[tuple[str, str]] = []

    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            start = int(rec["start_byte"])
            blen = int(rec["byte_len"])
            chunk = raw[start:start + blen]
            if len(chunk) < 16:
                continue
            bid = str(rec.get("id", start))
            is_dev = (zlib.crc32(bid.encode("utf-8")) % 10) == 0
            if is_dev:
                dev_units.append(chunk)
            else:
                train_units.append(chunk)
                # Only include prompts with a known canonical meter (never map unknown -> zortziko_handia)
                m_key = rec.get("meter_key")
                if not m_key or m_key == "unknown":
                    m_key = normalize_meter_name(rec.get("neurria"))
                if m_key and m_key in METER_PATTERNS:
                    # Cut prompt BEFORE [OINAK: (or before [BERTSOA]) so generation aligns with SFT
                    cut = chunk.find(b"[OINAK:")
                    if cut == -1:
                        cut = chunk.find(b"[BERTSOA]\n")
                    if cut != -1:
                        hdr = chunk[:cut].decode("utf-8", errors="ignore")
                        if hdr.strip():
                            prompts.append((m_key, hdr))

    if not train_units:
        raise ValueError(f"Sin unidades de entrenamiento en {manifest_path}")
    if not dev_units:
        dev_units = train_units[:max(1, len(train_units) // 10)]
    return train_units, dev_units, prompts


def _strip_oinak_line(chunk: bytes) -> bytes:
    """Remove the ``[OINAK: ...]\\n`` line from a packed bertso unit."""
    p0 = chunk.find(b"[OINAK:")
    if p0 == -1:
        return chunk
    p1 = chunk.find(b"\n", p0)
    if p1 == -1:
        return chunk
    return chunk[:p0] + chunk[p1 + 1:]


def _rft_accepts(res: dict, min_reward: float = 6.0,
                 allow_invalid: bool = False) -> bool:
    """Accept an RFT/STaR rollout only when formally valid (unless ``allow_invalid``)."""
    if allow_invalid:
        return bool(res.get("is_valid_bertso")) or float(res.get("reward", -1e9)) >= min_reward
    return bool(res.get("is_valid_bertso")) and float(res.get("reward", -1e9)) >= min_reward


def make_sft_batch(units: list[bytes], indices: list[int], seq_len: int,
                   mask_header: bool = True,
                   oinak_dropout: float = 0.0,
                   rng: random.Random | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Builds batch ``(x uint8 [B,L], y long [B,L])`` with ``-100`` on pad/header.

    Pads dynamically to ``min(seq_len, max_unit_len_in_batch)`` so short batches
    do not waste compute on trailing ``-100`` pad positions (causally identical
    to padding to ``seq_len``).
    """
    B = len(indices)
    raw_chunks: list[bytes] = []
    chunks: list[bytes] = []
    for idx in indices:
        raw_chunk = units[idx]
        if oinak_dropout > 0.0 and rng is not None and rng.random() < oinak_dropout:
            raw_chunk = _strip_oinak_line(raw_chunk)
        raw_chunks.append(raw_chunk)
        chunks.append(raw_chunk[:seq_len + 1])

    batch_len = max(1, max((len(c) - 1 for c in chunks), default=1))
    x = torch.full((B, batch_len), 10, dtype=torch.uint8)     # pad '\n'
    y = torch.full((B, batch_len), -100, dtype=torch.long)

    for b, (raw_chunk, chunk) in enumerate(zip(raw_chunks, chunks)):
        n = len(chunk) - 1
        if n <= 0:
            continue
        arr = list(chunk)
        x[b, :n] = torch.tensor(arr[:-1], dtype=torch.uint8)
        targets = torch.tensor(arr[1:], dtype=torch.long)
        if mask_header:
            # Search the *untruncated* unit so a header longer than seq_len
            # still masks all truncated header bytes instead of leaking them
            # into the loss as unmasked targets.
            mask_until = 0
            for marker in _MASK_MARKERS:
                pos = raw_chunk.find(marker)
                if pos != -1:
                    # predict starting at [OINAK: or right after [BERTSOA]\n
                    mask_until = pos if marker == b"[OINAK:" else pos + len(marker)
                    break
            if mask_until > 1:
                targets[:min(n, mask_until - 1)] = -100
        y[b, :n] = targets
    return x, y


def sft_truncation_stats(units: list[bytes], seq_len: int) -> dict:
    """Measure what :func:`make_sft_batch` discards at ``seq_len``.

    ``make_sft_batch`` keeps ``unit[:seq_len + 1]``; anything beyond is never
    supervised (verse lines and the closing ``<|endoftext|>``). A body line
    counts as kept only if it lies completely inside that window.
    """
    keep = seq_len + 1
    stats = {"units": len(units), "truncated_units": 0, "body_lines": 0,
             "body_lines_lost": 0, "units_without_body": 0, "max_unit_bytes": 0}
    marker = b"[BERTSOA]\n"
    for unit in units:
        stats["max_unit_bytes"] = max(stats["max_unit_bytes"], len(unit))
        if len(unit) > keep:
            stats["truncated_units"] += 1
        start = unit.find(marker)
        if start == -1:
            continue
        pos = start + len(marker)
        end = unit.find(b"<|endoftext|>", pos)
        if end == -1:
            end = len(unit)
        total = kept = 0
        while pos < end:
            nl = unit.find(b"\n", pos, end)
            line_end = end if nl == -1 else nl + 1      # exclusive
            if line_end - pos > 1 or nl == -1:           # skip blank lines
                total += 1
                if line_end <= keep:
                    kept += 1
            pos = line_end
        stats["body_lines"] += total
        stats["body_lines_lost"] += total - kept
        if total and not kept:
            stats["units_without_body"] += 1
    return stats


def _log_sft_truncation(units: list[bytes], seq_len: int, split: str) -> dict:
    """Log :func:`sft_truncation_stats`; WARNING whenever anything is cut."""
    st = sft_truncation_stats(units, seq_len)
    if st["truncated_units"]:
        log.warning(
            "SFT seq_len=%d truncates %d/%d %s units (%.1f%%): %d/%d body lines "
            "(%.1f%%) are never supervised, %d units keep no body line "
            "(max unit = %d bytes); raise --seq-len to cover the packed units",
            seq_len, st["truncated_units"], st["units"], split,
            100.0 * st["truncated_units"] / max(1, st["units"]),
            st["body_lines_lost"], st["body_lines"],
            100.0 * st["body_lines_lost"] / max(1, st["body_lines"]),
            st["units_without_body"], st["max_unit_bytes"])
    else:
        log.info("SFT seq_len=%d covers all %d %s units (max unit = %d bytes)",
                 seq_len, st["units"], split, st["max_unit_bytes"])
    return st


@torch.no_grad()
def eval_sft(model: RetNetModel, dev_units: list[bytes], seq_len: int,
             batch_size: int, mask_header: bool, dtype: torch.dtype,
             device: torch.device) -> dict:
    was_training = model.training
    model.eval()
    try:
        total_nll = 0.0
        total_bytes = 0
        for i in range(0, len(dev_units), batch_size):
            idxs = list(range(i, min(i + batch_size, len(dev_units))))
            x, y = make_sft_batch(dev_units, idxs, seq_len, mask_header)
            x, y = x.to(device), y.to(device)
            with _amp_ctx(device, dtype):
                logits = model(x)
                nll = F.cross_entropy(
                    logits.reshape(-1, 256).float(), y.reshape(-1),
                    ignore_index=-100, reduction="sum").item()
            valid = int((y != -100).sum().item())
            total_nll += nll
            total_bytes += valid
        avg = total_nll / max(1, total_bytes)
        return {"loss": avg, "bpb": avg / math.log(2.0), "bytes": total_bytes}
    finally:
        model.train(was_training)


def run_sft(args, model: RetNetModel, device: torch.device) -> dict:
    train_units, dev_units, _ = load_bertso_units(args.bertsos_bin, args.bertsos_manifest)
    rng = random.Random(args.seed)
    _log_sft_truncation(train_units, args.seq_len, "train")
    _log_sft_truncation(dev_units, args.seq_len, "dev")

    if args.optimizer == "muon":
        opt = build_muon_optimizer(
            model, lr=args.lr, weight_decay=args.weight_decay,
            gates_on_adamw=getattr(args, "muon_gates_adamw", False))
    else:
        opt = torch.optim.AdamW(
            split_params_by_decay(model, args.weight_decay),
            lr=args.lr, betas=(0.9, 0.95))
    sched = (WSDWithWarmup(opt, args.lr, args.warmup_steps, args.max_steps, floor_lr=args.lr * 0.1)
             if args.scheduler == "wsd"
             else CosineWithWarmup(opt, args.lr, args.warmup_steps, args.max_steps, floor_lr=args.lr * 0.1))

    before = eval_sft(model, dev_units, args.seq_len, args.batch_size,
                      args.mask_header, args.dtype, device)
    log.info("SFT start: dev_bpb=%.4f (train_units=%d, dev_units=%d)",
             before["bpb"], len(train_units), len(dev_units))

    best_path = Path(args.out_dir) / "bertso_sft_best.pt"
    best_bpb = before["bpb"]
    best_step = 0
    saved_best = False

    t0 = time.monotonic()
    for step in range(1, args.max_steps + 1):
        opt.zero_grad(set_to_none=True)
        idxs = [rng.randrange(len(train_units)) for _ in range(args.batch_size)]
        x, y = make_sft_batch(
            train_units, idxs, args.seq_len, args.mask_header,
            oinak_dropout=args.oinak_dropout, rng=rng)
        if not (y != -100).any():
            log.warning("SFT step %d: all targets masked (header > seq_len=%d); "
                        "skipping update", step, args.seq_len)
            continue
        x, y = x.to(device), y.to(device)
        with _amp_ctx(device, args.dtype):
            logits = model(x)
            logits_f = logits.reshape(-1, 256).float()
            ce = F.cross_entropy(logits_f, y.reshape(-1), ignore_index=-100)
            loss = ce
            if args.z_loss > 0.0:
                valid_mask = y.reshape(-1) != -100
                if valid_mask.any():
                    z = torch.logsumexp(logits_f[valid_mask], dim=-1).square().mean()
                    loss = ce + args.z_loss * z
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(
            model.parameters(), args.grad_clip))
        check_finite_step(loss.item(), grad_norm, step=step)
        opt.step()
        sched.step()

        if args.log_every and (step % args.log_every == 0 or step == 1):
            log.info("SFT step %d/%d loss %.4f bpb %.4f lr %.2e",
                     step, args.max_steps, ce.item(), ce.item() / math.log(2.0),
                     sched.get_lr())
        if args.eval_every and step % args.eval_every == 0:
            ev = eval_sft(model, dev_units, args.seq_len, args.batch_size,
                          args.mask_header, args.dtype, device)
            is_best = ev["bpb"] < best_bpb
            if is_best:
                best_bpb = ev["bpb"]
                best_step = step
                save_checkpoint(best_path, model, opt, sched, step)
                saved_best = True
            log.info("SFT EVAL step %d: dev_bpb %.4f%s",
                     step, ev["bpb"], " (NEW BEST)" if is_best else "")

    # Persist the fine-tuned weights before the final evaluation (see src.train).
    out_path = Path(args.out_dir) / "bertso_sft.pt"
    save_checkpoint(out_path, model, opt, sched, args.max_steps)
    after = eval_sft(model, dev_units, args.seq_len, args.batch_size,
                     args.mask_header, args.dtype, device)
    if after["bpb"] < best_bpb or not saved_best:
        best_bpb = after["bpb"]
        best_step = args.max_steps
        save_checkpoint(best_path, model, opt, sched, args.max_steps)
    log.info("SFT saved to %s (best=%s @ step %d, dev_bpb=%.4f) | %.4f -> %.4f (%.1fs)",
             out_path, best_path, best_step, best_bpb,
             before["bpb"], after["bpb"], time.monotonic() - t0)
    return {
        "mode": "sft",
        "checkpoint": str(out_path),
        "best_checkpoint": str(best_path),
        "best_dev_bpb": best_bpb,
        "best_step": best_step,
        "dev_bpb_before": before["bpb"],
        "dev_bpb_after": after["bpb"],
        "steps": args.max_steps,
    }


def _completion_logprobs(model: RetNetModel, seq_bytes: bytes,
                         prompt_len: int, dtype: torch.dtype,
                         device: torch.device) -> torch.Tensor:
    """Per-byte log-probs over the completion slice ``[prompt_len:]``."""
    arr = list(seq_bytes)
    x = torch.tensor([arr[:-1]], dtype=torch.uint8, device=device)
    y = torch.tensor(arr[1:], dtype=torch.long, device=device)
    with _amp_ctx(device, dtype):
        logits = model(x)[0].float()                        # [L-1, 256]
    logp = F.log_softmax(logits, dim=-1)
    tok_logp = logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)  # [L-1]
    start = max(0, prompt_len - 1)
    return tok_logp[start:]


def run_grpo(args, model: RetNetModel, device: torch.device) -> dict:
    """GRPO / RLVR using ``compute_bertso_reward`` as a deterministic verifier."""
    prompts_pool: list[tuple[str, str]] = []
    if Path(args.bertsos_bin).exists() and Path(args.bertsos_manifest).exists():
        _, _, loaded = load_bertso_units(args.bertsos_bin, args.bertsos_manifest)
        prompts_pool.extend(loaded)
    if not prompts_pool:
        for meter, gaia in _DEFAULT_PROMPTS:
            prompts_pool.append((meter, build_bertso_prompt(meter=meter, gaia=gaia)))

    ref_model = copy.deepcopy(model).to(device).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(
        split_params_by_decay(model, args.weight_decay),
        lr=args.lr, betas=(0.9, 0.95))
    sched = CosineWithWarmup(opt, args.lr, max(1, args.warmup_steps),
                             args.max_steps, floor_lr=args.lr * 0.1)

    rng = random.Random(args.seed)
    reward_hist: list[float] = []
    best_reward = float("-inf")
    best_path = Path(args.out_dir) / "bertso_grpo_best.pt"
    t0 = time.monotonic()

    for step in range(1, args.max_steps + 1):
        # 1. Multi-prompt rollout batch in O(1) memory with cached old_logp / ref_logp
        trajs: list[tuple[bytes, int, float, torch.Tensor, torch.Tensor]] = []
        step_rewards: list[float] = []
        exact_syls: list[int] = []
        pottos = 0

        for p_idx in range(max(1, args.prompts_per_step)):
            meter, prompt_str = rng.choice(prompts_pool)
            prompt_bytes = prompt_str.encode("utf-8")
            group_seqs: list[bytes] = []
            group_rewards: list[float] = []

            for g in range(args.group_size):
                full = model.generate_bytes(
                    prompt_bytes,
                    max_new_bytes=args.max_gen_bytes,
                    temperature=args.temperature,
                    top_p=0.9,
                    seed=args.seed * 100000 + step * 1000 + p_idx * 50 + g,
                    device=device,
                )
                comp_bytes = full[len(prompt_bytes):]
                eos_idx = comp_bytes.find(b"<|endoftext|>")
                if eos_idx != -1:
                    comp_bytes = comp_bytes[:eos_idx]
                if len(comp_bytes) < 2:
                    comp_bytes = b"\n\n"
                comp_text = comp_bytes.decode("utf-8", errors="replace")
                info = compute_bertso_reward(comp_text, meter=meter)
                group_seqs.append(prompt_bytes + comp_bytes)
                group_rewards.append(info["reward"])
                step_rewards.append(info["reward"])
                exact_syls.append(info["exact_syllables"])
                pottos += int(info["has_potto"])

            g_mean = sum(group_rewards) / len(group_rewards)
            g_var = sum((r - g_mean) ** 2 for r in group_rewards) / len(group_rewards)
            g_std = math.sqrt(g_var)
            if g_std < 1e-6:
                continue  # zero variance group: skip noisy update
            for seq_b, r in zip(group_seqs, group_rewards):
                if len(seq_b) <= len(prompt_bytes):
                    continue
                adv = (r - g_mean) / (g_std + 1e-6)
                with torch.no_grad():
                    old_lp = _completion_logprobs(
                        model, seq_b, len(prompt_bytes), args.dtype, device).detach()
                    ref_lp = _completion_logprobs(
                        ref_model, seq_b, len(prompt_bytes), args.dtype, device).detach()
                trajs.append((seq_b, len(prompt_bytes), adv, old_lp, ref_lp))

        mean_r = sum(step_rewards) / max(1, len(step_rewards))
        var_r = sum((r - mean_r) ** 2 for r in step_rewards) / max(1, len(step_rewards))
        std_r = math.sqrt(var_r)
        reward_hist.append(mean_r)

        # 2. Clipped GRPO policy updates (PPO ratio clip + Schulman KL penalty)
        total_loss_val = 0.0
        if trajs:
            for _ in range(max(1, args.grpo_epochs)):
                opt.zero_grad(set_to_none=True)
                model.train()
                epoch_loss = 0.0
                for seq_b, p_len, adv, old_lp, ref_lp in trajs:
                    logp = _completion_logprobs(model, seq_b, p_len, args.dtype, device)
                    ratio = (logp - old_lp).clamp(-10.0, 10.0).exp()
                    surr1 = ratio * adv
                    surr2 = ratio.clamp(1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv
                    pg = -torch.minimum(surr1, surr2).mean()
                    ratio_ref = ref_lp - logp
                    kl = (ratio_ref.clamp(-10.0, 10.0).exp() - ratio_ref - 1.0).mean()
                    loss_t = (pg + args.beta_kl * kl) / len(trajs)
                    loss_t.backward()
                    epoch_loss += loss_t.item()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()
                total_loss_val = epoch_loss
        sched.step()

        if mean_r > best_reward:
            best_reward = mean_r
            save_checkpoint(best_path, model, opt, sched, step)

        if args.log_every and (step % args.log_every == 0 or step == 1):
            log.info("GRPO step %d/%d reward=%.2f (std=%.2f) exact_syl=%.1f potto=%d/%d trajs=%d loss=%.4f",
                     step, args.max_steps, mean_r, std_r,
                     sum(exact_syls) / max(1, len(exact_syls)),
                     pottos, len(step_rewards), len(trajs), total_loss_val)

    out_path = Path(args.out_dir) / "bertso_grpo.pt"
    save_checkpoint(out_path, model, opt, sched, args.max_steps)
    log.info("GRPO saved to %s (best=%s, reward=%.2f) | %.2f -> %.2f (%.1fs)",
             out_path, best_path, best_reward,
             reward_hist[0], reward_hist[-1], time.monotonic() - t0)
    return {
        "mode": "grpo",
        "checkpoint": str(out_path),
        "best_checkpoint": str(best_path),
        "best_reward": best_reward,
        "reward_first": reward_hist[0],
        "reward_last": reward_hist[-1],
        "steps": args.max_steps,
    }


def run_rft(args, model: RetNetModel, device: torch.device) -> dict:
    """RFT / STaR: generate with O(1) guided decoder, filter by calibrated verifier, SFT."""
    train_units, dev_units, prompts_pool = load_bertso_units(
        args.bertsos_bin, args.bertsos_manifest)
    if not prompts_pool:
        for meter, gaia in _DEFAULT_PROMPTS:
            prompts_pool.append((meter, build_bertso_prompt(meter=meter, gaia=gaia)))

    rng = random.Random(args.seed)
    accepted_units: list[bytes] = []
    rewards_all: list[float] = []
    t0 = time.monotonic()

    log.info("RFT sampling %d prompts (candidates=%d)...",
             args.rft_samples, args.rft_candidates)
    for i in range(args.rft_samples):
        meter, prompt_str = rng.choice(prompts_pool)
        res = generate_guided_bertso(
            model, prompt_str, meter=meter,
            num_candidates=args.rft_candidates,
            temperature=args.temperature, top_p=0.9,
            plan_oinak=True, seed=args.seed * 10000 + i, device=device)
        rewards_all.append(res["reward"])
        if _rft_accepts(res, min_reward=args.rft_min_reward,
                        allow_invalid=args.rft_allow_invalid):
            rw = extract_rhyme_words(res["lines"], even_only=True)
            oinak_line = f"[OINAK: {', '.join(rw)}]\n" if rw else ""
            full_txt = f"{prompt_str}{oinak_line}[BERTSOA]\n{res['text']}\n\n<|endoftext|>\n\n"
            accepted_units.append(full_txt.encode("utf-8"))

    pass_rate = len(accepted_units) / max(1, args.rft_samples)
    mean_r = sum(rewards_all) / max(1, len(rewards_all))
    log.info("RFT collected %d/%d accepted stanzas (pass_rate=%.1f%%, mean_reward=%.2f)",
             len(accepted_units), args.rft_samples, 100.0 * pass_rate, mean_r)

    before = eval_sft(model, dev_units, args.seq_len, args.batch_size,
                      args.mask_header, args.dtype, device)
    best_path = Path(args.out_dir) / "bertso_rft_best.pt"
    out_path = Path(args.out_dir) / "bertso_rft.pt"

    if args.optimizer == "muon":
        opt = build_muon_optimizer(
            model, lr=args.lr, weight_decay=args.weight_decay,
            gates_on_adamw=getattr(args, "muon_gates_adamw", False))
    else:
        opt = torch.optim.AdamW(
            split_params_by_decay(model, args.weight_decay),
            lr=args.lr, betas=(0.9, 0.95))
    sched = CosineWithWarmup(opt, args.lr, max(1, args.warmup_steps),
                             max(1, args.max_steps), floor_lr=args.lr * 0.1)

    best_bpb = before["bpb"]
    saved_best = False
    if accepted_units:
        for step in range(1, args.max_steps + 1):
            opt.zero_grad(set_to_none=True)
            # Mix 50% verified RFT self-generated stanzas + 50% gold train stanzas
            n_rft = max(1, args.batch_size // 2)
            n_gold = args.batch_size - n_rft
            rft_batch = [accepted_units[rng.randrange(len(accepted_units))]
                         for _ in range(n_rft)]
            gold_batch = [train_units[rng.randrange(len(train_units))]
                          for _ in range(n_gold)]
            mix = rft_batch + gold_batch
            x, y = make_sft_batch(mix, list(range(len(mix))), args.seq_len, args.mask_header)
            if not (y != -100).any():
                log.warning("RFT step %d: all targets masked (header > seq_len=%d); "
                            "skipping update", step, args.seq_len)
                continue
            x, y = x.to(device), y.to(device)
            with _amp_ctx(device, args.dtype):
                logits = model(x)
                logits_f = logits.reshape(-1, 256).float()
                ce = F.cross_entropy(logits_f, y.reshape(-1), ignore_index=-100)
                loss = ce
                if args.z_loss > 0.0:
                    valid_mask = y.reshape(-1) != -100
                    if valid_mask.any():
                        z = torch.logsumexp(logits_f[valid_mask], dim=-1).square().mean()
                        loss = ce + args.z_loss * z
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.grad_clip))
            check_finite_step(loss.item(), grad_norm, step=step)
            opt.step()
            sched.step()

            if args.log_every and (step % args.log_every == 0 or step == 1):
                log.info("RFT step %d/%d loss %.4f bpb %.4f lr %.2e",
                         step, args.max_steps, ce.item(), ce.item() / math.log(2.0),
                         sched.get_lr())
            if args.eval_every and step % args.eval_every == 0:
                ev = eval_sft(model, dev_units, args.seq_len, args.batch_size,
                              args.mask_header, args.dtype, device)
                if ev["bpb"] < best_bpb:
                    best_bpb = ev["bpb"]
                    save_checkpoint(best_path, model, opt, sched, step)
                    saved_best = True
                log.info("RFT EVAL step %d: dev_bpb %.4f", step, ev["bpb"])
    else:
        log.warning("RFT: 0 accepted stanzas (pass_rate=0%%); keeping SFT weights unchanged.")

    # Persist the fine-tuned weights before the final evaluation (see src.train).
    save_checkpoint(out_path, model, opt, sched, args.max_steps)
    after = eval_sft(model, dev_units, args.seq_len, args.batch_size,
                     args.mask_header, args.dtype, device)
    if after["bpb"] < best_bpb or not saved_best:
        best_bpb = after["bpb"]
        save_checkpoint(best_path, model, opt, sched, args.max_steps)
    log.info("RFT saved to %s (best=%s) | dev_bpb %.4f -> %.4f (%.1fs)",
             out_path, best_path, before["bpb"], after["bpb"], time.monotonic() - t0)
    return {
        "mode": "rft",
        "checkpoint": str(out_path),
        "best_checkpoint": str(best_path),
        "accepted": len(accepted_units),
        "sampled": args.rft_samples,
        "pass_rate": pass_rate,
        "mean_sample_reward": mean_r,
        "dev_bpb_before": before["bpb"],
        "dev_bpb_after": after["bpb"],
        "steps": args.max_steps,
    }


def _parse_dtype(s: str) -> torch.dtype:
    return {"bf16": torch.bfloat16, "float32": torch.float32,
            "fp32": torch.float32}[s.lower()]


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", default="sft", choices=["sft", "rft", "grpo"])
    ap.add_argument("--base-checkpoint", default=None,
                    help="base model checkpoint (sft mode)")
    ap.add_argument("--sft-checkpoint", default=None,
                    help="SFT checkpoint (rft / grpo modes)")
    ap.add_argument("--from-scratch", action="store_true",
                    help="allow running without a prior checkpoint (smoke tests only)")
    ap.add_argument("--bertsos-bin", default="data/bertsos.bin")
    ap.add_argument("--bertsos-manifest", default="data/bertsos_manifest.jsonl")
    ap.add_argument("--out-dir", default="data/checkpoints_bertso")
    # architecture
    ap.add_argument("--hidden-dim", type=int, default=768)
    ap.add_argument("--num-layers", type=int, default=12)
    ap.add_argument("--num-heads", type=int, default=12)
    ap.add_argument("--ffn-dim", type=int, default=1792)
    ap.add_argument("--input-layer", default="bits", choices=["bits", "embedding"])
    ap.add_argument("--retention-mode", default="fixed", choices=["fixed", "gated", "delta"])
    ap.add_argument("--no-qk-norm", dest="qk_norm", action="store_false")
    ap.add_argument("--qk-norm-pre-rope", action="store_true",
                    help="opt-in: apply QK-Norm before RoPE (must match base checkpoint)")
    ap.add_argument("--chunk-size", type=int, default=128)
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--dtype", type=_parse_dtype, default=torch.bfloat16)
    # training
    ap.add_argument("--seq-len", type=int, default=1536,
                    help="bytes kept per packed unit (unit[:seq_len+1]); the "
                         "current pack has header p50=388 B, unit p99=1073 B: "
                         "512 drops 44.7%% of verse lines, 1536 drops 0.2%%")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--z-loss", type=float, default=1e-4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--optimizer", default="adamw", choices=["adamw", "muon"])
    ap.add_argument("--muon-gates-adamw", action="store_true",
                    help="opt-in: with --optimizer muon, train decay_proj/beta_proj with AdamW")
    ap.add_argument("--scheduler", default="cosine", choices=["cosine", "wsd"])
    ap.add_argument("--no-mask-header", dest="mask_header", action="store_false")
    ap.add_argument("--oinak-dropout", type=float, default=0.0,
                    help="probability of dropping [OINAK:] during SFT so pure prompts stay in-distribution")
    # RFT (STaR)
    ap.add_argument("--rft-samples", type=int, default=64,
                    help="guided stanzas generated for RFT filtering")
    ap.add_argument("--rft-candidates", type=int, default=8,
                    help="O(1) line candidates per verse during RFT generation")
    ap.add_argument("--rft-min-reward", type=float, default=6.0,
                    help="minimum reward floor required alongside is_valid_bertso for RFT acceptance")
    ap.add_argument("--rft-allow-invalid", action="store_true",
                    help="accept stanzas meeting --rft-min-reward even if is_valid_bertso is False")
    # GRPO
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--prompts-per-step", type=int, default=4,
                    help="distinct prompts accumulated per GRPO optimizer step")
    ap.add_argument("--grpo-epochs", type=int, default=2,
                    help="clipped policy update passes per rollout batch")
    ap.add_argument("--clip-eps", type=float, default=0.2,
                    help="PPO/GRPO probability ratio clipping epsilon")
    ap.add_argument("--max-gen-bytes", type=int, default=420)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--beta-kl", type=float, default=0.04)
    # execution
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    ckpt_in = args.sft_checkpoint if args.mode in ("rft", "grpo") else args.base_checkpoint
    if not ckpt_in and not args.from_scratch:
        ap.error("provide --base-checkpoint / --sft-checkpoint or --from-scratch for smoke")

    torch.manual_seed(args.seed)
    device = (torch.device("cpu") if args.cpu else
              (torch.device("cuda") if torch.cuda.is_available()
               else torch.device("cpu")))
    cfg = ModelConfig(
        hidden_dim=args.hidden_dim, num_layers=args.num_layers,
        num_heads=args.num_heads, ffn_dim=args.ffn_dim,
        max_seq_len=max(args.seq_len, args.max_gen_bytes + 256),
        use_chunkwise=True, chunk_size=args.chunk_size,
        input_layer=args.input_layer, retention_mode=args.retention_mode,
        qk_norm=args.qk_norm, qk_norm_pre_rope=args.qk_norm_pre_rope)
    model = build_model(cfg).to(device)
    if args.gradient_checkpointing:
        model.gradient_checkpointing = True
    if ckpt_in:
        ckpt = load_checkpoint(ckpt_in)
        model.load_state_dict(ckpt["model"])
        log.info("loaded weights from %s", ckpt_in)

    if args.mode == "grpo":
        res = run_grpo(args, model, device)
    elif args.mode == "rft":
        res = run_rft(args, model, device)
    else:
        res = run_sft(args, model, device)
    log.info("Phase 3 summary: %s", json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
