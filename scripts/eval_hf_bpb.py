#!/usr/bin/env python3
"""External Hugging Face CausalLM evaluator (BPB + Bertso validity upper bound).

Evaluates any Hugging Face ``AutoModelForCausalLM`` (e.g. ``HiTZ/Latxa-Qwen3.5-2B``)
on the EXACT same evaluation benchmarks used for RETNET-EUS:
  1. **Stratified bits/byte (BPB)** on ``corpus_dev.bin`` + ``manifest_dev.jsonl``
     + ``split_stats.json`` using the identical deterministic window sampling
     as :class:`src.evalstrat.StratifiedDevEvaluator`.
  2. **Bertso formal validity & diversity** on the frozen prompt JSON exported
     by ``scripts/eval_bertso_suite.py``, scored with the exact same
     :func:`src.bertso_decode.compute_bertso_reward` and
     :func:`src.bertso_eval.aggregate_bertso_results`.

Note on contamination: external pretrained models (including the Latxa family)
may have observed portions of Basque Wikipedia, EusCrawl, or Latxa v2 during
pretraining. Report their BPB explicitly as an external *upper bound* rather
than an uncontaminated from-scratch comparison.

Usage (HPC H100):
    .venv/bin/python scripts/eval_hf_bpb.py \
        --model HiTZ/Latxa-Qwen3.5-2B \
        --dev-bin data/corpus/latxa_open/corpus_dev.bin \
        --dev-manifest data/corpus/latxa_open/manifest_dev.jsonl \
        --split-stats data/corpus/latxa_open/split_stats.json \
        --prompts-file data/eval/bertso_prompts_100.json \
        --json-out data/eval/latxa_qwen35_2b.json
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.bertso_decode import METER_PATTERNS, compute_bertso_reward  # noqa: E402
from src.bertso_eval import METER_DISPLAY, aggregate_bertso_results  # noqa: E402
from src.evalstrat import StratifiedDevEvaluator  # noqa: E402

_FEW_SHOT_EXAMPLE = (
    "Adibidea (Zortziko handia, 8 lerro, 10/8 silaba, lerro bikoitietan errima, pottorik gabe):\n"
    "Gaia: Aspaldiko lagunak plazan elkartu zarete.\n"
    "Bertsoa:\n"
    "Lagun zaharrak bildu dira gaur\n"
    "plazara bertso kantari,\n"
    "gazte denborak gogoan hartuz\n"
    "ibili ginen dantzari,\n"
    "urteak joan dira eta orain\n"
    "bakoitza bere gidari,\n"
    "baina plazak deitzen gaitu berriz\n"
    "elkarren lagun zaindari.\n"
)


def _trim_utf8_window(raw: bytes) -> str:
    """Trim partial UTF-8 bytes at window edges and decode cleanly."""
    start = 0
    while start < len(raw) and (raw[start] & 0xC0) == 0x80:
        start += 1
    end = len(raw)
    while end > start:
        try:
            return raw[start:end].decode("utf-8")
        except UnicodeDecodeError:
            end -= 1
    return ""


def _score_token_ids_nll(
    model,
    input_ids: torch.Tensor,
    max_ctx: int,
    device: torch.device,
    autocast_dtype: torch.dtype | None = None,
) -> tuple[float, int]:
    """Compute total NLL (nats) over ``input_ids[0, 1:]`` using sliding windows if needed.

    Returns ``(total_nll_nats, scored_token_count)``.
    """
    seq_len = int(input_ids.shape[1])
    if seq_len < 2:
        return 0.0, 0
    stride = max(1, max_ctx // 2)
    total_nll = 0.0
    total_scored = 0
    prev_end = 0

    for begin in range(0, seq_len, stride):
        end = min(begin + max_ctx, seq_len)
        if end - begin < 2:
            break
        chunk = input_ids[:, begin:end].to(device)
        ctx = (torch.autocast(device_type=("cuda" if device.type == "cuda" else "cpu"),
                              dtype=autocast_dtype)
               if autocast_dtype is not None else torch.no_grad())
        with ctx:
            out = model(chunk)
            logits = out.logits if hasattr(out, "logits") else out
        # Next-token shift: logits[:, t] predicts chunk[:, t + 1] (global index begin + t + 1)
        shift_logits = logits[0, :-1].float()
        shift_targets = chunk[0, 1:].clone()
        # Mask positions already scored in a previous overlapping window
        if prev_end > begin + 1:
            mask_n = min(shift_targets.shape[0], prev_end - (begin + 1))
            shift_targets[:mask_n] = -100
        valid = int((shift_targets != -100).sum().item())
        if valid > 0:
            nll = F.cross_entropy(
                shift_logits, shift_targets, ignore_index=-100, reduction="sum").item()
            total_nll += float(nll)
            total_scored += valid
        prev_end = end
        if end >= seq_len:
            break
    return total_nll, total_scored


@torch.no_grad()
def evaluate_causal_lm_bpb(
    model,
    tokenizer,
    dev_bin: str | Path,
    dev_manifest: str | Path,
    weights: dict[str, float] | None = None,
    byte_window: int = 16384,
    windows_per_estratum: int = 16,
    max_ctx: int = 4096,
    seed: int = 20260828,
    device: torch.device | None = None,
    autocast_dtype: torch.dtype | None = None,
) -> dict:
    """Evaluate exact UTF-8 bits/byte on the same stratified windows as RETNET-EUS."""
    ev = StratifiedDevEvaluator(
        dev_bin=dev_bin,
        manifest_dev=dev_manifest,
        weights=weights,
        seq_len=byte_window,
        windows_per_estratum=windows_per_estratum,
        seed=seed,
    )
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

    was_training = getattr(model, "training", False)
    if hasattr(model, "eval"):
        model.eval()
    try:
        per: dict[str, dict] = {}
        for est in sorted(ev.spans):
            est_salt = zlib.crc32(est.encode("utf-8")) & 0x7FFFFFFF
            rng = np.random.default_rng(seed + est_salt)
            tot_nll = 0.0
            tot_bytes = 0
            tot_tokens = 0
            got = 0
            attempts = 0
            while got < windows_per_estratum and attempts < 4 * windows_per_estratum:
                attempts += 1
                w = ev._window(rng, est)
                if w is None or len(w) < byte_window + 1:
                    continue
                text = _trim_utf8_window(bytes(w))
                if len(text) < 16:
                    continue
                enc = tokenizer(text, add_special_tokens=False, return_tensors="pt")
                ids = enc["input_ids"]
                if ids.shape[1] < 2:
                    continue
                nll, n_toks = _score_token_ids_nll(
                    model, ids, max_ctx=max_ctx, device=device,
                    autocast_dtype=autocast_dtype)
                if n_toks <= 0:
                    continue
                # Denominator: exact UTF-8 bytes of the scored suffix (excluding token 0)
                first_tok_bytes = len(
                    tokenizer.decode(ids[0, :1].tolist(), skip_special_tokens=False).encode("utf-8"))
                scored_bytes = max(1, len(text.encode("utf-8")) - first_tok_bytes)
                tot_nll += nll
                tot_bytes += scored_bytes
                tot_tokens += n_toks
                got += 1
            if tot_bytes <= 0:
                continue
            loss_per_byte = tot_nll / tot_bytes
            per[est] = {
                "loss_nats_per_byte": round(loss_per_byte, 6),
                "bpb": round(loss_per_byte / math.log(2.0), 6),
                "bytes_per_token": round(tot_bytes / max(1, tot_tokens), 4),
                "scored_bytes": tot_bytes,
                "ventanas": got,
            }
        agg = sum(ev.weights.get(e, 0.0) * d["bpb"] for e, d in per.items())
        return {
            "por_estrato": per,
            "bpb_agregado": round(agg, 6),
            "pesos": ev.weights,
            "contamination_note": (
                "External pretrained models may have seen parts of Wikipedia/EusCrawl/Latxa v2 "
                "during pretraining; interpret BPB as an external upper bound."
            ),
        }
    finally:
        if hasattr(model, "train"):
            model.train(was_training)


def _format_hf_bertso_prompt(meter: str, gaia: str, few_shot: bool = True) -> str:
    """Build a clear Basque instruction prompt specifying meter, line count, and rhyme rules."""
    pattern = METER_PATTERNS[meter]
    display = METER_DISPLAY.get(meter, meter)
    syl_desc = "/".join(str(x) for x in pattern[:2]) if len(set(pattern)) > 1 else str(pattern[0])
    parts = [
        "Idatzi euskarazko bertso bat soilik (azalpenik eta izenbururik gabe).",
        f"Neurria: {display}.",
        f"Lerro kopurua: {len(pattern)} lerro zehatz ({syl_desc} silaba).",
        "Lerro bikoitiek errima egin behar dute, pottorik gabe (errima-hitza errepikatu gabe).",
    ]
    if few_shot:
        parts.append("\n" + _FEW_SHOT_EXAMPLE)
    parts.append(f"Gaia: {gaia}\nBertsoa:\n")
    return "\n".join(parts)


def _clean_hf_stanza(raw_completion: str, expected_lines: int) -> str:
    """Strip markdown fences or trailing commentary to isolate the first stanza."""
    txt = raw_completion.strip()
    txt = re.sub(r"^```[a-zA-Z]*\s*", "", txt)
    txt = re.sub(r"\s*```.*$", "", txt, flags=re.S)
    # Keep up to the first blank line once we have at least 4 non-empty lines
    lines: list[str] = []
    for raw_ln in txt.splitlines():
        ln = raw_ln.strip()
        if not ln:
            if len(lines) >= 4:
                break
            continue
        # Strip accidental numbering like "1. " or "- "
        ln = re.sub(r"^(?:\d+[.)]\s+|[-*]\s+)", "", ln).strip()
        if ln:
            lines.append(ln)
        if len(lines) >= expected_lines:
            break
    return "\n".join(lines)


@torch.no_grad()
def evaluate_causal_lm_bertsos(
    model,
    tokenizer,
    prompts: list[dict],
    few_shot: bool = True,
    max_new_tokens: int = 160,
    temperature: float = 0.8,
    top_p: float = 0.9,
    seed: int = 0,
    device: torch.device | None = None,
) -> dict:
    """Generate and score bertsos on the exact frozen prompt benchmark."""
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

    was_training = getattr(model, "training", False)
    if hasattr(model, "eval"):
        model.eval()
    try:
        records: list[dict] = []
        eos_id = getattr(tokenizer, "eos_token_id", None)
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = eos_id

        for item in prompts:
            pid = int(item["prompt_id"])
            meter = item["meter"]
            gaia = str(item.get("gaia", ""))
            n_lines = int(item.get("num_lines", len(METER_PATTERNS[meter])))
            prompt_txt = _format_hf_bertso_prompt(meter, gaia, few_shot=few_shot)
            torch.manual_seed(seed + pid)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed + pid)

            enc = tokenizer(prompt_txt, return_tensors="pt")
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)

            t0 = time.perf_counter()
            gen_kwargs = {
                "max_new_tokens": max_new_tokens,
                "do_sample": temperature > 0.0,
                "pad_token_id": pad_id,
            }
            if temperature > 0.0:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = top_p
            if eos_id is not None:
                gen_kwargs["eos_token_id"] = eos_id
            if attention_mask is not None:
                gen_kwargs["attention_mask"] = attention_mask

            out_ids = model.generate(input_ids, **gen_kwargs)
            elapsed = time.perf_counter() - t0
            new_ids = out_ids[0, input_ids.shape[1]:].tolist()
            raw_comp = tokenizer.decode(new_ids, skip_special_tokens=True)
            stanza = _clean_hf_stanza(raw_comp, expected_lines=n_lines)
            rew = compute_bertso_reward(stanza, meter=meter)
            ev = rew.get("eval") or {}
            records.append({
                "prompt_id": pid,
                "meter": meter,
                "gaia": gaia,
                "text": stanza,
                "reward": rew["reward"],
                "exact_syllables": rew["exact_syllables"],
                "total_lines": rew["total_lines"],
                "valid_rhyme": rew["valid_rhyme"],
                "all_rhyme": rew["all_rhyme"],
                "rich_rhyme": rew["rich_rhyme"],
                "suffixal_rhyme": rew["suffixal_rhyme"],
                "has_potto": rew["has_potto"],
                "morph_potto": rew["morph_potto"],
                "cesura_acc": rew["cesura_acc"],
                "repetition_ratio": rew["repetition_ratio"],
                "is_valid_bertso": rew["is_valid_bertso"],
                "is_strict_valid_bertso": rew["is_strict_valid_bertso"],
                "rhyme_words": ev.get("rhyme_words", []),
                "elapsed_s": round(elapsed, 4),
            })

        summary = aggregate_bertso_results(records)
        summary["mode"] = "hf_few_shot" if few_shot else "hf_zero_shot"
        return {"summary": summary, "samples": records}
    finally:
        if hasattr(model, "train"):
            model.train(was_training)


def _score_completion_nll(
    model,
    tokenizer,
    prefix: str,
    completion: str,
    max_ctx: int,
    device: torch.device,
    autocast_dtype: torch.dtype | None = None,
) -> tuple[float, int, int]:
    """Compute NLL (nats) strictly over ``completion`` conditioned on ``prefix``.

    Returns ``(nll_nats, scored_tokens, completion_utf8_bytes)``. Both the
    unconditional (``Bertsoa:\\n``) and topic-conditioned
    (``Gaia: ...\\nBertsoa:\\n``) prefixes end with a newline so the completion
    token span is aligned.
    """
    comp = completion.strip()
    if not comp:
        return 0.0, 0, 0
    pref_ids = tokenizer(prefix, add_special_tokens=False, return_tensors="pt")["input_ids"]
    full_ids = tokenizer(prefix + comp, add_special_tokens=False, return_tensors="pt")["input_ids"]
    pref_len = int(pref_ids.shape[1])
    full_len = int(full_ids.shape[1])
    if full_len < 2 or full_len <= pref_len:
        return 0.0, 0, 0
    if full_len > max_ctx:
        # Keep the full completion and as much prefix tail as fits in max_ctx
        drop = full_len - max_ctx
        full_ids = full_ids[:, drop:]
        pref_len = max(0, pref_len - drop)
        full_len = int(full_ids.shape[1])
    chunk = full_ids.to(device)
    ctx = (torch.autocast(device_type=("cuda" if device.type == "cuda" else "cpu"),
                          dtype=autocast_dtype)
           if autocast_dtype is not None else torch.no_grad())
    with ctx:
        out = model(chunk)
        logits = out.logits if hasattr(out, "logits") else out
    shift_logits = logits[0, :-1].float()
    shift_targets = chunk[0, 1:].clone()
    # Mask prefix target positions: target index i corresponds to token i + 1
    mask_prefix = max(0, pref_len - 1)
    if mask_prefix > 0:
        shift_targets[:mask_prefix] = -100
    valid = int((shift_targets != -100).sum().item())
    if valid <= 0:
        return 0.0, 0, 0
    nll = float(F.cross_entropy(
        shift_logits, shift_targets, ignore_index=-100, reduction="sum").item())
    return nll, valid, len(comp.encode("utf-8"))


@torch.no_grad()
def score_bertsos_semantic(
    model,
    tokenizer,
    samples: list[dict],
    max_ctx: int = 2048,
    device: torch.device | None = None,
    autocast_dtype: torch.dtype | None = None,
) -> dict:
    """Layer-B external semantic scorer: Basque fluency + topic relevance (PMI).

    For each generated bertso sample (with ``text`` and optional ``gaia``):
      - ``fluency_bpb``: NLL_ext(bertso | "Bertsoa:\\n") in bits/UTF-8 byte
        (lower = more fluent, grammatical Basque under the external model).
      - ``cond_bpb``: NLL_ext(bertso | "Gaia: <gaia>\\nBertsoa:\\n") in bits/byte.
      - ``pmi_gaia_bpb``: ``fluency_bpb - cond_bpb`` (> 0 indicates genuine
        topic alignment with ``[GAIA]``; <= 0 indicates generic/off-topic text).
    """
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

    was_training = getattr(model, "training", False)
    if hasattr(model, "eval"):
        model.eval()
    try:
        scored: list[dict] = []
        ln2 = math.log(2.0)
        for item in samples:
            text = str(item.get("text", "")).strip()
            gaia = str(item.get("gaia") or "").strip()
            if not text:
                continue
            nll_u, tok_u, n_bytes = _score_completion_nll(
                model, tokenizer, "Bertsoa:\n", text, max_ctx, device, autocast_dtype)
            if tok_u <= 0 or n_bytes <= 0:
                continue
            fluency_bpb = (nll_u / n_bytes) / ln2
            rec: dict = {
                "prompt_id": item.get("prompt_id"),
                "meter": item.get("meter"),
                "bytes": n_bytes,
                "fluency_bpb": round(fluency_bpb, 4),
            }
            if gaia:
                nll_c, tok_c, _ = _score_completion_nll(
                    model, tokenizer, f"Gaia: {gaia}\nBertsoa:\n", text,
                    max_ctx, device, autocast_dtype)
                if tok_c > 0:
                    cond_bpb = (nll_c / n_bytes) / ln2
                    pmi_bits = (nll_u - nll_c) / ln2
                    rec["cond_bpb"] = round(cond_bpb, 4)
                    rec["pmi_gaia_bpb"] = round(fluency_bpb - cond_bpb, 4)
                    rec["pmi_gaia_bits"] = round(pmi_bits, 4)
            scored.append(rec)

        if not scored:
            return {"summary": {"n": 0}, "samples": []}
        with_gaia = [r for r in scored if "pmi_gaia_bpb" in r]
        summary: dict = {
            "n": len(scored),
            "mean_fluency_bpb": round(
                sum(r["fluency_bpb"] for r in scored) / len(scored), 4),
        }
        if with_gaia:
            summary["n_with_gaia"] = len(with_gaia)
            summary["mean_cond_bpb"] = round(
                sum(r["cond_bpb"] for r in with_gaia) / len(with_gaia), 4)
            summary["mean_pmi_gaia_bpb"] = round(
                sum(r["pmi_gaia_bpb"] for r in with_gaia) / len(with_gaia), 4)
            summary["mean_pmi_gaia_bits"] = round(
                sum(r["pmi_gaia_bits"] for r in with_gaia) / len(with_gaia), 4)
            summary["positive_pmi_rate"] = round(
                sum(1 for r in with_gaia if r["pmi_gaia_bpb"] > 0.0) / len(with_gaia), 4)
        return {"summary": summary, "samples": scored}
    finally:
        if hasattr(model, "train"):
            model.train(was_training)


def _parse_dtype(s: str) -> torch.dtype:
    return {"bf16": torch.bfloat16, "fp16": torch.float16,
            "fp32": torch.float32, "float32": torch.float32}[s.lower()]


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True,
                    help="HF model ID (e.g. HiTZ/Latxa-Qwen3.5-2B) or local path")
    ap.add_argument("--dtype", type=_parse_dtype, default=torch.bfloat16)
    ap.add_argument("--trust-remote-code", action="store_true")
    # BPB evaluation
    ap.add_argument("--skip-bpb", action="store_true")
    ap.add_argument("--dev-bin", default="data/corpus/latxa_open/corpus_dev.bin")
    ap.add_argument("--dev-manifest", default="data/corpus/latxa_open/manifest_dev.jsonl")
    ap.add_argument("--split-stats", default="data/corpus/latxa_open/split_stats.json")
    ap.add_argument("--byte-window", type=int, default=16384)
    ap.add_argument("--windows-per-estratum", type=int, default=16)
    ap.add_argument("--max-ctx", type=int, default=4096)
    # Bertso generation upper bound
    ap.add_argument("--prompts-file", default=None,
                    help="frozen JSON prompt benchmark exported by eval_bertso_suite.py")
    ap.add_argument("--zero-shot", action="store_true",
                    help="disable the 1-shot Basque bertso example")
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.9)
    # Layer-B external semantic scorer on an existing suite JSON report
    ap.add_argument("--score-suite-json", default=None,
                    help="score generated samples in a suite_*.json report for "
                         "external Basque fluency (bpb) and topic relevance (PMI_gaia)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--json-out", default=None)
    return ap


def main(argv: list[str] | None = None) -> None:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "eval_hf_bpb.py requires 'transformers' (Apache-2.0): "
            "pip install transformers accelerate"
        ) from exc

    device = (torch.device("cpu") if args.cpu else
              (torch.device("cuda") if torch.cuda.is_available()
               else torch.device("cpu")))
    load_dtype = torch.float32 if device.type == "cpu" else args.dtype

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=args.trust_remote_code)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=load_dtype,
            trust_remote_code=args.trust_remote_code).to(device)
    except ValueError:
        # Multimodal backbones (e.g. HiTZ/Latxa-Qwen3.5-2B) expose text logits via ImageTextToText
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(
            args.model, torch_dtype=load_dtype,
            trust_remote_code=args.trust_remote_code).to(device)
    model.eval()

    report: dict = {"model": args.model, "device": str(device), "dtype": str(load_dtype)}

    if not args.skip_bpb:
        weights = None
        if args.split_stats and Path(args.split_stats).exists():
            stats = json.loads(Path(args.split_stats).read_text(encoding="utf-8"))
            weights = stats.get("weights")
        bpb_res = evaluate_causal_lm_bpb(
            model, tokenizer,
            dev_bin=args.dev_bin,
            dev_manifest=args.dev_manifest,
            weights=weights,
            byte_window=args.byte_window,
            windows_per_estratum=args.windows_per_estratum,
            max_ctx=args.max_ctx,
            device=device,
            autocast_dtype=(load_dtype if device.type == "cuda" else None),
        )
        report["bpb"] = bpb_res
        print(f"[HF BPB] {args.model}: aggregate={bpb_res['bpb_agregado']:.4f} bpb")
        for est, d in bpb_res["por_estrato"].items():
            print(f"  - {est:>12}: {d['bpb']:.4f} bpb ({d['bytes_per_token']:.2f} B/tok)")

    if args.prompts_file:
        prompts = json.loads(Path(args.prompts_file).read_text(encoding="utf-8"))
        bertso_res = evaluate_causal_lm_bertsos(
            model, tokenizer, prompts,
            few_shot=not args.zero_shot,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
            device=device,
        )
        report["bertso"] = bertso_res["summary"]
        report["bertso_samples"] = bertso_res["samples"]
        s = bertso_res["summary"]
        d = s["diversity"]
        print(
            f"[HF BERTSO ({s['mode']})] valid={100*s['valid_bertso_rate']:5.1f}% "
            f"(strict={100*s['strict_valid_bertso_rate']:5.1f}%) | "
            f"syl_acc={100*s['line_syllable_acc']:5.1f}% | "
            f"rhyme={100*s['valid_rhyme_rate']:5.1f}% (all={100*s['all_rhyme_rate']:4.1f}%) | "
            f"potto={100*s['potto_rate']:4.1f}% | "
            f"rew={s['mean_reward']:5.2f} | d2={d['distinct_2']:.3f}"
        )

    if args.score_suite_json:
        suite_payload = json.loads(Path(args.score_suite_json).read_text(encoding="utf-8"))
        suite_samples = suite_payload.get("samples", {})
        if isinstance(suite_samples, list):
            suite_samples = {"default": suite_samples}
        sem_out: dict = {}
        for mode_name, mode_samples in suite_samples.items():
            sem_res = score_bertsos_semantic(
                model, tokenizer, mode_samples,
                max_ctx=args.max_ctx, device=device,
                autocast_dtype=(load_dtype if device.type == "cuda" else None),
            )
            sem_out[mode_name] = sem_res
            sm = sem_res["summary"]
            if sm.get("n", 0) > 0:
                print(
                    f"[HF SEMANTIC {mode_name:>6}] n={sm['n']} | "
                    f"fluency={sm['mean_fluency_bpb']:.4f} bpb | "
                    f"cond={sm.get('mean_cond_bpb', float('nan')):.4f} bpb | "
                    f"PMI_gaia={sm.get('mean_pmi_gaia_bpb', float('nan')):+.4f} bpb "
                    f"({sm.get('mean_pmi_gaia_bits', float('nan')):+.2f} bits, "
                    f"pos={100*sm.get('positive_pmi_rate', 0.0):.1f}%)"
                )
        report["semantic_suite"] = {m: r["summary"] for m, r in sem_out.items()}
        report["semantic_suite_samples"] = {m: r["samples"] for m, r in sem_out.items()}

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved external evaluation report to {out_p}")


if __name__ == "__main__":
    main()
