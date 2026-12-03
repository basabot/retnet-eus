#!/usr/bin/env python3
"""Phase 3 Evaluation Suite: Pure LM vs Chain-of-Rhyme [OINAK] vs Hybrid O(1).

Implements the headline evaluation protocol inspired by:
  - *LLMs Got Rhythm?* (pure LM vs hybrid verifier-guided valid poem rate),
  - *Language Models are Lazy Poets* (distinct-n, rhyme & pairwise Jaccard diversity),
  - *What's the plan?* (isolating explicit ``[OINAK]`` planning at small scale).

Generates or loads a frozen benchmark of ``(meter, gaia)`` prompts sampled from
the deterministic BDB dev split (``crc32(id) % 10 == 0``) so 5.3M, 85M, and
external models (e.g. ``HiTZ/Latxa-Qwen3.5-2B`` via ``scripts/eval_hf_bpb.py``)
are compared on the exact same prompts.

Usage:
    # Export a frozen 100-prompt benchmark JSON (25 x 4 main meters):
    .venv/bin/python scripts/eval_bertso_suite.py --export-prompts data/eval/bertso_prompts_100.json

    # Run all 3 decoding modes (pure, oinak, hybrid) on a RETNET-EUS checkpoint:
    .venv/bin/python scripts/eval_bertso_suite.py \
        --checkpoint data/checkpoints_bertso/bertso_sft_best.pt \
        --prompts-file data/eval/bertso_prompts_100.json \
        --modes pure,oinak,hybrid --candidates 16 \
        --json-out data/eval/bertso_suite_85m.json
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
import zlib
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.bertso_decode import (  # noqa: E402
    METER_PATTERNS,
    RhymeLexicon,
    build_bertso_prompt,
    compute_bertso_reward,
    generate_guided_bertso,
)
from src.bertso_eval import (  # noqa: E402
    aggregate_bertso_results,
    normalize_meter_name,
)
from src.model import ModelConfig, RetNetModel, build_model  # noqa: E402
from src.train import load_checkpoint  # noqa: E402

DEFAULT_METERS = (
    "zortziko_handia",
    "zortziko_txikia",
    "hamarreko_txikia",
    "hamarreko_handia",
)

_FALLBACK_GAIAS = [
    "Negua iritsi da herrira eta kaleak hutsik daude.",
    "Euskara da gure etxea eta etorkizuna.",
    "Goizean goiz esnatu zara lanera joateko gogorik gabe.",
    "Lagun zahar batekin topo egin duzu plazan urte askoren ondoren.",
    "Itsasoari begira zaude ekaitza datorrela ikusita.",
    "Herriko jaiak bukatu dira eta biharamuna gogorra da.",
    "Aitona-amonekin pasatako arratsaldeak gogoratzen dituzu.",
    "Mendi tontorrera iritsi zara bide luze baten ondoren.",
]

_GAIA_RE = re.compile(r"\[GAIA:\s*([^\]]+)\]")


def build_dev_prompt_benchmark(
    bertsos_bin: str | Path = "data/bertsos.bin",
    bertsos_manifest: str | Path = "data/bertsos_manifest.jsonl",
    meters: tuple[str, ...] = DEFAULT_METERS,
    per_meter: int = 25,
    seed: int = 20261130,
) -> list[dict]:
    """Sample deterministic held-out ``(meter, gaia)`` prompts from the BDB dev split."""
    rng = random.Random(seed)
    pools: dict[str, list[dict]] = {m: [] for m in meters}
    seen_gaias: dict[str, set[str]] = {m: set() for m in meters}

    bin_p = Path(bertsos_bin)
    man_p = Path(bertsos_manifest)
    if bin_p.exists() and man_p.exists():
        raw = bin_p.read_bytes()
        with open(man_p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                bid = str(rec.get("id", rec.get("start_byte", "")))
                # Matches the exact 90/10 dev split in scripts/finetune_bertsos.py
                if (zlib.crc32(bid.encode("utf-8")) % 10) != 0:
                    continue
                m_key = rec.get("meter_key")
                if not m_key or m_key == "unknown":
                    m_key = normalize_meter_name(rec.get("neurria"))
                if m_key not in pools:
                    continue
                start = int(rec["start_byte"])
                blen = int(rec["byte_len"])
                head = raw[start:start + min(blen, 600)].decode("utf-8", errors="ignore")
                mg = _GAIA_RE.search(head)
                if not mg:
                    continue
                gaia = mg.group(1).strip()
                if len(gaia) < 10 or gaia in seen_gaias[m_key]:
                    continue
                seen_gaias[m_key].add(gaia)
                pools[m_key].append({"id": bid, "meter": m_key, "gaia": gaia})

    benchmark: list[dict] = []
    idx = 0
    for m in meters:
        items = pools[m]
        rng.shuffle(items)
        chosen = items[:per_meter]
        # Pad with curated fallback prompts if manifest is absent or sparse (e.g. tests)
        fb_i = 0
        while len(chosen) < per_meter:
            gaia = _FALLBACK_GAIAS[fb_i % len(_FALLBACK_GAIAS)]
            chosen.append({"id": f"fallback-{m}-{fb_i}", "meter": m, "gaia": gaia})
            fb_i += 1
        for item in chosen:
            benchmark.append({
                "prompt_id": idx,
                "source_id": item["id"],
                "meter": m,
                "num_lines": len(METER_PATTERNS[m]),
                "gaia": item["gaia"],
            })
            idx += 1
    return benchmark


def _extract_stanza_body(raw_text: str, prompt_prefix: str) -> str:
    """Strip prompt prefix and ``<|endoftext|>`` to isolate generated stanza body."""
    cont = raw_text[len(prompt_prefix):] if raw_text.startswith(prompt_prefix) else raw_text
    cont = cont.split("<|endoftext|>", 1)[0]
    if "[BERTSOA]" in cont:
        cont = cont.split("[BERTSOA]", 1)[1]
    return cont.strip("\r\n")


def evaluate_retnet_mode(
    model: RetNetModel,
    prompts: list[dict],
    mode: str,
    candidates: int = 8,
    max_new_bytes: int = 440,
    temperature: float = 0.85,
    top_p: float = 0.9,
    seed: int = 0,
    device: torch.device | None = None,
    rhyme_lexicon: RhymeLexicon | None = None,
) -> dict:
    """Evaluate a RETNET-EUS model across ``prompts`` in ``pure``, ``oinak``, or ``hybrid`` mode."""
    if mode not in ("pure", "oinak", "hybrid"):
        raise ValueError(f"mode must be 'pure', 'oinak', or 'hybrid', got {mode!r}")
    records: list[dict] = []
    for item in prompts:
        pid = int(item["prompt_id"])
        meter = item["meter"]
        gaia = item.get("gaia")
        n_lines = int(item.get("num_lines", len(METER_PATTERNS[meter])))
        t0 = time.perf_counter()

        if mode == "hybrid":
            prompt = build_bertso_prompt(
                meter=meter, gaia=gaia, include_bertsoa_tag=False, num_lines=n_lines)
            res = generate_guided_bertso(
                model, prompt, meter=meter, num_candidates=candidates,
                temperature=temperature, top_p=top_p, plan_oinak=True,
                seed=seed + pid, device=device, rhyme_lexicon=rhyme_lexicon)
            elapsed = time.perf_counter() - t0
            ev = res.get("eval") or {}
            records.append({
                "prompt_id": pid,
                "meter": meter,
                "gaia": gaia,
                "text": res["text"],
                "planned_oinak": res.get("planned_oinak", []),
                "reward": res["reward"],
                "exact_syllables": res["exact_syllables"],
                "total_lines": res["total_lines"],
                "valid_rhyme": res["valid_rhyme"],
                "all_rhyme": res["all_rhyme"],
                "rich_rhyme": res["rich_rhyme"],
                "suffixal_rhyme": res["suffixal_rhyme"],
                "has_potto": res["has_potto"],
                "morph_potto": res["morph_potto"],
                "cesura_acc": res["cesura_acc"],
                "repetition_ratio": res["repetition_ratio"],
                "is_valid_bertso": res["is_valid_bertso"],
                "is_strict_valid_bertso": res["is_strict_valid_bertso"],
                "rhyme_words": ev.get("rhyme_words", []),
                "state_clones": res.get("state_clones", 0),
                "elapsed_s": round(elapsed, 4),
            })
        else:
            include_tag = (mode == "pure")
            prompt = build_bertso_prompt(
                meter=meter, gaia=gaia, include_bertsoa_tag=include_tag,
                num_lines=n_lines)
            out_bytes = model.generate_bytes(
                prompt.encode("utf-8"), max_new_bytes=max_new_bytes,
                temperature=temperature, top_p=top_p,
                seed=seed + pid, device=device)
            elapsed = time.perf_counter() - t0
            full_txt = out_bytes.decode("utf-8", errors="replace")
            cont_full = (full_txt[len(prompt):] if full_txt.startswith(prompt)
                         else full_txt).split("<|endoftext|>", 1)[0]
            body = _extract_stanza_body(full_txt, prompt)
            rew = compute_bertso_reward(cont_full, meter=meter)
            ev = rew.get("eval") or {}
            records.append({
                "prompt_id": pid,
                "meter": meter,
                "gaia": gaia,
                "text": body,
                "planned_oinak": rew.get("planned_oinak", []),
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
                "state_clones": 0,
                "elapsed_s": round(elapsed, 4),
            })

    summary = aggregate_bertso_results(records)
    summary["mode"] = mode
    return {"summary": summary, "samples": records}


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--untrained", action="store_true",
                    help="allow smoke test with random weights")
    ap.add_argument("--prompts-file", default=None,
                    help="existing JSON benchmark prompts file to load")
    ap.add_argument("--export-prompts", default=None,
                    help="write generated dev prompts JSON to this path and exit if no checkpoint")
    ap.add_argument("--bertsos-bin", default="data/bertsos.bin")
    ap.add_argument("--bertsos-manifest", default="data/bertsos_manifest.jsonl")
    ap.add_argument("--meters", default=",".join(DEFAULT_METERS))
    ap.add_argument("--per-meter", type=int, default=25)
    ap.add_argument("--modes", default="pure,oinak,hybrid",
                    help="comma-separated subset of: pure,oinak,hybrid")
    ap.add_argument("--no-rhyme-lexicon", dest="use_rhyme_lexicon", action="store_false",
                    help="disable train-only BDB rhyme-tail trie in hybrid mode")
    ap.add_argument("--candidates", type=int, default=16)
    ap.add_argument("--max-new-bytes", type=int, default=440)
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)
    # model architecture
    ap.add_argument("--hidden-dim", type=int, default=768)
    ap.add_argument("--num-layers", type=int, default=12)
    ap.add_argument("--num-heads", type=int, default=12)
    ap.add_argument("--ffn-dim", type=int, default=1792)
    ap.add_argument("--input-layer", default="bits", choices=["bits", "embedding"])
    ap.add_argument("--retention-mode", default="fixed",
                    choices=["fixed", "gated", "delta"])
    ap.add_argument("--no-qk-norm", dest="qk_norm", action="store_false")
    ap.add_argument("--qk-norm-pre-rope", action="store_true",
                    help="opt-in: apply QK-Norm before RoPE (must match checkpoint)")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--json-out", default=None)
    return ap


def main(argv: list[str] | None = None) -> None:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    meters = tuple(m.strip() for m in args.meters.split(",") if m.strip())
    if args.prompts_file and Path(args.prompts_file).exists():
        prompts = json.loads(Path(args.prompts_file).read_text(encoding="utf-8"))
    else:
        prompts = build_dev_prompt_benchmark(
            bertsos_bin=args.bertsos_bin,
            bertsos_manifest=args.bertsos_manifest,
            meters=meters,
            per_meter=args.per_meter,
        )

    if args.export_prompts:
        out_p = Path(args.export_prompts)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(prompts, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Exported {len(prompts)} prompts to {out_p}")
        if not args.checkpoint and not args.untrained:
            return

    if not args.checkpoint and not args.untrained:
        ap.error("provide --checkpoint <path.pt>, --untrained, or --export-prompts")

    device = (torch.device("cpu") if args.cpu else
              (torch.device("cuda") if torch.cuda.is_available()
               else torch.device("cpu")))
    cfg = ModelConfig(
        hidden_dim=args.hidden_dim, num_layers=args.num_layers,
        num_heads=args.num_heads, ffn_dim=args.ffn_dim,
        input_layer=args.input_layer, retention_mode=args.retention_mode,
        qk_norm=args.qk_norm, qk_norm_pre_rope=args.qk_norm_pre_rope)
    model = build_model(cfg).to(device)
    if args.checkpoint:
        ckpt = load_checkpoint(args.checkpoint)
        model.load_state_dict(ckpt["model"])

    lexicon = None
    if args.use_rhyme_lexicon and Path(args.bertsos_manifest).exists():
        lexicon = RhymeLexicon.from_manifest(args.bertsos_manifest, train_only=True)
        print(f"Loaded train-only RhymeLexicon ({len(lexicon)} words) from {args.bertsos_manifest}")

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    results = {}
    for mode in modes:
        res = evaluate_retnet_mode(
            model, prompts, mode=mode, candidates=args.candidates,
            max_new_bytes=args.max_new_bytes, temperature=args.temperature,
            top_p=args.top_p, seed=args.seed, device=device,
            rhyme_lexicon=(lexicon if mode == "hybrid" else None))
        results[mode] = res
        s = res["summary"]
        d = s["diversity"]
        print(
            f"[{mode:>6}] valid={100*s['valid_bertso_rate']:5.1f}% "
            f"(strict={100*s['strict_valid_bertso_rate']:5.1f}%) | "
            f"syl_acc={100*s['line_syllable_acc']:5.1f}% "
            f"cesura={100*s.get('mean_cesura_acc', 0.0):5.1f}% | "
            f"rhyme={100*s['valid_rhyme_rate']:5.1f}% "
            f"(all={100*s['all_rhyme_rate']:4.1f}%, rich={100*s['rich_rhyme_rate']:4.1f}%, "
            f"suf={100*s.get('suffixal_rhyme_rate', 0.0):4.1f}%) | "
            f"potto={100*s['potto_rate']:4.1f}% | rew={s['mean_reward']:5.2f} | "
            f"d2={d['distinct_2']:.3f} uniq_rhyme={d['unique_rhyme_ratio']:.3f} | "
            f"lat={s.get('mean_latency_s', 0.0):.2f}s"
        )

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "checkpoint": args.checkpoint or "untrained",
            "retention_mode": args.retention_mode,
            "num_prompts": len(prompts),
            "candidates": args.candidates,
            "modes": {m: results[m]["summary"] for m in modes},
            "samples": {m: results[m]["samples"] for m in modes},
        }
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved evaluation report to {out_p}")


if __name__ == "__main__":
    main()
