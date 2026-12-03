#!/usr/bin/env python3
"""Pack validated bertsos from JSONL into a continuous binary stream (bertsos.bin).

Features:
  - Filters corrupted/metadata records (fail-safe) and deduplicates by ``id``.
  - Per-stanza packing (``--per-stanza``, default) or full-poem mode.
  - Auto-infers canonical ``[NEURRIA]`` and ``meter_key`` via calibrated
    :func:`src.bertso_eval.infer_meter` when source metadata lacks a meter.
  - Meter/line-count consistency: when the source label implies ``N`` lines,
    consecutive short fragments are merged (transcribers often insert
    ``[TXANDA]`` mid-bertso), ``k*N``-line fragments are split, ``N+1``-line
    units are repaired by dropping the single offending line, parenthetical
    stage notes are removed, and anything that still does not line up is
    re-labelled by ``infer_meter`` or marked ``unknown``. A ``[NEURRIA]`` header
    therefore never contradicts ``[LERROAK]``.
  - Injects automatic Chain-of-Rhyme planning ``[OINAK: w1, w2, ...]`` followed
    by ``[BERTSOA]`` so SFT, RFT, GRPO, and O(1) guided decoding share the exact
    same prompt/completion boundary.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.bertso_eval import (  # noqa: E402
    METER_DISPLAY,
    METER_PATTERNS,
    classify_stanza_quality,
    extract_rhyme_words,
    infer_meter,
    normalize_meter_name,
    split_stanzas,
    syllable_distance,
    syllable_range,
)

RAW_FILE = "data/bertsos_raw.jsonl"
OUT_BIN = "data/bertsos.bin"
OUT_MANIFEST = "data/bertsos_manifest.jsonl"
EOS = b"\n\n<|endoftext|>\n\n"
_BAD_MARKERS = ("Neurria:", "Kokapena:", "XDZ - Xenpelar")
_NON_SPEAKER_META = frozenset({
    "puntua", "doinua", "neurria", "iturria", "gaia", "oharra", "bertsoa",
})
# Parenthetical-only stage notes such as "(norbaiti buruz)" or "(txistulariak)"
_PAREN_LINE_RE = re.compile(r"^\s*\([^()]{1,80}\)\s*$")


def is_valid_bertso_record(data: dict) -> bool:
    text = str(data.get("testua", "")).strip()
    if not text or any(m in text for m in _BAD_MARKERS):
        return False
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    return len(lines) >= 4


def _format_header(data: dict, neurria_display: str,
                   oinak: list[str] | None,
                   txanda: str | None = None,
                   num_lines: int | None = None,
                   tier: str | None = None) -> str:
    tier_str = str(tier if tier is not None else data.get("quality_tier", "2"))
    author = str(data.get("egilea", "Ezezaguna")).strip() or "Ezezaguna"
    gaia = str(data.get("gaia", "")).strip()
    doinua = str(data.get("doinua", "")).strip()
    lana = str(data.get("lana", "")).strip()

    header = f"[KALITATEA: {tier_str}]\n[EGILEA: {author}]\n"
    if txanda:
        header += f"[TXANDA: {txanda}]\n"
    if neurria_display and neurria_display != "Ezezaguna":
        header += f"[NEURRIA: {neurria_display}]\n"
    if num_lines is not None and num_lines > 0:
        header += f"[LERROAK: {num_lines}]\n"
    if doinua:
        header += f"[DOINUA: {doinua}]\n"
    if lana:
        header += f"[LANA: {lana}]\n"
    if gaia:
        header += f"[GAIA: {gaia}]\n"
    if oinak:
        header += f"[OINAK: {', '.join(oinak)}]\n"
    header += "[BERTSOA]\n"
    return header


def _author_tokens(author_field: str) -> set[str]:
    return {t.lower() for t in re.findall(r"[A-Za-zÁÉÍÓÚÑáéíóúñ'\-]{3,}", author_field or "")}


def _is_spurious_verse_txanda(name: str, author_toks: set[str],
                              tx_counts: dict[str, int]) -> bool:
    """Detect single-word agglutinative verse lines mis-tagged as ``[TXANDA: X]``."""
    if " " in name or "." in name:
        return False
    low = name.lower()
    if low in author_toks or low in _NON_SPEAKER_META:
        return False
    if tx_counts.get(name, 0) > 1:
        return False
    return syllable_range(name)[1] >= 5


def _fragments(text: str, author_field: str = ""
               ) -> list[tuple[str | None, list[str]]]:
    """Split a record into ``(txanda, lines)`` fragments, keeping short ones.

    ``[TXANDA: X]`` is consumed as line 0 of its fragment (and sticks to the
    next fragment when it stands alone), EXCEPT when ``X`` is a spurious
    single-word 5+-syllable verse line mis-tagged during scraping (e.g.
    ``Kaixomaitiarako``), which is restored as a verse line. Parenthetical-only
    stage notes are dropped from any fragment that keeps other lines.
    """
    stanzas = split_stanzas(text)
    author_toks = _author_tokens(author_field)
    tx_counts: dict[str, int] = {}
    for st in stanzas:
        if st and st[0].startswith("[TXANDA: ") and st[0].endswith("]"):
            nm = st[0][len("[TXANDA: "):-1].strip()
            tx_counts[nm] = tx_counts.get(nm, 0) + 1

    out: list[tuple[str | None, list[str]]] = []
    pending_txanda: str | None = None
    for st in stanzas:
        txanda = pending_txanda
        pending_txanda = None
        body = list(st)
        if body and body[0].startswith("[TXANDA: ") and body[0].endswith("]"):
            cand_tx = body[0][len("[TXANDA: "):-1].strip()
            if _is_spurious_verse_txanda(cand_tx, author_toks, tx_counts):
                body = [cand_tx] + body[1:]
            else:
                txanda = cand_tx
                body = body[1:]
                if not body:
                    pending_txanda = txanda
                    continue
        kept = [ln for ln in body if not _PAREN_LINE_RE.match(ln)]
        if kept and len(kept) < len(body):
            body = kept
        if body:
            out.append((txanda, body))
    return out


def _assemble_units(frags: list[tuple[str | None, list[str]]], n_target: int | None
                    ) -> list[tuple[list[str], str | None, int]]:
    """Line fragments up with the labeled meter length ``n_target``.

    Returns ``(lines, txanda, n_merged_fragments)`` units. Without a known
    meter every fragment with >= 4 lines is one unit (legacy behaviour). With
    ``n_target = N``: consecutive short fragments are merged across ``[TXANDA]``
    boundaries until they reach ``N``; a fragment with ``k*N`` lines is split
    into ``k`` units; anything else is emitted as-is and validated later.
    """
    units: list[tuple[list[str], str | None, int]] = []
    if n_target is None:
        return [(list(lines), tx, 1) for tx, lines in frags if len(lines) >= 4]
    acc: list[str] = []
    acc_tx: str | None = None
    acc_n = 0
    for tx, lines in frags:
        if acc and len(acc) < n_target and len(acc) + len(lines) <= n_target:
            acc.extend(lines)
            acc_n += 1
            if len(acc) == n_target:
                units.append((acc, acc_tx, acc_n))
                acc, acc_tx, acc_n = [], None, 0
            continue
        if acc:
            units.append((acc, acc_tx, acc_n))
            acc, acc_tx, acc_n = [], None, 0
        if len(lines) >= 4 and len(lines) % n_target == 0:
            for i in range(0, len(lines), n_target):
                units.append((lines[i:i + n_target], tx, 1))
        elif len(lines) < n_target:
            acc, acc_tx, acc_n = list(lines), tx, 1
        else:
            units.append((lines, tx, 1))
    if acc:
        units.append((acc, acc_tx, acc_n))
    return units


def _finalize_unit(lines: list[str], src_key: str | None
                   ) -> tuple[list[str], str, str, int]:
    """Return ``(lines, meter_key, neurria_display, dropped_lines)``.

    The source label is kept only when the unit really has ``len(pattern)``
    lines. An ``N+1``-line unit is repaired by dropping the single line whose
    removal makes :func:`infer_meter` agree with the source label. Otherwise
    the unit is re-labelled by ``infer_meter`` (or marked ``unknown``), so a
    ``[NEURRIA]`` header never contradicts ``[LERROAK]``.
    """
    dropped = 0
    key = src_key
    if key is not None:
        n = len(METER_PATTERNS[key])
        if len(lines) == n + 1:
            # Repair only when ONE line is clearly the outlier: dropping it must
            # keep the meter and maximise the number of metrically exact lines
            # (``infer_meter`` tolerates 1 bad line, so agreement alone is ambiguous).
            best_i, best_exact, ties = -1, -1, 0
            for i in range(len(lines)):
                rest = lines[:i] + lines[i + 1:]
                if infer_meter(rest) != key:
                    continue
                exact = sum(syllable_distance(ln, t) == 0
                            for ln, t in zip(rest, METER_PATTERNS[key]))
                if exact > best_exact:
                    best_i, best_exact, ties = i, exact, 1
                elif exact == best_exact:
                    ties += 1
            if best_i >= 0 and ties == 1:
                lines = lines[:best_i] + lines[best_i + 1:]
                dropped = 1
        if len(lines) != n:
            key = None
    if key is None:
        key = infer_meter(lines)
    display = METER_DISPLAY[key] if key else "Ezezaguna"
    return lines, (key or "unknown"), display, dropped


def pack_bertsos(raw_file: str = RAW_FILE, out_bin: str = OUT_BIN,
                 out_manifest: str = OUT_MANIFEST,
                 per_stanza: bool = True,
                 include_oinak: bool = True,
                 compute_quality: bool = True) -> dict:
    if not os.path.exists(raw_file):
        raise FileNotFoundError(f"File {raw_file} not found.")

    bytes_list: list[bytes] = []
    manifest_entries: list[dict] = []
    seen_ids: set[str] = set()
    skipped_corrupt = 0
    skipped_dup = 0
    inferred_count = 0
    relabelled = 0
    merged_units = 0
    dropped_lines = 0
    tier_counts: dict[str, int] = {"1": 0, "2": 0, "3": 0}
    current_offset = 0

    with open(raw_file, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                skipped_corrupt += 1
                continue
            if not is_valid_bertso_record(data):
                skipped_corrupt += 1
                continue
            bid = str(data.get("id", ""))
            if bid and bid in seen_ids:
                skipped_dup += 1
                continue
            if bid:
                seen_ids.add(bid)

            raw_neurria = str(data.get("neurria", "")).strip()
            src_meter_key = normalize_meter_name(raw_neurria)
            n_target = len(METER_PATTERNS[src_meter_key]) if src_meter_key else None

            text = str(data["testua"]).strip()
            # (body, lines, oinak, txanda, meter_key, neurria_display)
            units: list[tuple[str, list[str], list[str], str | None, str, str]] = []
            if per_stanza:
                author_str = str(data.get("egilea", ""))
                for lines, txanda, n_merged in _assemble_units(_fragments(text, author_str), n_target):
                    if len(lines) < 4:
                        continue
                    lines, meter_key, neurria_display, dropped = _finalize_unit(
                        lines, src_meter_key)
                    merged_units += int(n_merged > 1)
                    dropped_lines += dropped
                    if meter_key != "unknown":
                        if src_meter_key is None:
                            inferred_count += 1
                        elif meter_key != src_meter_key:
                            relabelled += 1
                    oinak = extract_rhyme_words(lines, even_only=True) if include_oinak else []
                    units.append(("\n".join(lines), lines, oinak, txanda,
                                  meter_key, neurria_display))
            else:
                stanzas = split_stanzas(text)
                first_lines = stanzas[0] if stanzas else text.splitlines()
                lines, meter_key, neurria_display, _ = _finalize_unit(first_lines, src_meter_key)
                inferred_count += int(src_meter_key is None and meter_key != "unknown")
                oinak = (extract_rhyme_words(lines, even_only=True)
                         if (include_oinak and stanzas) else [])
                units.append((text, lines, oinak, None, meter_key, neurria_display))

            for s_idx, (body, body_lines, oinak, txanda, meter_key,
                        neurria_display) in enumerate(units):
                if compute_quality:
                    q = classify_stanza_quality(
                        body_lines,
                        meter_key=(meter_key if meter_key != "unknown" else None),
                    )
                    stanza_tier = q["tier"]
                else:
                    q = None
                    stanza_tier = str(data.get("quality_tier", "2"))
                tier_counts[stanza_tier] = tier_counts.get(stanza_tier, 0) + 1
                header = _format_header(
                    data, neurria_display, oinak if include_oinak else None,
                    txanda=txanda, num_lines=len(body_lines), tier=stanza_tier)
                encoded_bytes = (header + body).encode("utf-8") + EOS
                bytes_list.append(encoded_bytes)
                entry = {
                    "id": bid,
                    "stanza_idx": s_idx,
                    "author": str(data.get("egilea", "Ezezaguna")).strip() or "Ezezaguna",
                    "txanda": txanda,
                    "tier": stanza_tier,
                    "neurria": neurria_display or "Ezezaguna",
                    "meter_key": meter_key or "unknown",
                    "num_lines": len(body_lines),
                    "oinak": oinak,
                    "start_byte": current_offset,
                    "byte_len": len(encoded_bytes),
                }
                if q is not None:
                    entry["cesura_ratio"] = q["cesura_ratio"]
                    entry["suffixal_rhyme"] = q["suffixal_rhyme"]
                    entry["morph_potto"] = q["morph_potto"]
                manifest_entries.append(entry)
                current_offset += len(encoded_bytes)

    os.makedirs(os.path.dirname(out_bin) or ".", exist_ok=True)
    with open(out_bin, "wb") as f_bin:
        for b in bytes_list:
            f_bin.write(b)

    with open(out_manifest, "w", encoding="utf-8") as f_man:
        for entry in manifest_entries:
            f_man.write(json.dumps(entry, ensure_ascii=False) + "\n")

    stats = {
        "packed": len(manifest_entries),
        "unique_docs": len(seen_ids),
        "inferred_meters": inferred_count,
        "relabelled_meters": relabelled,
        "merged_units": merged_units,
        "dropped_lines": dropped_lines,
        "tier_counts": tier_counts,
        "bytes": current_offset,
        "skipped_corrupt": skipped_corrupt,
        "skipped_dup": skipped_dup,
    }
    print(f"Packed {stats['packed']} bertso units ({stats['unique_docs']} docs, "
          f"tiers={tier_counts}, inferred_meters={inferred_count}, relabelled={relabelled}, "
          f"merged={merged_units}, dropped_lines={dropped_lines}) into {out_bin} "
          f"({stats['bytes']} B; skipped corrupt={skipped_corrupt}, dup={skipped_dup}).")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", default=RAW_FILE)
    ap.add_argument("--out-bin", default=OUT_BIN)
    ap.add_argument("--out-manifest", default=OUT_MANIFEST)
    ap.add_argument("--full-poem", action="store_true",
                    help="pack full poems instead of one unit per stanza")
    ap.add_argument("--no-oinak", action="store_true",
                    help="omit the [OINAK: ...] planning line")
    args = ap.parse_args()
    pack_bertsos(args.raw, args.out_bin, args.out_manifest,
                 per_stanza=not args.full_poem,
                 include_oinak=not args.no_oinak)


if __name__ == "__main__":
    main()
