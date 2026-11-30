#!/usr/bin/env python3
"""Pack validated bertsos from JSONL into a continuous binary stream (bertsos.bin).

Features:
  - Filters corrupted/metadata records (fail-safe) and deduplicates by ``id``.
  - Per-stanza packing (``--per-stanza``, default) or full-poem mode.
  - Auto-infers canonical ``[NEURRIA]`` and ``meter_key`` via calibrated
    :func:`src.bertso_eval.infer_meter` when source metadata lacks a meter.
  - Injects automatic Chain-of-Rhyme planning ``[OINAK: w1, w2, ...]`` followed
    by ``[BERTSOA]`` so SFT, RFT, GRPO, and O(1) guided decoding share the exact
    same prompt/completion boundary.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.bertso_eval import (  # noqa: E402
    METER_DISPLAY,
    extract_rhyme_words,
    infer_meter,
    normalize_meter_name,
    split_stanzas,
)

RAW_FILE = "data/bertsos_raw.jsonl"
OUT_BIN = "data/bertsos.bin"
OUT_MANIFEST = "data/bertsos_manifest.jsonl"
EOS = b"\n\n<|endoftext|>\n\n"
_BAD_MARKERS = ("Neurria:", "Kokapena:", "XDZ - Xenpelar")


def is_valid_bertso_record(data: dict) -> bool:
    text = str(data.get("testua", "")).strip()
    if not text or any(m in text for m in _BAD_MARKERS):
        return False
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    return len(lines) >= 4


def _format_header(data: dict, neurria_display: str,
                   oinak: list[str] | None,
                   txanda: str | None = None,
                   num_lines: int | None = None) -> str:
    tier = str(data.get("quality_tier", "2"))
    author = str(data.get("egilea", "Ezezaguna")).strip() or "Ezezaguna"
    gaia = str(data.get("gaia", "")).strip()
    doinua = str(data.get("doinua", "")).strip()
    lana = str(data.get("lana", "")).strip()

    header = f"[KALITATEA: {tier}]\n[EGILEA: {author}]\n"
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


def pack_bertsos(raw_file: str = RAW_FILE, out_bin: str = OUT_BIN,
                 out_manifest: str = OUT_MANIFEST,
                 per_stanza: bool = True,
                 include_oinak: bool = True) -> dict:
    if not os.path.exists(raw_file):
        raise FileNotFoundError(f"File {raw_file} not found.")

    bytes_list: list[bytes] = []
    manifest_entries: list[dict] = []
    seen_ids: set[str] = set()
    skipped_corrupt = 0
    skipped_dup = 0
    inferred_count = 0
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

            text = str(data["testua"]).strip()
            units: list[tuple[str, list[str], list[str], str | None]] = []
            if per_stanza:
                pending_txanda: str | None = None
                for st in split_stanzas(text):
                    txanda = pending_txanda
                    pending_txanda = None
                    body_lines = list(st)
                    if (body_lines and body_lines[0].startswith("[TXANDA: ")
                            and body_lines[0].endswith("]")):
                        txanda = body_lines[0][len("[TXANDA: "):-1].strip()
                        body_lines = body_lines[1:]
                        if not body_lines:
                            pending_txanda = txanda
                            continue
                    if len(body_lines) < 4:
                        continue
                    oinak = extract_rhyme_words(body_lines, even_only=True) if include_oinak else []
                    units.append(("\n".join(body_lines), body_lines, oinak, txanda))
            else:
                stanzas = split_stanzas(text)
                first_lines = stanzas[0] if stanzas else text.splitlines()
                oinak = (extract_rhyme_words(first_lines, even_only=True)
                         if (include_oinak and stanzas) else [])
                units.append((text, first_lines, oinak, None))

            for s_idx, (body, body_lines, oinak, txanda) in enumerate(units):
                meter_key = src_meter_key
                neurria_display = raw_neurria
                if meter_key is None:
                    meter_key = infer_meter(body_lines)
                    if meter_key is not None:
                        neurria_display = METER_DISPLAY[meter_key]
                        inferred_count += 1
                    else:
                        neurria_display = "Ezezaguna"

                header = _format_header(
                    data, neurria_display, oinak if include_oinak else None,
                    txanda=txanda, num_lines=len(body_lines))
                encoded_bytes = (header + body).encode("utf-8") + EOS
                bytes_list.append(encoded_bytes)
                manifest_entries.append({
                    "id": bid,
                    "stanza_idx": s_idx,
                    "author": str(data.get("egilea", "Ezezaguna")).strip() or "Ezezaguna",
                    "txanda": txanda,
                    "tier": str(data.get("quality_tier", "2")),
                    "neurria": neurria_display or "Ezezaguna",
                    "meter_key": meter_key or "unknown",
                    "num_lines": len(body_lines),
                    "oinak": oinak,
                    "start_byte": current_offset,
                    "byte_len": len(encoded_bytes),
                })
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
        "bytes": current_offset,
        "skipped_corrupt": skipped_corrupt,
        "skipped_dup": skipped_dup,
    }
    print(f"Packed {stats['packed']} bertso units ({stats['unique_docs']} docs, "
          f"inferred_meters={inferred_count}) into {out_bin} "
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
