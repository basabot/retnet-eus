#!/usr/bin/env python3
"""Packs validated bertsos into a continuous binary stream (bertsos.bin).

Key features:
  - Filters corrupt/metadata-only records (fail-safe) and deduplicates by ``id``.
  - Packs per stanza (``--per-stanza``, enabled by default) or full poem.
  - Injects automatic **Chain-of-Rhyme** planning ``[OINAK: w1, w2, ...]``
    extracted with :mod:`src.bertso_eval`, alongside ``[KALITATEA]``, ``[EGILEA]``,
    ``[NEURRIA]``, ``[DOINUA]``, ``[LANA]``, ``[GAIA]``, and the ``[BERTSOA]``
    marker to support header-masked loss during SFT.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.bertso_eval import extract_rhyme_words, split_stanzas  # noqa: E402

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


def _format_header(data: dict, oinak: list[str] | None,
                   txanda: str | None = None) -> str:
    tier = str(data.get("quality_tier", "2"))
    author = str(data.get("egilea", "Ezezaguna")).strip() or "Ezezaguna"
    neurria = str(data.get("neurria", "")).strip()
    gaia = str(data.get("gaia", "")).strip()
    doinua = str(data.get("doinua", "")).strip()
    lana = str(data.get("lana", "")).strip()

    header = f"[KALITATEA: {tier}]\n[EGILEA: {author}]\n"
    if txanda:
        header += f"[TXANDA: {txanda}]\n"
    if neurria and neurria != "Ezezaguna":
        header += f"[NEURRIA: {neurria}]\n"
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

            text = str(data["testua"]).strip()
            units: list[tuple[str, list[str], str | None]] = []
            if per_stanza:
                for st in split_stanzas(text):
                    txanda = None
                    body_lines = list(st)
                    if body_lines and body_lines[0].startswith("[TXANDA: ") and body_lines[0].endswith("]"):
                        txanda = body_lines[0][len("[TXANDA: "):-1].strip()
                        body_lines = body_lines[1:]
                    if len(body_lines) < 4:
                        continue
                    oinak = extract_rhyme_words(body_lines, even_only=True) if include_oinak else []
                    units.append(("\n".join(body_lines), oinak, txanda))
            else:
                stanzas = split_stanzas(text)
                oinak = (extract_rhyme_words(stanzas[0], even_only=True)
                         if (include_oinak and stanzas) else [])
                units.append((text, oinak, None))

            for s_idx, (body, oinak, txanda) in enumerate(units):
                header = _format_header(data, oinak if include_oinak else None, txanda=txanda)
                encoded_bytes = (header + body).encode("utf-8") + EOS
                bytes_list.append(encoded_bytes)
                manifest_entries.append({
                    "id": bid,
                    "stanza_idx": s_idx,
                    "author": str(data.get("egilea", "Ezezaguna")).strip() or "Ezezaguna",
                    "txanda": txanda,
                    "tier": str(data.get("quality_tier", "2")),
                    "neurria": str(data.get("neurria", "Ezezaguna")),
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
        "bytes": current_offset,
        "skipped_corrupt": skipped_corrupt,
        "skipped_dup": skipped_dup,
    }
    print(f"Packed {stats['packed']} bertso units ({stats['unique_docs']} docs) "
          f"into {out_bin} ({stats['bytes']} B; skipped corrupt={skipped_corrupt}, dup={skipped_dup}).")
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
