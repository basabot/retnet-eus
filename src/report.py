"""Corpus statistical purity report (pre-training validation).

Reads ``corpus.bin`` via ``numpy.memmap`` (never loaded fully into RAM):
256-bin byte histogram, Shannon entropy, top bytes, and per-source /
rejection statistics.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def load_manifest(path: str | Path) -> list[dict]:
    """Load the JSONL manifest, tolerating truncated/corrupt lines."""
    p = Path(path)
    docs: list[dict] = []
    if p.exists():
        with p.open('r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    docs.append(json.loads(line))
                except json.JSONDecodeError:
                    continue  # e.g., last line truncated by a crash
    return docs


def _byte_repr(b: int) -> str:
    if b == 10:
        return '\\n'
    if b == 32:
        return 'space'
    if 32 < b < 127:
        return repr(chr(b))
    return f'\\x{b:02x}'


def report(bin_path: str | Path, manifest_path: str | Path,
           state_path: str | Path | None = None) -> str:
    """Generate the markdown corpus report (histogram, entropy, sources)."""
    lines: list[str] = ['# Informe de pureza del corpus', '']

    binp = Path(bin_path)
    size = binp.stat().st_size if binp.exists() else 0
    lines.append(f"- **corpus.bin**: {size:,} bytes ({size / 1e6:.2f} MB)")

    if size > 0:
        mm = np.memmap(binp, dtype=np.uint8, mode='r')
        total = mm.size
        # Chunked histogram: np.bincount over the full memmap upcasts to int64
        # in RAM (~8 bytes/byte -> 3.2 GB for 400 MB) and exhausts memory.
        # Accumulate in 8M-byte chunks (~64 MB transient).
        hist = np.zeros(256, dtype=np.int64)
        chunk = 8 * 1024 * 1024
        for start in range(0, total, chunk):
            hist += np.bincount(mm[start:start + chunk], minlength=256)
        probs = hist / total
        nz = probs[probs > 0]
        entropy = float(-(nz * np.log2(nz)).sum())
        lines.append(f"- **Entropía de Shannon** (bytes): {entropy:.4f} bits/byte (máx teórico 8)")
        distinct = int(np.count_nonzero(hist))
        lines.append(f"- **Bytes distintos usados**: {distinct} / 256")
        lines.append('')
        lines.append('## Top-20 bytes')
        lines.append('')
        lines.append('| byte | char | frecuencia | % |')
        lines.append('|-----:|:----|-----------:|------:|')
        for b in np.argsort(-hist)[:20]:
            lines.append(f'| {int(b)} | {_byte_repr(int(b))} | {int(hist[b]):,} '
                         f'| {100 * float(probs[b]):.2f}% |')
        del mm
    else:
        lines.append('- (corpus vacío: sin histograma)')

    docs = load_manifest(manifest_path)
    lines.append('')
    lines.append('## Documentos aceptados por fuente')
    lines.append('')
    if docs:
        # Single-pass aggregation over the manifest.
        stats: dict[str, dict[str, int]] = {}
        for d in docs:
            fuente = str(d.get('fuente', '?'))
            s = stats.setdefault(fuente, {'docs': 0, 'bytes': 0, 'palabras': 0})
            s['docs'] += 1
            s['bytes'] += int(d.get('bytes', 0))
            s['palabras'] += int(d.get('palabras', 0))
        lines.append('| fuente | docs | bytes | palabras |')
        lines.append('|:-------|-----:|------:|---------:|')
        for fuente in sorted(stats):
            s = stats[fuente]
            lines.append(f"| {fuente} | {s['docs']} | {s['bytes']:,} | {s['palabras']:,} |")
        total = sum(s['bytes'] for s in stats.values())
        lines.append(f"\n**Total**: {len(docs)} docs, {total:,} bytes")
    else:
        lines.append('(sin manifiesto)')

    if state_path is not None and Path(state_path).exists():
        st = json.loads(Path(state_path).read_text(encoding='utf-8'))
        lines.append('')
        lines.append('## Rechazos por razón')
        lines.append('')
        counters = st.get('counters', {})
        if counters:
            lines.append('| razón | docs |')
            lines.append('|:------|-----:|')
            for reason in sorted(counters, key=counters.get, reverse=True):
                lines.append(f'| {reason} | {counters[reason]} |')
        else:
            lines.append('(sin rechazos)')
        lines.append(f"\nURLs visitadas: {len(st.get('visited', []))}")

    return '\n'.join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Corpus purity report (memmap, low-RAM)')
    parser.add_argument('--config', default='config.yaml')
    args = parser.parse_args()
    import yaml
    with open(args.config, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    c = cfg['corpus']
    print(report(c['bin'], c['manifest'], c.get('state')))


if __name__ == '__main__':
    main()
