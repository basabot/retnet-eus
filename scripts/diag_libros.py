#!/usr/bin/env python3
"""Book yield diagnostic: extraction + detailed validation metrics.

Like yield_probe, but reports per book: clean KB, fastText label/prob, exact
rejection reason, and bilingual stopword density — used to calibrate threshold
policies from real data (literary books yield eu probs of 0.85-0.95).
"""
from __future__ import annotations

import argparse
import statistics
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests  # noqa: E402
import yaml  # noqa: E402

from src.crawler import CrawlState  # noqa: E402
from src.extract import extract_doc  # noqa: E402
from src.filesources import BooktegiSource, SusaEbookSource  # noqa: E402
from src.validate import (WORD_RE, DocumentValidator,  # noqa: E402
                          ES_STOPWORDS, EN_STOPWORDS, center_sample)
from src.charset import to_uint8  # noqa: E402


def analyze(text: str, validator: DocumentValidator) -> dict:
    words = [w for w in WORD_RE.findall(text) if len(w) >= 2]
    stop = sum(1 for w in words
               if w.lower() in ES_STOPWORDS or w.lower() in EN_STOPWORDS)
    density = stop / max(len(words), 1)
    label, prob = validator.detector().predict(center_sample(text))
    return {'words': len(words), 'density': density,
            'label': label, 'prob': prob}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--n', type=int, default=3)
    parser.add_argument('--source', required=True,
                        choices=['booktegi', 'susa'])
    args = parser.parse_args()

    with open(args.config, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    session = requests.Session()
    session.headers['User-Agent'] = cfg['politeness']['user_agent']
    validator = DocumentValidator(cfg)  # real lid.176 model

    with tempfile.TemporaryDirectory() as td:
        state = CrawlState()
        if args.source == 'booktegi':
            src = BooktegiSource('booktegi', 'priv', state, session, td,
                                 max_docs=args.n, delay_s=1.0,
                                 on_error=state.count)
        else:
            src = SusaEbookSource('susa', 'priv', state, session, td,
                                  max_docs=args.n, delay_s=1.0,
                                  on_error=state.count)
        reasons: Counter = Counter()
        kb_clean = []
        rows = []
        for doc in src.iter():
            text = extract_doc(doc)
            info = analyze(text, validator)
            ok, reason = validator.validate(text)
            if not ok:
                reasons[reason] += 1
            else:
                reasons['ok'] += 1
            kb_clean.append(len(to_uint8(text)) / 1024)
            rows.append((doc.meta.get('file', doc.url)[:40], len(text),
                         info['words'], info['density'], info['label'],
                         info['prob'], reason))
        for r in rows:
            print(f"{r[0]:42s} {r[1]:>8,}ch {r[2]:>7,}w "
                  f"bil={r[3]:.3f} {r[4]:>15s} p={r[5]:.3f} -> {r[6]}")
        if kb_clean:
            print(f"\nclean KB/book: mean {statistics.mean(kb_clean):.1f} "
                  f"| min {min(kb_clean):.1f} | max {max(kb_clean):.1f}")
            print('rejections:', dict(reasons))
            # extrapolate potential yield if threshold policy changes
            n_total = (461 if args.source == 'booktegi' else 328)
            print(f"potential extrapolation: {n_total} x "
                  f"{statistics.mean(kb_clean):.0f} KB = "
                  f"{n_total * statistics.mean(kb_clean) / 1e6:.2f} GB")


if __name__ == '__main__':
    main()
