"""PDF text extraction using pdfminer.six (MIT) + post-processing.

PyMuPDF is excluded due to its AGPL license.

Post-processing tailored for digitized books:
    - dehyphenation: 'hitza-\\n' + 'kidea' -> 'hitzakidea'
    - repeated headers/footers: lines appearing on >30% of pages
      (running headers, page numbers) are removed from all pages
    - collapsed whitespace and newlines

pdfminer raises varied exceptions on corrupt PDFs: these are wrapped in
:class:`PdfExtractError` so the caller counts 'pdf_error'.
"""
from __future__ import annotations

import io
import re
from collections import Counter

#: Fraction of pages on which a line qualifies as a fixed header/footer.
REPEATED_LINE_FRACTION = 0.3

_WORD_SPLIT = re.compile(r'[A-Za-zÀ-ÿ]+')

_FORMFEED = '\x0c'
_HYPHEN_BREAK = re.compile(r'([A-Za-zÀ-ÿ])-\n([a-zà-ÿ])')
_MULTI_SPACE = re.compile(r'[ \t]+')


class PdfExtractError(Exception):
    """Unreadable/corrupt PDF; caller counts the rejection."""


def _is_pagelike(line: str) -> bool:
    """Candidate page-number line (isolated digits or short Roman numerals)."""
    s = line.strip()
    return bool(s) and len(s) <= 5 and (s.isdigit() or (
        s.isdigit() is False and s.isalpha() and len(s) <= 4
        and all(c in 'ivxlcdmIVXLCDM' for c in s)))


def clean_pdf_text(text: str, n_pages: int | None = None) -> str:
    """Post-process raw pdfminer output (``\\x0c`` page breaks).

    ``n_pages`` is optional (if the true page count is known); otherwise
    estimated from the number of form-feed page breaks in the text.
    """
    pages = text.split(_FORMFEED)
    pages = [p for p in pages if p.strip()]
    if not pages:
        return ''

    # --- repeated lines (headers/footers) on >30% of pages ------------------
    line_pages: Counter = Counter()
    for page in pages:
        seen: set[str] = set()
        for line in page.split('\n'):
            s = _MULTI_SPACE.sub(' ', line).strip()
            if s:
                seen.add(s)
        for s in seen:
            line_pages[s] += 1
    threshold = max(2, int(len(pages) * REPEATED_LINE_FRACTION))
    # Short lines only (typical header/footer); avoid stripping repeated body
    # paragraphs (e.g., synthetic text or recurring phrases).
    repeated = {line for line, n in line_pages.items()
                if n >= threshold and n > 1 and len(line) <= 100}
    # page numbers: isolated numeric/Roman lines are always stripped
    out_pages: list[str] = []
    for page in pages:
        kept: list[str] = []
        for line in page.split('\n'):
            s = _MULTI_SPACE.sub(' ', line).strip()
            if not s or s in repeated or _is_pagelike(s):
                continue
            kept.append(s)
        if kept:
            out_pages.append('\n'.join(kept))

    out = ('\n\n'.join(out_pages))
    # --- dehyphenation: 'hitza-\nkidea' -> 'hitzakidea' ---------------------
    out = _HYPHEN_BREAK.sub(r'\1\2', out)
    # --- whitespace/newline normalization -----------------------------------
    out = re.sub(r'[ \t]+', ' ', out)
    out = re.sub(r'\n{3,}', '\n\n', out)
    return out.strip('\n ')


def extract_pdf(data: bytes) -> str:
    """PDF bytes -> clean text. Raises :class:`PdfExtractError`."""
    try:
        from pdfminer.high_level import extract_text as pm_extract
        raw = pm_extract(io.BytesIO(data))
    except Exception as exc:  # pdfminer: PSException/PDFSyntaxError/ValueError/...
        raise PdfExtractError(f'pdfminer fallo: {exc.__class__.__name__}: {exc}') from exc
    if not raw or not raw.strip():
        raise PdfExtractError('PDF sin texto (escaneado sin OCR)')
    return clean_pdf_text(raw)
