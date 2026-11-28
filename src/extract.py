"""Plain-text extraction from HTML (<p> tags only, cleaned DOM).

Extracts only text inside ``<p>`` tags while stripping headers, footers,
menus, and navigation. Plain extracts from the wiki API (``explaintext``)
include section headings (``== Titulu ==``) and bullets (``*``/``#``),
which are also stripped.
"""
from __future__ import annotations

import re

from bs4 import BeautifulSoup

#: Tags completely removed before extracting paragraphs.
#: ``table`` is intentionally omitted: some older newspapers (Gara 2006)
#: lay out articles inside tables; only ``<p>`` tags are kept, so bare
#: ``<td>`` elements without ``<p>`` are discarded naturally.
DROP_TAGS = ('nav', 'footer', 'header', 'aside', 'script', 'style',
             'noscript', 'ul', 'ol', 'form')


def extract_text(html: str) -> str:
    """HTML -> paragraph text joined with ``\\n\\n``.

    Removes structural tags (navigation, lists, scripts, ...) and returns
    only the text inside ``<p>`` tags with normalized internal whitespace.
    """
    soup = BeautifulSoup(html, 'lxml')
    for tag in soup.find_all(list(DROP_TAGS)):
        tag.decompose()
    paragraphs: list[str] = []
    for p in soup.find_all('p'):
        clean = ' '.join(p.get_text(' ', strip=True).split())
        if clean:
            paragraphs.append(clean)
    return '\n\n'.join(paragraphs)


# Wiki section heading: full line enclosed by repeated '=' characters.
_WIKI_HEADING_RE = re.compile(r'^\s*=+.*=+\s*$')
# Wiki bullet or numbered list item.
_WIKI_BULLET_RE = re.compile(r'^\s*[*#]')


def clean_plain_text(text: str) -> str:
    """Plain wiki extract -> paragraph lines only.

    Drops section headings (``= X =``) and bullets (``*``/``#``), and
    collapses excessive blank lines to keep only paragraph prose.
    """
    kept = [line for line in text.split('\n')
            if not _WIKI_HEADING_RE.match(line)
            and not _WIKI_BULLET_RE.match(line)]
    out = '\n'.join(kept)
    out = re.sub(r'\n{3,}', '\n\n', out)
    return out.strip('\n')


def extract_doc(doc) -> str:
    """RawDoc -> plain paragraph text.

    HTML goes through :func:`extract_text`; plain wiki extracts have
    headings/bullets stripped with :func:`clean_plain_text`.
    """
    if doc.is_plain_text:
        return clean_plain_text(doc.text_or_html)
    return extract_text(doc.text_or_html)
