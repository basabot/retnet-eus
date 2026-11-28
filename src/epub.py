"""Text extraction from EPUB (zipfile + OPF spine -> XHTML <p>).

EPUB is preferred over PDF for extraction quality.

Container layout:
    META-INF/container.xml -> rootfile (content.opf)
    content.opf            -> <manifest> (id -> href + media-type)
                              <spine>    (reading order, idref)
Each XHTML document in the spine is parsed with BeautifulSoup, extracting
only ``<p>`` paragraphs (same logic as :mod:`src.extract`).

Covers and index pages are discarded heuristically: pages with very little
text (<80 chars) or mostly numeric lines (index pages).
"""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import PurePosixPath
from xml.etree import ElementTree

from .extract import extract_text

#: Minimum alphanumeric characters for a page to count as content.
MIN_PAGE_CHARS = 80

#: Pattern matching lines made solely of digits/punctuation (index pages).
_INDEX_LINE_RE = re.compile(r'^[\d\s.,;:·\-—–]+$')


class EpubError(Exception):
    """Unreadable/corrupt EPUB; caller counts the rejection."""


def _parse_opf(zf: zipfile.ZipFile) -> tuple[str, dict[str, str], list[str]]:
    """Return (opf_dir, {id: href}, [ordered spine idrefs])."""
    try:
        container = zf.read('META-INF/container.xml')
    except KeyError as exc:
        raise EpubError('sin META-INF/container.xml') from exc
    try:
        root = ElementTree.fromstring(container)
        opf_path = root.findall('.//{urn:oasis:names:tc:opendocument:xmlns:container}rootfile')[0].attrib['full-path']
    except (ElementTree.ParseError, IndexError, KeyError) as exc:
        raise EpubError('container.xml ilegible') from exc

    try:
        opf = ElementTree.fromstring(zf.read(opf_path))
    except KeyError as exc:
        raise EpubError('sin content.opf') from exc
    except ElementTree.ParseError as exc:
        raise EpubError('content.opf ilegible') from exc

    manifest: dict[str, str] = {}
    for item in opf.findall('.//{http://www.idpf.org/2007/opf}item'):
        iid, href = item.attrib.get('id'), item.attrib.get('href')
        if iid and href:
            manifest[iid] = href

    spine: list[str] = []
    for itemref in opf.findall('.//{http://www.idpf.org/2007/opf}itemref'):
        idref = itemref.attrib.get('idref')
        if idref:
            spine.append(idref)

    opf_dir = str(PurePosixPath(opf_path).parent)
    return opf_dir, manifest, spine


def _join(opf_dir: str, href: str) -> str:
    if opf_dir in ('', '.'):
        return href
    return str(PurePosixPath(opf_dir) / href)


def _is_index_page(text: str) -> bool:
    """Index page heuristic: >=3 lines and >60% numeric/punctuation only."""
    lines = [l for l in text.split('\n') if l.strip()]
    if len(lines) < 3:
        return False
    indexish = sum(1 for l in lines if _INDEX_LINE_RE.match(l.strip()))
    return indexish / len(lines) > 0.6


def extract_epub(data: bytes) -> str:
    """EPUB bytes -> paragraph text joined with ``\\n\\n``.

    Raises :class:`EpubError` if the zip/OPF is corrupt. Heuristically
    discards covers and index pages (nearly empty or numeric pages).
    """
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise EpubError('zip corrupto') from exc

    with zf:
        opf_dir, manifest, spine = _parse_opf(zf)
        if not spine:
            raise EpubError('spine vacío')

        pages: list[str] = []
        for idref in spine:
            href = manifest.get(idref)
            if not href:
                continue
            if not href.lower().endswith(('.xhtml', '.html', '.htm')):
                continue  # images or other non-HTML spine resources
            try:
                xhtml = zf.read(_join(opf_dir, href)).decode('utf-8', errors='strict')
            except (KeyError, UnicodeDecodeError):
                continue
            # strip XML declaration so BeautifulSoup-HTML parses XHTML cleanly
            xhtml = re.sub(r'^\s*<\?xml[^>]*\?>', '', xhtml)
            text = extract_text(xhtml)
            stripped = text.strip()
            if len(stripped) < MIN_PAGE_CHARS or _is_index_page(stripped):
                continue  # cover / index / nearly empty page
            pages.append(text)

    if not pages:
        raise EpubError('sin texto extraible en el spine')
    return '\n\n'.join(pages)
