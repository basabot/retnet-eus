"""MediaWiki XML dump extractor (streaming, bz2 -> plain text).

Wikimedia dumps replace the API source for eu.wikipedia (namespace 0):
single full download, no rate limiting, no pagination.

- :func:`iter_pages`: streams pages with ``lxml.etree.iterparse`` over a
  ``bz2`` stream (flat memory: each page element is freed once processed).
  Filters by namespace and detects redirects.
- :func:`strip_wiki_markup`: removes wiki markup (nested templates,
  tables, references, galleries, links, bold/italic, ``__X__`` magic words)
  and outputs paragraph text matching the Action API's ``explaintext``
  format (``= X =`` headings and ``*``/``#`` bullets are stripped downstream
  by :func:`src.extract.clean_plain_text`).

Streaming: compressed XML is read via ``bz2.BZ2File`` without decompressing
to disk; the downloaded raw dump is deleted after the build.
"""
from __future__ import annotations

import bz2
import html as html_mod
import re
from pathlib import Path
from typing import Iterator

from lxml import etree

#: Non-narrative namespaces (media, categories, templates, etc.).
#: Used to decide whether an internal link [[x:y]] is content or skipped.
_NAMESPACE_PREFIXES = frozenset((
    'file', 'image', 'category', 'media', 'template', 'module', 'help',
    'portal', 'user', 'talk', 'wikipedia', 'wiktionary', 'wikt',
    'wikisource', 's', 'wikibooks', 'b', 'wikiquote', 'q', 'wikivoyage',
    'v', 'wikiversity', 'commons', 'm', 'meta', 'species', 'd', 'mediawiki',
    'mw', 'fitxategi', 'irudi', 'kategoria', 'plantilla', 'modul', 'laguntza',
    'erabiltzaile', 'eztabaida', 'archivo', 'categoría', 'ayuda', 'plantilla',
    'usuari', 'discussió', 'fitxategia',
))

#: HTML/wiki tags whose entire CONTENT is discarded (non-prose).
_DROP_CONTENT_TAGS = (
    'gallery', 'math', 'pre', 'syntaxhighlight', 'source', 'poem',
    'timeline', 'inputbox', 'score', 'chem', 'imagemap', 'hiero', 'graph',
)

#: Unclosed templates exceeding this length are treated as malformed
#: (the opening ``{{`` is kept literally and parsing resumes).
_MAX_TEMPLATE_SPAN = 5000


def _local(tag: str | None) -> str | None:
    """Local name of an lxml tag (namespace-version agnostic)."""
    if not isinstance(tag, str):
        return None
    return tag.rsplit('}', 1)[-1] if tag.startswith('{') else tag


def iter_pages(path: str | Path, keep_namespaces: set[int] | tuple[int, ...] = (0,),
              skip_redirects: bool = True) -> Iterator[dict]:
    """Stream pages from a MediaWiki ``*.xml.bz2`` dump.

    Yields dicts ``{'title', 'ns', 'redirect', 'text'}`` for the requested
    namespaces only. Redirects are skipped by default (``redirect`` is True
    when included via ``skip_redirects=False``).
    """
    keep = set(keep_namespaces)
    with bz2.BZ2File(str(path), 'r') as f:
        ctx = etree.iterparse(f, events=('end',), recover=True)
        for _event, elem in ctx:
            if _local(elem.tag) != 'page':
                continue
            ns = 0
            title = ''
            redirect = False
            text = ''
            for child in elem:
                ln = _local(child.tag)
                if ln == 'ns':
                    try:
                        ns = int(child.text or '0')
                    except ValueError:
                        ns = -1
                elif ln == 'title':
                    title = child.text or ''
                elif ln == 'redirect':
                    redirect = True
                elif ln == 'revision':
                    for sub in child:
                        if _local(sub.tag) == 'text':
                            text = sub.text or ''
            # free memory for this page and already-processed siblings
            elem.clear()
            while elem.getprevious() is not None:
                del elem.getparent()[0]
            if not title or ns not in keep:
                continue
            if redirect and skip_redirects:
                continue
            yield {'title': title, 'ns': ns, 'redirect': redirect,
                   'text': text}


def _strip_tables(text: str) -> str:
    """Remove wiki tables ``{| ... |}`` line by line (safe with inner ``}``).

    Table syntax is line-oriented: starts on a ``{|`` line and ends on a
    ``|}`` line; rows (``|-``) and cells (``|``/``||``) inside are discarded.
    More reliable than a ``[^}]*`` regex since cells can hold nested ``}``
    from templates.
    """
    lines = text.split('\n')
    out: list[str] = []
    in_table = False
    for line in lines:
        stripped = line.strip()
        if not in_table and stripped.startswith('{|'):
            in_table = True
            continue
        if in_table:
            if stripped.startswith('|}'):
                in_table = False
            continue
        out.append(line)
    return '\n'.join(out)


def _strip_templates(text: str) -> str:
    """Remove nested ``{{...}}`` templates (with max-span safeguard).

    A template that fails to close within ``_MAX_TEMPLATE_SPAN`` chars or
    reaches EOF unclosed is treated as broken and kept literally (avoids
    swallowing the rest of the article).
    """
    out: list[str] = []
    depth = 0
    buf: list[str] = []          # current template buffer
    i = 0
    n = len(text)
    while i < n:
        if text.startswith('{{', i):
            if depth == 0:
                buf = []
            depth += 1
            buf.append('{{')
            i += 2
            continue
        if depth > 0 and text.startswith('}}', i):
            depth -= 1
            if depth == 0:
                out.append('\n')      # complete template: discard
            else:
                buf.append('}}')
            i += 2
            continue
        if depth > 0:
            buf.append(text[i])
            if len(buf) > _MAX_TEMPLATE_SPAN:
                # malformed (too long): emit literally and keep parsing
                out.append(''.join(buf))
                depth = 0
                buf = []
            i += 1
            continue
        out.append(text[i])
        i += 1
    if depth > 0:
        # unclosed at EOF: emit literally
        out.append(''.join(buf))
    return ''.join(out)


def _strip_links(text: str) -> str:
    """Remove nested internal links ``[[..]]`` (e.g.
    ``[[Fitxategi:x|thumb|<small>[[Himalaia]]</small>]]``).

    Links targeting media/categories/interwiki are dropped completely;
    all others return their display text (nested display links are stripped
    recursively). Unclosed ``[[`` is kept literally.
    """
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text.startswith('[[', i):
            j = i + 2
            depth = 1
            while j < n - 1 and depth > 0:
                if text.startswith('[[', j):
                    depth += 1
                    j += 2
                elif text.startswith(']]', j):
                    depth -= 1
                    j += 2
                else:
                    j += 1
            if depth > 0:
                out.append(text[i:j])       # unclosed: keep literal
                i = j
                continue
            inner = text[i + 2:j - 2]
            out.append(_link_repl_inner(inner))
            i = j
        else:
            out.append(text[i])
            i += 1
    return ''.join(out)


def _link_repl_inner(inner: str) -> str:
    """Content of a closed ``[[...]]`` link -> visible display text."""
    target, _, display = inner.partition('|')
    head = target.lstrip(':')
    if ':' in head:
        prefix = head.split(':', 1)[0].strip().lower()
        if prefix in _NAMESPACE_PREFIXES:
            return ''
        if re.fullmatch(r'[a-z]{2,3}(-[a-z0-9]+)?', prefix):
            return ''
    display = (display or target).lstrip(':')
    return _strip_links(display)   # display text may contain nested [[links]]


def strip_wiki_markup(text: str) -> str:
    """Wiki markup -> plain paragraph text (explaintext format).

    Cleanup order: comments, references, non-prose blocks, stray tags,
    tables, templates, internal/external links, emphasis, and magic words.
    Leaves ``= X =`` headings intact (removed downstream by
    ``clean_plain_text``).
    """
    text = re.sub(r'<!--.*?-->', '', text, flags=re.S)
    # <ref>..</ref> and <ref .../>
    text = re.sub(r'<ref[^>]*/>', '', text, flags=re.I)
    text = re.sub(r'<ref[^>]*>.*?</ref>', '', text, flags=re.S | re.I)
    # non-prose blocks
    for tag in _DROP_CONTENT_TAGS:
        text = re.sub(rf'<{tag}[^>]*>.*?</{tag}>', '', text,
                      flags=re.S | re.I)
        text = re.sub(rf'</?{tag}[^>]*>', '', text, flags=re.I)
    text = re.sub(r'<br\s*/?>', '\n', text, flags=re.I)
    text = re.sub(r'<[^>]+>', '', text)          # remaining stray tags
    text = _strip_tables(text)
    text = _strip_templates(text)
    text = _strip_links(text)
    text = re.sub(r'\[https?://[^\s\]]+\s+([^\]]+)\]', r'\1', text)
    text = re.sub(r'\[https?://[^\]]+\]', '', text)
    text = text.replace("'''", '').replace("''", '')
    text = re.sub(r'__[A-Z_]+__', '', text)      # __NOTOC__, __TOC__...
    text = html_mod.unescape(text)
    text = re.sub(r'[ \t]+\n', '\n', text)       # trailing spaces before newline
    return text
