"""Downloadable file sources (EPUB/PDF) and Armiarma narrative HTML source.

Live-verified source layouts (2026-08-17):

- ``BooktegiSource`` (booktegi.eus, WordPress): ``sitemap_index.xml`` ->
  ``liburuak-sitemap.xml`` (461 book pages). Each page links
  ``/wp-content/uploads/.../<slug>.epub`` and ``.pdf`` (same content;
  EPUB is preferred). robots.txt allows all.
- ``SusaEbookSource`` (susa-literatura.eus/ebook/): full catalog on a
  single page with ``jaitsi?f=<Author>, <Title>.epub`` links (421 epub +
  229 pdf verified). The page uses **ISO-8859-1** encoding. Titles matching
  ``Poesia kaiera`` (93) are poetry and excluded; when both epub and pdf
  exist for a title, epub is preferred. robots.txt 404 = allow all.
- ``ArmiarmaHtmlSource``: armiarma.eus is a hub of subsites. Only the
  narrative subsite **ipuina.eus** (classic Basque short stories, UTF-8
  WordPress) is crawled using the existing HTML crawler, filtering out
  structural pages (/author/, /autoreak/, /kronologia/, /feed/). Excluded:
  basquepoetry (poetry), ekarriak (mostly poetry translations), kritikak
  (criticism), antzerti (theater), emailuok (short email prose, out of scope).

Streaming cleanup: each download goes to ``data/raw/tmp`` and is deleted
after text extraction. Resume: processed URLs are stored in
``state.cursors[<source>]['done']``.
"""
from __future__ import annotations

import gzip
import hashlib
import html
import logging
import re
import time
from pathlib import Path
from urllib.parse import quote, unquote, urljoin

import requests
from bs4 import BeautifulSoup

from .crawler import Crawler
from .epub import EpubError, extract_epub
from .pdfextract import PdfExtractError, extract_pdf
from .sources import DEFAULT_USER_AGENT, RawDoc

log = logging.getLogger(__name__)

#: Defensive maximum size for downloadable files.
MAX_FILE_BYTES = 80 * 1024 * 1024

#: Excluded title pattern (poetry).
_EXCLUDE_TITLE_RE = re.compile(r'oesia kaiera', re.IGNORECASE)


class FileSourceBase:
    """Download to tmp -> extract -> delete; resume via 'done' list."""

    def __init__(self, source_name: str, license: str, state,
                 session: requests.Session, tmp_dir: str | Path,
                 max_docs: int | None = None,
                 delay_s: float = 1.0, retries: int = 3,
                 timeout: int = 30, on_error=None,
                 user_agent: str = DEFAULT_USER_AGENT) -> None:
        self.source_name = source_name
        self.license = license
        self.state = state
        self.session = session
        self.tmp_dir = Path(tmp_dir)
        self.max_docs = max_docs
        self.delay_s = float(delay_s)
        self.retries = int(retries)
        self.timeout = timeout
        self.on_error = on_error
        self.user_agent = user_agent
        self._last_request = 0.0
        cursor = self.state.cursors.get(source_name)
        self.done: set[str] = set(cursor.get('done', [])) if isinstance(cursor, dict) else set()
        self.emitted = 0

    # -------------------------------------------------------------- politeness
    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request
        wait = self.delay_s - elapsed
        if wait > 0:
            time.sleep(wait)
        self._last_request = time.monotonic()

    def _get(self, url: str, **kw) -> requests.Response | None:
        """Polite GET with retries; returns None on failure (tracks errors)."""
        headers = kw.pop('headers', {}) or {}
        headers.setdefault('User-Agent', self.user_agent)
        for attempt in range(self.retries):
            self._throttle()
            try:
                r = self.session.get(url, timeout=self.timeout,
                                     headers=headers, **kw)
            except requests.RequestException as exc:
                log.warning("%s: network error %s (attempt %d/%d): %s",
                            self.source_name, url, attempt + 1,
                            self.retries, exc)
                time.sleep(0.5 * (2 ** attempt))
                continue
            if r.status_code in (429, 502, 503, 504):
                time.sleep(min(60.0, float(r.headers.get('Retry-After', 0) or 0)
                               or 0.5 * (2 ** attempt)))
                continue
            if r.status_code != 200:
                log.warning("%s: HTTP %d on %s", self.source_name,
                            r.status_code, url)
                self._error('http_error')
                return None
            return r
        self._error('http_error')
        return None

    def _error(self, reason: str) -> None:
        if self.on_error is not None:
            self.on_error(reason)

    def _mark_done(self, url: str) -> None:
        self.done.add(url)
        self.state.cursors[self.source_name] = {'done': sorted(self.done)}

    # ---------------------------------------------------------------- utils
    def _download(self, url: str) -> bytes | None:
        """Stream download to tmp; return read bytes; always delete tmp file."""
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        name = hashlib.sha1(url.encode('utf-8')).hexdigest()[:16] + Path(
            url.split('?')[0]).suffix[:6]
        tmp_path = self.tmp_dir / name
        try:
            for attempt in range(self.retries):
                self._throttle()
                try:
                    r = self.session.get(url, timeout=self.timeout, stream=True,
                                         headers={'User-Agent': self.user_agent})
                except requests.RequestException as exc:
                    log.warning("%s: download failed %s: %s", self.source_name,
                                url, exc)
                    time.sleep(0.5 * (2 ** attempt))
                    continue
                if r.status_code != 200:
                    log.warning("%s: HTTP %d downloading %s",
                                self.source_name, r.status_code, url)
                    r.close()
                    self._error('http_error')
                    return None
                size = 0
                with tmp_path.open('wb') as f:
                    for chunk in r.iter_content(chunk_size=64 * 1024):
                        if not chunk:
                            continue
                        size += len(chunk)
                        if size > MAX_FILE_BYTES:
                            f.close()
                            log.warning("%s: %s exceeds %d bytes, skipped",
                                        self.source_name, url, MAX_FILE_BYTES)
                            r.close()
                            tmp_path.unlink(missing_ok=True)
                            self._error('file_too_big')
                            return None
                        f.write(chunk)
                r.close()
                break
            else:
                self._error('http_error')
                return None
            data = tmp_path.read_bytes()
            return data
        finally:
            tmp_path.unlink(missing_ok=True)  # always remove temporary file

    def _extract(self, data: bytes, url: str) -> str | None:
        """Extract text by extension; errors are counted by type."""
        try:
            if url.lower().split('?')[0].endswith('.pdf'):
                return extract_pdf(data)
            return extract_epub(data)
        except EpubError as exc:
            log.warning("%s: epub_error on %s: %s", self.source_name, url, exc)
            self._error('epub_error')
        except PdfExtractError as exc:
            log.warning("%s: pdf_error on %s: %s", self.source_name, url, exc)
            self._error('pdf_error')
        return None

    def _emit(self, url: str, text: str, meta: dict) -> RawDoc | None:
        self._mark_done(url)
        self.emitted += 1
        return RawDoc(url=url, text_or_html=text, is_plain_text=True,
                      source=self.source_name, license=self.license,
                      meta=meta)

    def _budget_reached(self) -> bool:
        return self.max_docs is not None and self.emitted >= self.max_docs


class BooktegiSource(FileSourceBase):
    """booktegi.eus: sitemap_index -> liburuak-sitemap -> book page -> epub/pdf."""

    BASE = 'https://www.booktegi.eus'

    def _book_urls(self) -> list[str]:
        idx = self._get(f'{self.BASE}/sitemap_index.xml')
        if idx is None:
            return []
        locs = re.findall(r'<loc>([^<]+)</loc>', idx.text)
        sub_sitemaps = [u for u in locs
                        if u.rstrip('/').endswith(('liburuak-sitemap.xml',
                                                   'post-sitemap.xml'))]
        urls: list[str] = []
        for sm in sub_sitemaps:
            r = self._get(sm)
            if r is None:
                continue
            urls.extend(u for u in re.findall(r'<loc>([^<]+)</loc>', r.text)
                        if '/liburuak/' in u
                        and u.rstrip('/') != f'{self.BASE}/liburuak')
        # order-preserving dedup
        return list(dict.fromkeys(urls))

    def _file_link(self, page_url: str) -> str | None:
        r = self._get(page_url)
        if r is None:
            return None
        soup = BeautifulSoup(r.text, 'lxml')
        epub, pdf = None, None
        for a in soup.find_all('a', href=True):
            href = urljoin(page_url, a['href'])
            if href.lower().endswith('.epub') and epub is None:
                epub = href
            elif href.lower().endswith('.pdf') and pdf is None:
                pdf = href
        return epub or pdf  # prefer EPUB over PDF

    def iter(self):
        for url in self._book_urls():
            if self._budget_reached():
                return
            if url in self.done:
                continue
            link = self._file_link(url)
            if link is None or link in self.done:
                self._mark_done(url)
                continue
            data = self._download(link)
            if data is None:
                continue
            text = self._extract(data, link)
            if not text:
                self._mark_done(url)
                continue
            doc = self._emit(url, text, {'file': link.rsplit('/', 1)[-1]})
            if doc is not None:
                yield doc
            if self._budget_reached():
                return


class SusaEbookSource(FileSourceBase):
    """susa-literatura.eus/ebook: single-page catalog (ISO-8859-1)."""

    CATALOG = 'https://susa-literatura.eus/ebook/'

    def _catalog_links(self) -> list[str]:
        r = self._get(self.CATALOG)
        if r is None:
            return []
        # Page declares ISO-8859-1 charset (legacy site)
        html = r.content.decode('iso-8859-1')
        soup = BeautifulSoup(html, 'lxml')
        by_title: dict[str, str] = {}
        for a in soup.find_all('a', href=True):
            href = a['href']
            if not href.startswith('jaitsi?f='):
                continue
            fname = href[len('jaitsi?f='):]
            if _EXCLUDE_TITLE_RE.search(fname):
                continue  # poetry: excluded
            stem, _, ext = fname.rpartition('.')
            key = stem.strip().lower()
            if not key:
                continue
            existing = by_title.get(key)
            if existing is None:
                by_title[key] = fname
            elif ext.lower() == 'epub':  # prefer epub over pdf
                by_title[key] = fname
            elif existing.rsplit('.', 1)[-1].lower() != 'epub':
                by_title[key] = fname
        # Absolute URL with encoded filename (spaces/commas)
        return [f"{self.CATALOG}jaitsi?f={quote(v, safe=',')}"
                for v in by_title.values()]

    def iter(self):
        for url in self._catalog_links():
            if self._budget_reached():
                return
            if url in self.done:
                continue
            data = self._download(url)
            if data is None:
                continue
            text = self._extract(data, url)
            if not text:
                self._mark_done(url)
                continue
            fname = unquote(url.split('jaitsi?f=')[-1])
            doc = self._emit(url, text, {'file': fname})
            if doc is not None:
                yield doc
            if self._budget_reached():
                return


class ArmiarmaHtmlSource:
    """Armiarma (narrative): ONLY ipuina.eus via the existing HTML crawler.

    See module docstring for which sections of the Armiarma hub are
    narrative and which are excluded (poetry, etc.).
    """

    SEED = 'https://www.ipuina.eus/'

    #: Non-narrative structural paths (blocked).
    _BLOCK_RE = re.compile(r'/author/|/autoreak/|/kronologia/|/feed|'
                           r'/comments/feed|/wp-content|/wp-includes|'
                           r'\.(png|jpg|jpeg|gif|css|js|ico|xml)$')

    def __init__(self, source_name: str, license: str, crawler: Crawler) -> None:
        self.source_name = source_name
        self.license = license
        self.crawler = crawler

    @classmethod
    def url_filter(cls, url: str) -> bool:
        """True if the URL may contain narrative content (story pages)."""
        return not cls._BLOCK_RE.search(url)

    def iter(self):
        for url, html in self.crawler.crawl(self.SEED, name=self.source_name):
            if not self.url_filter(url):
                continue
            yield RawDoc(url=url, text_or_html=html, is_plain_text=False,
                         source=self.source_name, license=self.license)


class AddiSource(FileSourceBase):
    """addi.ehu.eus (UPV/EHU, DSpace 6): Basque academic theses and articles.

    Live-verified layout (2026-08-18):

    - Enumeration: sitemap INDEX at ``/sitemap`` (GZIP) -> ``/sitemap?map=0..1``
      -> ~3486 URLs ``https://addi.ehu.eus/handle/10810/XXXXX``.
    - OAI-PMH (``/oai/request``) is blocked by reCAPTCHA -> unused.
    - Item page (accessible HTML): language metadata ``dc.language``
      (``content="eu"/"spa"/...``) and PDF bitstream link
      ``/bitstream/handle/10810/XXXXX/<file>.pdf?sequence=1&isAllowed=y``.
    - Language filter: ONLY Basque items (eu/eus/baq) download their PDF;
      others are skipped counting ``non_eu_lang`` (saves bandwidth; the
      fastText validator still filters bilingual content afterward).
    - Academic register: override ``fasttext_prob: 0.85`` in config.yaml
      (calibrates similarly to encyclopedic text).
    """

    ADDI_BASE = 'https://addi.ehu.eus'

    #: Basque language codes in DSpace (dc.language.iso).
    EU_LANGS = frozenset({'eu', 'eus', 'baq', 'euskera', 'basque',
                          'eu-es', 'eu_es', 'eus-esp'})

    #: Language metadata tag: <meta name="DC.language.iso" content="eu" ...>.
    _LANG_META_RE = re.compile(r'<meta[^>]*language[^>]*>', re.IGNORECASE)
    _CONTENT_RE = re.compile(r'content="([^"]+)"', re.IGNORECASE)
    #: PDF bitstream link: /bitstream/handle/10810/XXXXX/....pdf?sequence=...
    _PDF_RE = re.compile(r'href="(/bitstream/handle/[^"]+\.pdf[^"]*)"',
                         re.IGNORECASE)
    #: Item URLs in sitemap leaves.
    _HANDLE_RE = re.compile(r'<loc>([^<]*/handle/[^<]+)</loc>')

    def __init__(self, source_name: str, license: str, state,
                 session: requests.Session, tmp_dir: str | Path,
                 base_url: str | None = None,
                 max_docs: int | None = None,
                 delay_s: float = 1.0, retries: int = 3,
                 timeout: int = 30, on_error=None,
                 user_agent: str = DEFAULT_USER_AGENT) -> None:
        super().__init__(source_name, license, state, session, tmp_dir,
                         max_docs=max_docs, delay_s=delay_s, retries=retries,
                         timeout=timeout, on_error=on_error,
                         user_agent=user_agent)
        self.base_url = (base_url or self.ADDI_BASE).rstrip('/')
        self.sitemap_url = f'{self.base_url}/sitemap'

    # -------------------------------------------------------------- network
    def _get_text(self, url: str) -> str | None:
        """Polite GET; decompresses gzip even if the server omits
        ``Content-Encoding`` (the ADDI sitemap is served gzipped)."""
        r = self._get(url)
        if r is None:
            return None
        content = r.content
        if content[:2] == b'\x1f\x8b':
            try:
                content = gzip.decompress(content)
            except OSError:
                return None
        return content.decode('utf-8', errors='replace')

    # ------------------------------------------------------------- sitemap
    def _item_urls(self) -> list[str]:
        """Handle URLs from the sitemap index (order-preserving dedup)."""
        idx = self._get_text(self.sitemap_url)
        if idx is None:
            return []
        maps = re.findall(r'<loc>([^<]+)</loc>', idx)
        urls: list[str] = []
        for m in maps:
            txt = self._get_text(m)
            if txt is None:
                continue
            urls.extend(self._HANDLE_RE.findall(txt))
        return list(dict.fromkeys(urls))

    # --------------------------------------------------------------- item
    def _item_langs(self, html: str) -> list[str]:
        """Language codes declared in item metadata (lowercase)."""
        langs: list[str] = []
        for meta in self._LANG_META_RE.findall(html):
            m = self._CONTENT_RE.search(meta)
            if m:
                langs.append(m.group(1).strip().lower())
        return langs

    def _pdf_link(self, page_html: str) -> str | None:
        """Absolute URL of the item's PDF bitstream, or None."""
        m = self._PDF_RE.search(page_html)
        if not m:
            return None
        href = html.unescape(m.group(1))  # &amp; -> & (HTML attribute)
        return urljoin(self.base_url, href)

    # ---------------------------------------------------------------- iter
    def iter(self):
        for url in self._item_urls():
            if self._budget_reached():
                return
            if url in self.done:
                continue
            r = self._get(url)  # item HTML page
            if r is None:
                continue
            langs = self._item_langs(r.text)
            if not langs or not any(l in self.EU_LANGS for l in langs):
                self._mark_done(url)
                self._error('non_eu_lang')
                continue
            link = self._pdf_link(r.text)
            if link is None:
                self._mark_done(url)
                self._error('no_pdf')
                continue
            data = self._download(link)
            if data is None:
                continue
            text = self._extract(data, link)
            if not text:
                self._mark_done(url)
                continue
            fname = link.split('?')[0].rsplit('/', 1)[-1]
            doc = self._emit(url, text, {'file': fname, 'lang': langs[0]})
            if doc is not None:
                yield doc
            if self._budget_reached():
                return
