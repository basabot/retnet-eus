"""Basque press and magazine sources.

Supports mixed registers (narrative, encyclopedic, journalistic) with
mandatory politeness/robots compliance and fastText validation (web 0.95 /
books 0.85).

Live-verified layouts (2026-08-17):

- ``berria.eus``: sitemap_index.xml -> monthly sitemaps ``102_berria_eu_YYYY_MM.xml``
  (498 articles/month; ~282 sitemaps = full archive since ~2003). Articles:
  ``/<section>/<slug>_<id>_102.html``. robots.txt: unrestricted.
- ``gara.naiz.eus``: ``sitemap_gara.xml`` (daily index ``paperezkoa/YYYYMMDD/``)
  -> each day lists ~86 articles ``/idatzia/YYYYMMDD/artNNNNNN.php``.
  HTML is **ISO-8859-1** (forced decode). naiz robots.txt: allowed.
- ``orain.eus`` (successor to eitb.eus/eu/albisteak, which 301-redirects):
  sections ``/eu/aktualitatea/<cat>/`` with ``?page=N`` pagination (data-page).
  robots.txt: allows all.
- ``zuzeu.eus`` (WordPress): ``post-sitemap.xml`` (1001 posts). robots: allowed.
- ``jakin.eus`` (WordPress): ``post-sitemap.xml`` (801 posts). robots: allowed.
- ``zientzia.eus`` (successor to unresponsive zt.elhuyar.eus): RSS feed
  ``/feed/`` + magazine ``/aldizkaria/NNN/``. robots: allowed.

Excluded: ``ikasbil.eus`` (unreachable from this network) and ``ueu.eus``
(React app without sitemap: low yield).
``argia.eus`` is crawlable (``User-agent: *`` has no ``Disallow: /``;
``Disallow: /`` rules target specific SEO bots), but requires
``Crawl-delay: 20``, honored via ``delay_s: 20`` (see ``argia_hemeroteka``).

Enumeration modes (config spec ``mode``):

- ``sitemap``: XML index (+ filter) -> article URLs (LAZY enumeration:
  sub-sitemaps are traversed one by one without materializing the full index).
- ``rss``: RSS/Atom feed -> article URLs.
- ``sections``: fixed sections with ``?page=N`` pagination.
- ``gara_days``: daily index -> day page -> articles (ISO-8859-1).
- ``argia_hemeroteka``: years -> magazine issues -> articles
  (``delay_s`` must be >= Argia's robots Crawl-delay of 20).

Section filtering (all modes): ``section_allow`` / ``section_exclude`` are
regexes matched against the FIRST path segment of the article URL
(e.g., Berria: ``section_exclude: '^(kirola|bizigiro|...)'``).

Streaming/resume matches the other sources: URLs in
``state.cursors[<source>]['done']``; per-domain politeness ``delay_s``;
backoff retries; errors reported via ``on_error``.
"""
from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import requests
from bs4 import BeautifulSoup

from .sources import DEFAULT_USER_AGENT, RawDoc

log = logging.getLogger(__name__)

#: Retryable HTTP status codes.
RETRYABLE = (429, 500, 502, 503, 504)

#: Gara article path: /idatzia/YYYYMMDD/artNNNNNN.php
_GARA_ART_RE = re.compile(r'/idatzia/\d{8}/art\d+\.php')

#: Gara archive day path: paperezkoa/YYYYMMDD/
_GARA_DAY_RE = re.compile(r'/paperezkoa/\d{8}/$')

#: Argia magazine issue path: /argia-astekaria/NNNN
_ARGIA_NUM_RE = re.compile(r'/argia-astekaria/(\d{3,4})["/]')

#: Argia article path: /argia-astekaria/NNNN/<slug> (no query or fragment)
_ARGIA_ART_RE = re.compile(r'/argia-astekaria/\d{3,4}/[^"\s#?]+')


class PressSource:
    """Press source enumerated via sitemap, RSS, sections, Gara days, or Argia archive."""

    def __init__(
        self,
        source_name: str,
        license: str,
        spec: dict,
        state,
        session: requests.Session | None = None,
        max_docs: int | None = None,
        delay_s: float = 1.0,
        retries: int = 3,
        timeout: int = 20,
        on_error=None,
        user_agent: str = DEFAULT_USER_AGENT,
    ) -> None:
        self.source_name = source_name
        self.license = license
        self.spec = spec
        self.state = state
        self.session = session or requests.Session()
        self.max_docs = max_docs
        self.delay_s = float(delay_s)
        self.retries = int(retries)
        self.timeout = timeout
        self.on_error = on_error
        self.user_agent = user_agent
        self.encoding = str(spec.get('html_encoding', 'utf-8'))
        # Section filter (first path segment): allow/exclude regexes.
        # Applied to ALL article URLs across every mode.
        self.section_allow = (
            re.compile(spec['section_allow']) if spec.get('section_allow') else None)
        self.section_exclude = (
            re.compile(spec['section_exclude']) if spec.get('section_exclude') else None)
        cursor = self.state.cursors.get(source_name)
        self.done: set[str] = set(cursor.get('done', [])) if isinstance(cursor, dict) else set()
        self.emitted = 0
        self._last_request = 0.0

    # -------------------------------------------------------------- politeness
    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request
        wait = self.delay_s - elapsed
        if wait > 0:
            time.sleep(wait)
        self._last_request = time.monotonic()

    def _get(self, url: str) -> str | None:
        """Polite GET with retries; returns decoded text or None."""
        for attempt in range(self.retries):
            self._throttle()
            try:
                r = self.session.get(url, timeout=self.timeout,
                                     headers={'User-Agent': self.user_agent})
            except requests.RequestException as exc:
                log.warning("press %s: network error %s (attempt %d/%d): %s",
                            self.source_name, url, attempt + 1,
                            self.retries, exc)
                time.sleep(0.5 * (2 ** attempt))
                continue
            if r.status_code in RETRYABLE:
                wait = min(60.0, float(r.headers.get('Retry-After', 0) or 0)
                           or 0.5 * (2 ** attempt))
                time.sleep(wait)
                continue
            if r.status_code != 200:
                log.warning("press %s: HTTP %d on %s", self.source_name,
                            r.status_code, url)
                self._error('http_error')
                return None
            return r.content.decode(self.encoding, errors='replace')
        self._error('http_error')
        return None

    def _error(self, reason: str) -> None:
        if self.on_error is not None:
            self.on_error(reason)

    def _mark_done(self, url: str) -> None:
        self.done.add(url)
        self.state.cursors[self.source_name] = {'done': sorted(self.done)}

    # ------------------------------------------------------------ enumeration
    def _iter_sitemap_locs(self, url: str, index_filter: str):
        """Lazy: walk sitemapindex -> sub-sitemaps one by one (generator).

        Unlike eager loading, sub-sitemaps are NOT all materialized before
        yielding the first article URL: the build starts as soon as the first
        leaf arrives (essential for Berria's 282 monthly sitemaps) and resume
        avoids re-enumerating everything upfront.
        """
        text = self._get(url)
        if text is None:
            return
        locs = re.findall(r'<loc>([^<]+)</loc>', text)
        if not locs:
            return
        if 'sitemapindex' in text[:500].lower():
            for loc in locs:
                if index_filter and index_filter not in loc:
                    continue
                yield from self._iter_sitemap_locs(loc, '')
        else:
            yield from locs

    def _iter_sitemap_urls(self, index_filter: str, entry_filter: str):
        """Article URLs from the spec sitemaps (lazy generator)."""
        for ix in self.spec.get('index_urls', []):
            for loc in self._iter_sitemap_locs(ix, index_filter):
                if entry_filter and not re.search(entry_filter, loc):
                    continue
                yield loc

    def _iter_rss_urls(self):
        """Article URLs from RSS/Atom feeds (generator)."""
        for feed in self.spec.get('feed_urls', []):
            text = self._get(feed)
            if text is None:
                continue
            soup = BeautifulSoup(text, 'xml')
            for item in soup.find_all('item'):
                link = item.find('link')
                if link and link.get_text(strip=True):
                    yield link.get_text(strip=True)

    def _iter_section_urls(self):
        """Article URLs from paginated sections (Orain)."""
        base = self.spec.get('base_url', '')
        for sec in self.spec.get('sections', []):
            page = 1
            while True:
                url = f'{base}{sec}' + (f'?page={page}' if page > 1 else '')
                html = self._get(url)
                if html is None:
                    break
                found = self._extract_section_links(base, html)
                yield from found
                # pagination div indicates total page count
                max_page = self._max_section_page(html)
                if page >= max_page or not found:
                    break
                page += 1

    def _iter_gara_urls(self):
        """Article URLs from Gara's daily archive (lazy generator)."""
        for ix in self.spec.get('index_urls', []):
            text = self._get(ix)
            if text is None:
                continue
            for day_url in re.findall(r'<loc>([^<]+)</loc>', text):
                if not _GARA_DAY_RE.search(day_url):
                    continue
                html = self._get(day_url)
                if html is None:
                    continue
                base = day_url.rstrip('/') + '/'
                for m in _GARA_ART_RE.finditer(html):
                    yield urljoin(base, m.group(0))

    def _iter_argia_urls(self):
        """Article URLs from Argia (archive by year -> issues -> slugs).

        Live-verified structure (2026-08-17):
          /argia-astekaria/hemeroteka/<year>  lists issues for the year
          /argia-astekaria/NNNN               lists articles in the issue
          /argia-astekaria/NNNN/<slug>        article page (outside Disallow
                                              paths: azala, komunitatea,
                                              bilaketa, albistea-z, ...)
        """
        base = self.spec.get('base_url', 'https://www.argia.eus')
        for year in self.spec.get('years', []):
            html = self._get(f'{base}/argia-astekaria/hemeroteka/{year}')
            if html is None:
                continue
            for num in _ARGIA_NUM_RE.findall(html):
                num_html = self._get(f'{base}/argia-astekaria/{num}')
                if num_html is None:
                    continue
                for slug in _ARGIA_ART_RE.findall(num_html):
                    yield f'{base}{slug}'

    def _url_section(self, url: str) -> str:
        """First path segment (the section in /<section>/<slug>)."""
        p = urlsplit(url).path.lstrip('/')
        return p.split('/')[0] if '/' in p else p

    def _section_ok(self, url: str) -> bool:
        """True if the URL passes the spec's allow/exclude section filter."""
        sec = self._url_section(url)
        if self.section_allow and not self.section_allow.search(sec):
            return False
        if self.section_exclude and self.section_exclude.search(sec):
            return False
        return True

    def _iter_article_urls(self):
        """Article URLs for the configured spec mode (lazy generator).

        Section filtering (allow/exclude) is applied here so it covers
        all enumeration modes uniformly.
        """
        mode = self.spec.get('mode', 'sitemap')
        if mode == 'sitemap':
            urls = self._iter_sitemap_urls(
                self.spec.get('index_filter', ''),
                self.spec.get('entry_filter', ''))
        elif mode == 'rss':
            urls = self._iter_rss_urls()
        elif mode == 'sections':
            urls = self._iter_section_urls()
        elif mode == 'gara_days':
            urls = self._iter_gara_urls()
        elif mode == 'argia_hemeroteka':
            urls = self._iter_argia_urls()
        else:
            raise ValueError(f'modo de prensa desconocido: {mode}')
        for url in urls:
            if not self._section_ok(url):
                continue
            yield url

    def _article_urls(self) -> list[str]:
        """Full URL list (compat); avoid in gara_days mode."""
        return list(self._iter_article_urls())

    def _extract_section_links(self, base: str, html: str) -> list[str]:
        """Relative article links from a section listing page (Orain)."""
        pattern = re.compile(
            r'href="[^"]*?(/eu/aktualitatea/[^"]+/\d{4}/\d{2}/\d{2}/[^"]+/)"')
        found = [urljoin(base, m.group(1))
                 for m in pattern.finditer(html)]
        return list(dict.fromkeys(found))

    @staticmethod
    def _max_section_page(html: str) -> int:
        pages = [int(p) for p in re.findall(r'data-page="(\d+)"', html)]
        return max(pages) if pages else 1

    # ------------------------------------------------------------------ iter
    def iter(self):
        seen: set[str] = set()
        for url in self._iter_article_urls():
            if self.max_docs is not None and self.emitted >= self.max_docs:
                return
            if url in self.done or url in seen:
                continue
            seen.add(url)
            html = self._get(url)
            if html is None:
                continue
            # if the URL has no article body (e.g., section page), the validator
            # rejects it as 'short'/'non_eu'; mark done either way
            doc = RawDoc(url=url, text_or_html=html, is_plain_text=False,
                         source=self.source_name, license=self.license,
                         meta={})
            self._mark_done(url)
            self.emitted += 1
            yield doc
