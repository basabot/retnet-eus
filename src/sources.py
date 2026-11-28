"""Source connectors sharing the ``iter() -> Iterable[RawDoc]`` interface.

- ``WikiApiSource``: MediaWiki Action API (generator=allpages +
  prop=extracts&explaintext) — plain text without HTML scraping. Includes
  politeness (configurable delay, Api-User-Agent) and resilience (backoff
  retries on 429/500/502/503/504 honoring Retry-After, ``maxlag=5``).
  Persistent errors are reported via ``on_error`` (never silently truncated).
- ``HtmlSource``: HTML seed delegating to :mod:`src.crawler` (persistent
  BFS frontier keyed by source name).
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Iterator
from urllib.parse import quote

import requests

log = logging.getLogger(__name__)

#: Default crawler User-Agent (UA and Api-User-Agent headers).
DEFAULT_USER_AGENT = 'retnet-eus-crawler/0.1 (+contacto local)'

#: Retryable API HTTP status codes.
RETRYABLE_STATUS = (429, 500, 502, 503, 504)

#: Defensive cap when honoring Retry-After (prevents pipeline stalls).
MAX_RETRY_AFTER = 60.0


@dataclass
class RawDoc:
    """Raw document yielded by a source."""
    url: str
    text_or_html: str
    is_plain_text: bool
    source: str
    license: str
    meta: dict = field(default_factory=dict)


def find_source_spec(cfg: dict, name: str) -> dict | None:
    """Look up a source spec by name across all config source groups."""
    srcs = cfg.get('sources', {})
    for kind in ('wiki_api', 'html', 'booktegi', 'susa', 'ipuina', 'prensa',
                 'wikidump', 'oscar', 'addi', 'euscrawl', 'culturax'):
        for spec in srcs.get(kind, []):
            if spec.get('name') == name:
                return spec
    return None


class WikiApiSource:
    """Iterate pages in a wiki namespace via the MediaWiki Action API.

    - Politeness: minimum ``delay_s`` between requests and identifiable
      ``User-Agent``/``Api-User-Agent`` headers.
    - Resilience: exponential backoff retries on retryable status codes
      (honoring ``Retry-After``), network errors, and invalid JSON;
      ``maxlag=5`` on every query.
    - ``cursor``: MediaWiki continuation dict (resume-safe).
    - ``on_error(reason)``: callback invoked if the source is abandoned
      after exhausting retries (e.g., ``state.count('http_error')``).
    """

    def __init__(
        self,
        api_url: str,
        namespace: int,
        source_name: str,
        license: str,
        session: requests.Session | None = None,
        max_pages: int | None = None,
        cursor: dict | None = None,
        timeout: int = 30,
        on_cursor: Callable[[dict], None] | None = None,
        on_error: Callable[[str], None] | None = None,
        user_agent: str = DEFAULT_USER_AGENT,
        delay_s: float = 1.0,
        retries: int = 3,
        backoff_base: float = 1.0,
    ) -> None:
        self.api_url = api_url
        self.namespace = int(namespace)
        self.source_name = source_name
        self.license = license
        self.session = session or requests.Session()
        self.max_pages = max_pages
        self.cursor = cursor
        self.timeout = timeout
        self.on_cursor = on_cursor
        self.on_error = on_error
        self.user_agent = user_agent
        self.delay_s = float(delay_s)
        self.retries = int(retries)
        self.backoff_base = float(backoff_base)
        self._last_request = 0.0

    # -------------------------------------------------------------- utilities
    def _article_url(self, title: str) -> str:
        base = self.api_url.rsplit('/w/api.php', 1)[0]
        return f"{base}/wiki/{quote(title.replace(' ', '_'), safe='')}"

    def _throttle(self) -> None:
        """Minimum delay between API requests (politeness)."""
        elapsed = time.monotonic() - self._last_request
        wait = self.delay_s - elapsed
        if wait > 0:
            time.sleep(wait)
        self._last_request = time.monotonic()

    def _sleep_retry(self, attempt: int, headers: dict | None) -> None:
        """Exponential backoff honoring Retry-After (defensive cap)."""
        backoff = self.backoff_base * (2 ** attempt)
        retry_after = 0.0
        try:
            retry_after = float((headers or {}).get('Retry-After', ''))
        except (TypeError, ValueError):
            pass
        wait = max(backoff, min(retry_after, MAX_RETRY_AFTER))
        if wait > 0:
            log.info("wiki api %s: waiting %.1fs before retry",
                     self.source_name, wait)
            time.sleep(wait)

    def _get(self, params: dict) -> dict | None:
        """Polite API GET with retries; returns None once retries are exhausted."""
        headers = {'Api-User-Agent': self.user_agent}
        for attempt in range(self.retries):
            self._throttle()
            try:
                r = self.session.get(self.api_url, params=params,
                                     timeout=self.timeout, headers=headers)
            except requests.RequestException as exc:
                log.warning("wiki api %s network error (attempt %d/%d): %s",
                            self.source_name, attempt + 1, self.retries, exc)
                self._sleep_retry(attempt, None)
                continue
            if r.status_code in RETRYABLE_STATUS:
                log.warning("wiki api %s HTTP %d (attempt %d/%d)",
                            self.source_name, r.status_code,
                            attempt + 1, self.retries)
                self._sleep_retry(attempt, r.headers)
                continue
            if r.status_code != 200:
                log.error("wiki api %s HTTP %d: abandoning source",
                          self.source_name, r.status_code)
                return None
            try:
                return r.json()
            except ValueError as exc:
                log.warning("wiki api %s invalid JSON (attempt %d/%d): %s",
                            self.source_name, attempt + 1, self.retries, exc)
                self._sleep_retry(attempt, None)
                continue
        log.error("wiki api %s: retries exhausted, abandoning source",
                  self.source_name)
        return None

    # ------------------------------------------------------------------ iter
    def iter(self) -> Iterator[RawDoc]:
        params = {
            'action': 'query',
            'generator': 'allpages',
            'gapnamespace': str(self.namespace),
            'gaplimit': '20',  # max compatible with exlimit=20 (explaintext)
            'prop': 'extracts',
            'explaintext': '1',
            'exlimit': 'max',
            'maxlag': '5',
            'format': 'json',
            'formatversion': '2',
        }
        cont: dict | None = self.cursor
        emitted = 0
        while True:
            # Canonical MediaWiki continuation: merge the full dict
            # (includes apcontinue/excontinue as needed).
            if cont:
                params.update({k: v for k, v in cont.items() if k != 'continue'})
            data = self._get(params)
            if data is None:
                # Persistent error: notify caller (never fail silently).
                if self.on_error is not None:
                    self.on_error('http_error')
                return
            for page in data.get('query', {}).get('pages', []):
                title = page.get('title', '')
                extract = page.get('extract', '')
                if not extract:
                    continue  # stubs/redirects: validator would reject as 'short'
                emitted += 1
                yield RawDoc(
                    url=self._article_url(title),
                    text_or_html=extract,
                    is_plain_text=True,
                    source=self.source_name,
                    license=self.license,
                    meta={'title': title},
                )
                if self.max_pages is not None and emitted >= self.max_pages:
                    return
            cont = data.get('continue')
            if self.on_cursor and cont:
                self.on_cursor(dict(cont))
            if not cont:
                return


class HtmlSource:
    """HTML seed: walks the crawler frontier and yields raw HTML.

    ``name`` = source name: key under which the crawler persists its pending
    frontier in ``state.cursors`` (resume-safe).
    """

    def __init__(self, seed: str, source_name: str, license: str, crawler) -> None:
        self.seed = seed
        self.source_name = source_name
        self.license = license
        self.crawler = crawler

    def iter(self) -> Iterator[RawDoc]:
        for url, html in self.crawler.crawl(self.seed, name=self.source_name):
            yield RawDoc(
                url=url,
                text_or_html=html,
                is_plain_text=False,
                source=self.source_name,
                license=self.license,
            )
