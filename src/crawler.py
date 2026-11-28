"""HTML crawler with per-domain BFS frontier, politeness, and checkpointing.

Enforces robots.txt, per-domain rate-limiting (delay >= 1 s), identifiable
User-Agent, and strict UTF-8 decoding. Resumable state is stored in
``state.json`` with rejection counters by reason.

Resume-safe: each source's pending frontier is persisted in
``state.cursors[name]['frontier']`` at every step, so resuming continues
where it left off without re-crawling already-visited seeds.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator
from urllib import robotparser
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

import requests
from bs4 import BeautifulSoup

log = logging.getLogger(__name__)

USER_AGENT = "retnet-eus-crawler/0.1 (+contacto local)"

#: Query-string prefixes treated as tracking junk.
JUNK_QUERY_PREFIXES = ('utm_', 'fbclid', 'gclid', 'mc_eid', 'ref_')

#: Tracked rejection reasons.
REJECT_REASONS = ('short', 'non_eu', 'bilingual', 'code', 'dup',
                  'utf8', 'http_error', 'robots')

#: HTTP status codes retried with backoff.
RETRYABLE_STATUS = (429, 503)

#: Defensive cap when honoring Retry-After (prevents pipeline stalls).
MAX_RETRY_AFTER = 60.0


def normalize_url(url: str) -> str:
    """Lowercase scheme/netloc, strip fragment and tracking query params."""
    s = urlsplit(url)
    q = urlencode([(k, v) for k, v in parse_qsl(s.query)
                   if not any(k.startswith(p) for p in JUNK_QUERY_PREFIXES)])
    return urlunsplit((s.scheme.lower(), s.netloc.lower(), s.path or '/', q, ''))


@dataclass
class CrawlState:
    """Resumable pipeline state (crawler + corpus).

    ``count``/``save`` are thread-safe (counters are updated from multiple
    threads in parallel builds; ``visited.add`` is atomic under the GIL).
    """
    visited: set = field(default_factory=set)
    counters: Counter = field(default_factory=Counter)
    approved: int = 0
    corpus_bytes: int = 0
    cursors: dict = field(default_factory=dict)
    _lock: threading.RLock = field(default_factory=threading.RLock,
                                   repr=False, compare=False)

    def count(self, reason: str) -> None:
        with self._lock:
            self.counters[reason] += 1

    def snapshot(self) -> dict:
        """Consistent copy of state (for thread-safe ``save`` calls)."""
        with self._lock:
            return {
                'visited': sorted(self.visited),
                'counters': dict(self.counters),
                'approved': self.approved,
                'corpus_bytes': self.corpus_bytes,
                'cursors': self.cursors,
            }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + '.tmp')
        tmp.write_text(json.dumps(self.snapshot(), ensure_ascii=False),
                       encoding='utf-8')
        tmp.replace(p)

    @classmethod
    def load(cls, path: str | Path) -> 'CrawlState':
        p = Path(path)
        if not p.exists():
            return cls()
        d = json.loads(p.read_text(encoding='utf-8'))
        return cls(
            visited=set(d.get('visited', [])),
            counters=Counter(d.get('counters', {})),
            approved=int(d.get('approved', 0)),
            corpus_bytes=int(d.get('corpus_bytes', 0)),
            cursors=dict(d.get('cursors', {})),
        )


class Crawler:
    """Polite per-seed BFS frontier (robots.txt + per-domain delay)."""

    def __init__(self, config: dict, state: CrawlState,
                 session: requests.Session | None = None,
                 max_pages_override: int | None = None,
                 backoff_base: float = 0.5,
                 url_filter: Callable[[str], bool] | None = None) -> None:
        """``url_filter``: optional callable restricting which URLs are
        crawled (e.g., only narrative sections of a site)."""
        p = config.get('politeness', {})
        self.delay = float(p.get('delay_s', 1.0))
        self.timeout = int(p.get('timeout_s', 10))
        self.retries = int(p.get('retries', 3))
        self.max_pages = int(max_pages_override or p.get('max_pages_per_domain', 2000))
        self.max_depth = int(p.get('max_depth', 3))
        self.user_agent = str(p.get('user_agent', USER_AGENT))
        self.backoff_base = float(backoff_base)
        self.url_filter = url_filter
        self.state = state
        self.session = session or requests.Session()
        self.session.headers['User-Agent'] = self.user_agent
        self._robots: dict[str, robotparser.RobotFileParser] = {}
        self._last_fetch: dict[str, float] = {}
        self._fetched: Counter = Counter()

    # ------------------------------------------------------------------ robots
    def robots(self, scheme: str, netloc: str) -> robotparser.RobotFileParser:
        """Cached RobotFileParser per domain (using source URL scheme)."""
        if netloc not in self._robots:
            rp = robotparser.RobotFileParser()
            try:
                self._polite_wait(netloc)
                r = self.session.get(f'{scheme}://{netloc}/robots.txt',
                                     timeout=self.timeout)
                rp.parse(r.text.splitlines() if r.status_code == 200 else [])
            except requests.RequestException as exc:
                log.warning("robots.txt unreachable (%s): allowing all", exc)
                rp.parse([])
            self._robots[netloc] = rp
        return self._robots[netloc]

    def allowed(self, url: str) -> bool:
        s = urlsplit(url)
        if not self.robots(s.scheme, s.netloc).can_fetch(self.user_agent, url):
            self.state.count('robots')
            return False
        return True

    # -------------------------------------------------------------- politeness
    def _polite_wait(self, netloc: str) -> None:
        now = time.monotonic()
        last = self._last_fetch.get(netloc)
        if last is not None:
            wait = self.delay - (now - last)
            if wait > 0:
                time.sleep(wait)
        self._last_fetch[netloc] = time.monotonic()

    def _backoff_sleep(self, attempt: int, headers: dict | None) -> None:
        """Exponential backoff honoring Retry-After (with defensive cap)."""
        wait = self.backoff_base * (2 ** attempt)
        retry_after = 0.0
        try:
            retry_after = float((headers or {}).get('Retry-After', ''))
        except (TypeError, ValueError):
            pass
        wait = max(wait, min(retry_after, MAX_RETRY_AFTER))
        if wait > 0:
            log.info("backoff: waiting %.1fs", wait)
            time.sleep(wait)

    # ------------------------------------------------------------------ fetch
    def fetch(self, url: str) -> requests.Response | None:
        """GET with retries/backoff (429/503 and network errors); None on failure."""
        for attempt in range(self.retries):
            try:
                self._polite_wait(urlsplit(url).netloc)
                r = self.session.get(url, timeout=self.timeout)
            except requests.RequestException as exc:
                log.warning("fetch %s attempt %d: %s", url, attempt + 1, exc)
                self._backoff_sleep(attempt, None)
                continue
            if r.status_code in RETRYABLE_STATUS:
                log.info("fetch %s -> HTTP %d (retryable), attempt %d",
                         url, r.status_code, attempt + 1)
                self._backoff_sleep(attempt, r.headers)
                continue
            if r.status_code != 200:
                log.info("fetch %s -> HTTP %d", url, r.status_code)
                self.state.count('http_error')
                return None
            ctype = r.headers.get('Content-Type', '').lower()
            if not ctype.startswith('text/html'):
                log.info("fetch %s -> content-type %s (not html)", url, ctype)
                self.state.count('http_error')
                return None
            return r
        self.state.count('http_error')
        return None

    def decode(self, content: bytes) -> str | None:
        """Strict UTF-8 decode; returns None (counting 'utf8') on failure."""
        try:
            return content.decode('utf-8', errors='strict')
        except UnicodeDecodeError:
            self.state.count('utf8')
            return None

    # ------------------------------------------------------------------- links
    def extract_links(self, base_url: str, html: str) -> list[str]:
        soup = BeautifulSoup(html, 'lxml')
        links: list[str] = []
        for a in soup.find_all('a', href=True):
            links.append(normalize_url(urljoin(base_url, a['href'])))
        return links

    def _followable(self, url: str, seed_netloc: str) -> bool:
        s = urlsplit(url)
        return (s.scheme in ('http', 'https')
                and s.netloc == seed_netloc
                and url not in self.state.visited
                and (self.url_filter is None or self.url_filter(url)))

    # ------------------------------------------------------------------- crawl
    def crawl(self, seed: str, name: str | None = None) -> Iterator[tuple[str, str]]:
        """BFS from ``seed``; yields (url, html) for valid pages.

        The pending frontier is saved in ``state.cursors[name]['frontier']``
        after each step (before yielding), so any subsequent ``state.save()``
        captures a consistent frontier and resume continues with pending pages
        instead of restarting. An empty persisted frontier means completed.
        """
        start = normalize_url(seed)
        if self.url_filter is not None and not self.url_filter(start):
            log.warning("crawl: seed %s blocked by url_filter", start)
            return
        key = name or urlsplit(start).netloc
        seed_netloc = urlsplit(start).netloc
        saved = self.state.cursors.get(key)
        frontier: deque[tuple[str, int]]
        if isinstance(saved, dict) and 'frontier' in saved:
            frontier = deque((str(u), int(d)) for u, d in saved['frontier'])
        else:
            frontier = deque([(start, 0)])

        def snapshot() -> None:
            self.state.cursors[key] = {'frontier': [[u, d] for u, d in frontier]}

        while frontier and self._fetched[seed_netloc] < self.max_pages:
            url, depth = frontier.popleft()
            if url in self.state.visited:
                snapshot()
                continue
            self.state.visited.add(url)
            if not self.allowed(url):
                snapshot()
                continue
            r = self.fetch(url)
            if r is None:
                snapshot()
                continue
            text = self.decode(r.content)
            if text is None:
                snapshot()
                continue
            self._fetched[seed_netloc] += 1
            # Discover links BEFORE yielding so the frontier snapshot remains
            # consistent even if the consumer aborts here.
            if depth < self.max_depth:
                for link in self.extract_links(url, text):
                    if self._followable(link, seed_netloc):
                        frontier.append((link, depth + 1))
            snapshot()
            yield url, text
        if not frontier:
            # Source complete: persist empty frontier so resume won't re-emit.
            snapshot()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 1 crawler (polite BFS frontier)")
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--dry-run', action='store_true',
                        help='show seeds/plan without making requests')
    parser.add_argument('--max-pages', type=int, default=None)
    args = parser.parse_args()

    import yaml
    with open(args.config, encoding='utf-8') as f:
        config = yaml.safe_load(f)
    srcs = config.get('sources', {})
    print("wiki_api sources:", [s['name'] for s in srcs.get('wiki_api', [])])
    print("html sources:", [s['name'] for s in srcs.get('html', [])])
    if args.dry_run:
        print("(dry-run: no requests)")
        return
    state = CrawlState.load(config['corpus']['state'])
    crawler = Crawler(config, state, max_pages_override=args.max_pages)
    logging.basicConfig(level=logging.INFO)
    for html_src in srcs.get('html', []):
        print(f"crawling {html_src['seed']} ...")
        for url, _ in crawler.crawl(html_src['seed'], name=html_src['name']):
            print(url)


if __name__ == '__main__':
    main()
