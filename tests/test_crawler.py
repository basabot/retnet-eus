"""Crawler tests: robots, same-domain, politeness, resume, and 429 handling (offline)."""
import time

from src.crawler import CrawlState, Crawler, normalize_url


class FakeResponse:
    def __init__(self, status_code=200, text='', content_type='text/html',
                 extra_headers=None):
        self.status_code = status_code
        self.text = text
        self.content = text.encode('utf-8')
        headers = {'Content-Type': content_type}
        if extra_headers:
            headers.update(extra_headers)
        self.headers = headers


class FakeSession:
    """Fake session: serves robots.txt and pages from a dict; records calls."""

    def __init__(self, pages, robots_txt=''):
        self.pages = pages
        self.robots_txt = robots_txt
        self.headers = {}
        self.calls = []

    def get(self, url, timeout=None, **kwargs):
        self.calls.append(url)
        if url.endswith('/robots.txt'):
            return FakeResponse(200, self.robots_txt, 'text/plain')
        return FakeResponse(200, self.pages.get(url, ''))


CFG = {'politeness': {'delay_s': 0.2, 'timeout_s': 2, 'retries': 1,
                      'max_pages_per_domain': 10, 'max_depth': 2,
                      'user_agent': 'test-ua'}}

ROBOTS = 'User-agent: *\nDisallow: /privado\n'

PAGES = {
    'http://example.com/':
        '<html><body><nav>'
        '<a href="/page2">2</a>'
        '<a href="http://other.com/x">ext</a>'
        '<a href="/privado/secret">priv</a>'
        '</nav><p>Lehenengo orria.</p></body></html>',
    'http://example.com/page2':
        '<html><body><p>Bigarren orria.</p></body></html>',
}


def make_crawler(pages=PAGES, robots=ROBOTS, cfg=CFG, **kw):
    session = FakeSession(pages, robots)
    state = CrawlState()
    return Crawler(cfg, state, session=session, **kw), state, session


def test_robots_disallow_contabilizado():
    crawler, state, _ = make_crawler()
    urls = [url for url, _ in crawler.crawl('http://example.com/')]
    assert 'http://example.com/' in urls
    assert 'http://example.com/page2' in urls
    assert 'http://example.com/privado/secret' not in urls
    assert state.counters['robots'] == 1


def test_same_domain_filtro():
    crawler, state, session = make_crawler()
    list(crawler.crawl('http://example.com/'))
    assert all('other.com' not in c for c in session.calls)
    assert 'http://other.com/x' not in state.visited


def test_delay_respetado_entre_fetchs():
    crawler, _, session = make_crawler()
    t0 = time.monotonic()
    n = sum(1 for _ in crawler.crawl('http://example.com/'))
    elapsed = time.monotonic() - t0
    assert n == 2
    # robots + 2 pages = 3 domain requests -> >= 2 sleeps of 0.2 s
    assert elapsed >= 0.35, f'delay not respected: {elapsed:.3f}s'
    assert len(session.calls) == 3


def test_content_type_no_html_rechazado():
    pages = {'http://example.com/pdf': 'x'}

    class PdfSession(FakeSession):
        def get(self, url, timeout=None, **kwargs):
            self.calls.append(url)
            if url.endswith('/robots.txt'):
                return FakeResponse(200, '', 'text/plain')
            return FakeResponse(200, 'x', 'application/pdf')

    state = CrawlState()
    crawler = Crawler(CFG, state, session=PdfSession(pages, ''))
    urls = list(crawler.crawl('http://example.com/pdf'))
    assert urls == []
    assert state.counters['http_error'] >= 1


def test_utf8_estrito_rechazo_contabilizado():
    class Latin1Session(FakeSession):
        def get(self, url, timeout=None, **kwargs):
            if url.endswith('/robots.txt'):
                return FakeResponse(200, '', 'text/plain')
            r = FakeResponse(200, '', 'text/html')
            r.content = b'caf\xe9'  # latin-1: invalid under strict UTF-8
            return r

    state = CrawlState()
    crawler = Crawler(CFG, state, session=Latin1Session({}, ''))
    urls = list(crawler.crawl('http://example.com/p'))
    assert urls == []
    assert state.counters['utf8'] == 1


def test_fetch_reintenta_429_y_recupera():
    """429 x2 -> backoff -> 200: page is yielded without counting http_error."""
    cfg3 = {'politeness': {**CFG['politeness'], 'retries': 3, 'delay_s': 0.0}}

    class FlakySession(FakeSession):
        def __init__(self):
            super().__init__(PAGES, '')
            self.page_calls = 0

        def get(self, url, timeout=None, **kwargs):
            self.calls.append(url)
            if url.endswith('/robots.txt'):
                return FakeResponse(200, '', 'text/plain')
            self.page_calls += 1
            if self.page_calls <= 2:
                return FakeResponse(429, '', 'text/html',
                                    extra_headers={'Retry-After': '0'})
            return FakeResponse(200, PAGES['http://example.com/'], 'text/html')

    state = CrawlState()
    crawler = Crawler(cfg3, state, session=FlakySession(), backoff_base=0.0)
    urls = [u for u, _ in crawler.crawl('http://example.com/', name='flaky')]
    assert 'http://example.com/' in urls
    assert state.counters.get('http_error', 0) == 0


def test_resume_restaura_frontera(tmp_path):
    """Partial first pass -> checkpoint -> resume picks up remaining URLs."""
    crawler, state, _ = make_crawler()
    gen = crawler.crawl('http://example.com/', name='ejemplo')
    first_url, _ = next(gen)          # consume only the seed
    assert first_url == 'http://example.com/'
    gen.close()                       # simulated crash mid-source
    state.save(tmp_path / 'state.json')

    # persisted frontier contains the not-yet-visited pages
    saved = CrawlState.load(tmp_path / 'state.json')
    pendientes = [u for u, _ in saved.cursors['ejemplo']['frontier']]
    assert 'http://example.com/page2' in pendientes
    assert 'http://example.com/privado/secret' in pendientes

    # resume with fresh crawler: does NOT restart from the seed
    crawler2 = Crawler(CFG, saved, session=FakeSession(PAGES, ROBOTS))
    urls = [u for u, _ in crawler2.crawl('http://example.com/', name='ejemplo')]
    assert urls == ['http://example.com/page2']
    assert 'http://example.com/' not in urls          # already visited
    assert saved.counters['robots'] == 1              # disallowed by robots
    assert saved.cursors['ejemplo']['frontier'] == []  # source completed


def test_resume_no_reprocesa_fuente_completada(tmp_path):
    crawler, state, _ = make_crawler()
    list(crawler.crawl('http://example.com/', name='ejemplo'))
    state.save(tmp_path / 'state.json')
    saved = CrawlState.load(tmp_path / 'state.json')
    crawler2 = Crawler(CFG, saved, session=FakeSession(PAGES, ROBOTS))
    urls = [u for u, _ in crawler2.crawl('http://example.com/', name='ejemplo')]
    assert urls == []  # empty persisted frontier = source finished


def test_checkpoint_roundtrip(tmp_path):
    st = CrawlState()
    st.visited = {'http://a/1', 'http://a/2'}
    st.count('dup')
    st.count('dup')
    st.count('short')
    st.approved = 7
    st.corpus_bytes = 1234
    st.cursors = {'txikipedia': {'apcontinue': 'Martín'},
                  'ikasbil': {'frontier': [['http://x/a', 1], ['http://x/b', 2]]}}
    path = tmp_path / 'state.json'
    st.save(path)
    loaded = CrawlState.load(path)
    assert loaded.visited == st.visited
    assert dict(loaded.counters) == {'dup': 2, 'short': 1}
    assert loaded.approved == 7
    assert loaded.corpus_bytes == 1234
    assert loaded.cursors == st.cursors


def test_robots_usa_scheme_de_la_semilla():
    """robots.txt is requested using the seed URL's scheme (not hardcoded https)."""
    pages = {'http://insecure.com/': '<p>x</p>'}

    class HttpOnlySession(FakeSession):
        def get(self, url, timeout=None, **kwargs):
            self.calls.append(url)
            if url.endswith('/robots.txt'):
                # fail anything that is NOT http:// (hardcoded https would fail here)
                if not url.startswith('http://'):
                    raise ConnectionError('no tls en este host de prueba')
                return FakeResponse(200, '', 'text/plain')
            return FakeResponse(200, pages.get(url, ''), 'text/html')

    session = HttpOnlySession(pages, '')
    state = CrawlState()
    crawler = Crawler(CFG, state, session=session)
    urls = [u for u, _ in crawler.crawl('http://insecure.com/')]
    assert urls == ['http://insecure.com/']


def test_normalize_url():
    assert normalize_url(
        'HTTP://Example.com/p?utm_source=x&id=1#frag') == 'http://example.com/p?id=1'
    assert normalize_url('http://example.com') == 'http://example.com/'
