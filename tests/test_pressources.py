"""Tests for press sources (src/pressources.py) — offline.

Uses a local HTTP server (http.server in a thread) simulating the four
live-verified structures: sitemapindex+leaf (berria), RSS (zientzia),
paginated sections (orain), and Gara daily pages with ISO-8859-1.
"""
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from src.crawler import CrawlState
from src.pressources import PressSource

ARTICULO = """<!doctype html><html><head><meta charset="utf-8"></head>
<body><nav>menu</nav>
<p>Hamar lagunek parte hartu dute gaur goizean Iruñean egindako
elkarretaratzean, udalak proposatutako aurrekontuari buruzko eztabaidan.</p>
<p>Udal gobernuak dio aurrekontua onartzeko prest dagoela, baina
oposizioko taldeek hainbat zuzenketa eskatu dituzte, gizarte
zerbitzuetan inbertsioa handitzeko.</p>
</body></html>"""

SITEMAP_INDEX = """<?xml version="1.0" encoding="UTF-8"?>
<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <sitemap><loc>http://127.0.0.1:%d/102_berria_eu_2026_08.xml</loc></sitemap>
  <sitemap><loc>http://127.0.0.1:%d/tags.xml</loc></sitemap>
</sitemapindex>"""

SITEMAP_HOJA = """<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url><loc>http://127.0.0.1:%d/euskal-herria/artikulua_1_102.html</loc></url>
  <url><loc>http://127.0.0.1:%d/tag/etiqueta</loc></url>
</urlset>"""

RSS_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>x</title>
  <item><link>http://127.0.0.1:%d/artikuluak/zientzia-artikulua/</link></item>
  <item><link>http://127.0.0.1:%d/artikuluak/beste-artikulua/</link></item>
</channel></rss>"""

SECTION_P1 = """<!doctype html><html><body>
<div class="cmp-news-pagination" data-page="1" data-page="2"></div>
<a href="http://127.0.0.1:%d/eu/aktualitatea/ekonomia/2026/07/30/albistea-1/"></a>
<a href="http://127.0.0.1:%d/eu/aktualitatea/ekonomia/2026/07/30/albistea-2/"></a>
</body></html>"""

SECTION_P2 = """<!doctype html><html><body>
<div class="cmp-news-pagination" data-page="2"></div>
<a href="http://127.0.0.1:%d/eu/aktualitatea/ekonomia/2026/07/29/albistea-3/"></a>
</body></html>"""

GARA_INDEX = """<?xml version="1.0" encoding="UTF-8"?>
<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <sitemap><loc>http://127.0.0.1:%d/paperezkoa/20061101/</loc></sitemap>
</sitemapindex>"""

GARA_DIA = ("""<!doctype html><html><body>
<a href="/idatzia/20061101/art186923.php"></a>
<a href="/idatzia/20061101/art186924.php"></a>
</body></html>""")

# Gara text carries Basque characters encoded in ISO-8859-1.
GARA_ART = ("""<!doctype html><html><body>
<p>Donostian %s bildu dira milaka lagun, gaztelaniazko "hiri" hitzaren
ordez euskarazko "hiria" erabiltzeko eskatzeko.</p>
<p>Manifestazioa goizeko hamaiketan hasi da eta arratsaldean amaitu da,
inizidentzia handirik gabe.</p>
</body></html>""") % 'manifestazio'


class _Handler(BaseHTTPRequestHandler):
    routes: dict = {}
    encoding = 'utf-8'
    visited: list = []

    def do_GET(self):  # noqa: N802
        self.visited.append(self.path)
        body = self.routes.get(self.path)
        if body is None:
            self.send_response(404)
            self.end_headers()
            return
        data = body.encode(self.encoding)
        self.send_response(200)
        self.send_header('Content-Type', 'text/html')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):  # silence
        pass


@pytest.fixture
def server():
    handler = _Handler
    handler.routes = {}
    handler.encoding = 'utf-8'
    handler.visited = []
    httpd = HTTPServer(('127.0.0.1', 0), handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield httpd, port, handler.routes
    httpd.shutdown()


def _state() -> CrawlState:
    return CrawlState()


def test_sitemap_mode_filtra_tags_y_index(server):
    httpd, port, routes = server
    routes[f'/102_berria_eu_2026_08.xml'] = SITEMAP_HOJA % (port, port)
    routes['/tags.xml'] = SITEMAP_HOJA % (port, port)
    routes['/euskal-herria/artikulua_1_102.html'] = ARTICULO
    routes['/tag/etiqueta'] = ARTICULO
    spec = {'mode': 'sitemap',
            'index_urls': [f'http://127.0.0.1:{port}/sitemap.xml'],
            'index_filter': '102_berria',
            'entry_filter': r'\.html$'}
    # global index is not in routes yet: mount it separately
    routes['/sitemap.xml'] = SITEMAP_INDEX % (port, port)
    src = PressSource('berria', 'x', spec, _state(), max_docs=5, delay_s=0)
    urls = [d.url for d in src.iter()]
    # only the .html article (tags.xml fails index_filter; /tag/ fails entry_filter)
    assert urls == [f'http://127.0.0.1:{port}/euskal-herria/artikulua_1_102.html']


def test_rss_mode(server):
    httpd, port, routes = server
    routes['/feed/'] = RSS_FEED % (port, port)
    routes['/artikuluak/zientzia-artikulua/'] = ARTICULO
    routes['/artikuluak/beste-artikulua/'] = ARTICULO
    spec = {'mode': 'rss', 'feed_urls': [f'http://127.0.0.1:{port}/feed/']}
    src = PressSource('zientzia', 'x', spec, _state(), max_docs=5, delay_s=0)
    urls = [d.url for d in src.iter()]
    assert urls == [f'http://127.0.0.1:{port}/artikuluak/zientzia-artikulua/',
                    f'http://127.0.0.1:{port}/artikuluak/beste-artikulua/']


def test_sections_mode_paginacion(server):
    httpd, port, routes = server
    routes['/eu/aktualitatea/ekonomia/'] = SECTION_P1 % (port, port)
    routes['/eu/aktualitatea/ekonomia/?page=2'] = SECTION_P2 % port
    for u in ('/eu/aktualitatea/ekonomia/2026/07/30/albistea-1/',
              '/eu/aktualitatea/ekonomia/2026/07/30/albistea-2/',
              '/eu/aktualitatea/ekonomia/2026/07/29/albistea-3/'):
        routes[u] = ARTICULO
    spec = {'mode': 'sections', 'base_url': f'http://127.0.0.1:{port}',
            'sections': ['/eu/aktualitatea/ekonomia/']}
    src = PressSource('orain', 'x', spec, _state(), max_docs=5, delay_s=0)
    urls = [d.url for d in src.iter()]
    assert f'http://127.0.0.1:{port}/eu/aktualitatea/ekonomia/2026/07/30/albistea-1/' in urls
    assert f'http://127.0.0.1:{port}/eu/aktualitatea/ekonomia/2026/07/29/albistea-3/' in urls


def test_gara_days_encoding_iso8859(server):
    httpd, port, routes = server
    routes['/sitemap_gara.xml'] = GARA_INDEX % port
    routes['/paperezkoa/20061101/'] = GARA_DIA
    routes['/idatzia/20061101/art186923.php'] = GARA_ART
    routes['/idatzia/20061101/art186924.php'] = GARA_ART
    # Server returns genuine latin-1 for Gara articles
    routes['/idatzia/20061101/art186923.php'] = GARA_ART.encode('iso-8859-1').decode('iso-8859-1')
    routes['/idatzia/20061101/art186924.php'] = GARA_ART.encode('iso-8859-1').decode('iso-8859-1')
    spec = {'mode': 'gara_days',
            'index_urls': [f'http://127.0.0.1:{port}/sitemap_gara.xml'],
            'html_encoding': 'iso-8859-1'}
    src = PressSource('gara', 'x', spec, _state(), max_docs=5, delay_s=0)
    docs = list(src.iter())
    assert len(docs) == 2
    # Text decoded as iso-8859-1 must contain no replacement characters
    for d in docs:
        assert 'manifestazio' in d.text_or_html
        assert '\ufffd' not in d.text_or_html


def test_resume_done(server):
    httpd, port, routes = server
    routes[f'/102_berria_eu_2026_08.xml'] = SITEMAP_HOJA % (port, port)
    routes['/euskal-herria/artikulua_1_102.html'] = ARTICULO
    routes['/tag/etiqueta'] = ARTICULO
    spec = {'mode': 'sitemap',
            'index_urls': [f'http://127.0.0.1:{port}/sitemap.xml'],
            'index_filter': '102_berria', 'entry_filter': r'\.html$'}
    routes['/sitemap.xml'] = SITEMAP_INDEX % (port, port)
    state = _state()
    src = PressSource('berria', 'x', spec, state, max_docs=5, delay_s=0)
    first = list(src.iter())
    assert len(first) == 1
    # second pass: URL is already in done -> not re-emitted
    src2 = PressSource('berria', 'x', spec, state, max_docs=5, delay_s=0)
    assert list(src2.iter()) == []
    assert state.cursors['berria']['done'] == [first[0].url]


# --- Section filter (allow/exclude) -----------------------------------------

SITEMAP_SECCIONES = """<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url><loc>http://127.0.0.1:%d/kirola/partido_1_102.html</loc></url>
  <url><loc>http://127.0.0.1:%d/kultura/artikulua_1_102.html</loc></url>
</urlset>"""


def test_section_exclude_descarta_seccion(server):
    httpd, port, routes = server
    routes['/hoja.xml'] = SITEMAP_SECCIONES % (port, port)
    routes['/kirola/partido_1_102.html'] = ARTICULO
    routes['/kultura/artikulua_1_102.html'] = ARTICULO
    spec = {'mode': 'sitemap',
            'index_urls': [f'http://127.0.0.1:{port}/hoja.xml'],
            'entry_filter': r'\.html$',
            'section_exclude': r'^(kirola|bizigiro|sailkatu-gabea)'}
    src = PressSource('berria', 'x', spec, _state(), max_docs=5, delay_s=0)
    urls = [d.url for d in src.iter()]
    assert urls == [f'http://127.0.0.1:{port}/kultura/artikulua_1_102.html']


def test_section_allow_solo_una_seccion(server):
    httpd, port, routes = server
    routes['/hoja.xml'] = SITEMAP_SECCIONES % (port, port)
    routes['/kirola/partido_1_102.html'] = ARTICULO
    routes['/kultura/artikulua_1_102.html'] = ARTICULO
    spec = {'mode': 'sitemap',
            'index_urls': [f'http://127.0.0.1:{port}/hoja.xml'],
            'entry_filter': r'\.html$',
            'section_allow': r'^kultura$'}
    src = PressSource('berria', 'x', spec, _state(), max_docs=5, delay_s=0)
    urls = [d.url for d in src.iter()]
    assert urls == [f'http://127.0.0.1:{port}/kultura/artikulua_1_102.html']


# --- Lazy sitemap enumeration -----------------------------------------------

SITEMAP_INDEX_2 = """<?xml version="1.0" encoding="UTF-8"?>
<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <sitemap><loc>http://127.0.0.1:%d/102_a.xml</loc></sitemap>
  <sitemap><loc>http://127.0.0.1:%d/102_b.xml</loc></sitemap>
</sitemapindex>"""

SITEMAP_A = """<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url><loc>http://127.0.0.1:%d/kultura/a1_102.html</loc></url>
  <url><loc>http://127.0.0.1:%d/kultura/a2_102.html</loc></url>
</urlset>"""

SITEMAP_B = """<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url><loc>http://127.0.0.1:%d/kultura/b1_102.html</loc></url>
</urlset>"""


def test_sitemap_enumeracion_lazy_no_materializa(server):
    """First document is yielded without fetching all sub-sitemaps."""
    httpd, port, routes = server
    routes['/sitemap.xml'] = SITEMAP_INDEX_2 % (port, port)
    routes['/102_a.xml'] = SITEMAP_A % (port, port)
    routes['/102_b.xml'] = SITEMAP_B % port
    for u in ('/kultura/a1_102.html', '/kultura/a2_102.html',
              '/kultura/b1_102.html'):
        routes[u] = ARTICULO
    spec = {'mode': 'sitemap',
            'index_urls': [f'http://127.0.0.1:{port}/sitemap.xml'],
            'index_filter': '102_', 'entry_filter': r'\.html$'}
    src = PressSource('berria', 'x', spec, _state(), max_docs=5, delay_s=0)
    it = src.iter()
    first = next(it)
    # after the first doc, only index, 102_a, and article a1 have been fetched
    visited = list(_Handler.visited)
    assert first.url.endswith('/kultura/a1_102.html')
    assert '/102_b.xml' not in visited
    assert '/102_a.xml' in visited
    rest = list(it)
    # remaining iteration finishes enumeration (102_b is now fetched)
    assert [d.url for d in rest] == [
        f'http://127.0.0.1:{port}/kultura/a2_102.html',
        f'http://127.0.0.1:{port}/kultura/b1_102.html']
    assert '/102_b.xml' in _Handler.visited


# --- argia_hemeroteka mode ---------------------------------------------------

HEMEROTEKA_2026 = """<!doctype html><html><body>
<a href="http://127.0.0.1:%d/argia-astekaria/2946"></a>
<a href="http://127.0.0.1:%d/argia-astekaria/2947"></a>
<a href="http://127.0.0.1:%d/argia-astekaria/hemeroteka"></a>
</body></html>"""

NUM_2946 = """<!doctype html><html><body>
<a href="http://127.0.0.1:%d/argia-astekaria/2946/artikulu-bat"></a>
<a href="http://127.0.0.1:%d/argia-astekaria/2946/beste-artikulua"></a>
</body></html>"""

NUM_2947 = """<!doctype html><html><body>
<a href="http://127.0.0.1:%d/argia-astekaria/2947/hirugarrena"></a>
</body></html>"""


def test_argia_hemeroteka_mode(server):
    httpd, port, routes = server
    routes['/argia-astekaria/hemeroteka/2026'] = HEMEROTEKA_2026 % (port, port, port)
    routes['/argia-astekaria/2946'] = NUM_2946 % (port, port)
    routes['/argia-astekaria/2947'] = NUM_2947 % port
    for u in ('/argia-astekaria/2946/artikulu-bat',
              '/argia-astekaria/2946/beste-artikulua',
              '/argia-astekaria/2947/hirugarrena'):
        routes[u] = ARTICULO
    spec = {'mode': 'argia_hemeroteka',
            'base_url': f'http://127.0.0.1:{port}',
            'years': [2026]}
    src = PressSource('argia', 'x', spec, _state(), max_docs=5, delay_s=0)
    urls = sorted(d.url for d in src.iter())
    assert urls == sorted([
        f'http://127.0.0.1:{port}/argia-astekaria/2946/artikulu-bat',
        f'http://127.0.0.1:{port}/argia-astekaria/2946/beste-artikulua',
        f'http://127.0.0.1:{port}/argia-astekaria/2947/hirugarrena'])
    # archive index (without issue number) does not leak as an article
    assert not any('hemeroteka' in u for u in urls)


# --- per-spec delay_s (argia 20s) -------------------------------------------

def test_delay_prensa_por_spec():
    from scripts.build_corpus import build_source
    cfg = {'politeness': {'delay_s': 1.0, 'user_agent': 'ua-test',
                          'retries': 3}}
    state = _state()
    # with delay_s in spec -> respected (Argia: Crawl-delay 20)
    _, src = build_source({'name': 'argia', 'delay_s': 20, 'license': 'x'},
                          'prensa', cfg, state, None, '/tmp')
    assert src.delay_s == 20.0
    # without delay_s in spec -> falls back to global
    _, src2 = build_source({'name': 'berria', 'license': 'x'},
                           'prensa', cfg, state, None, '/tmp')
    assert src2.delay_s == 1.0
