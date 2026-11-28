"""Tests for the ADDI connector (src/filesources.AddiSource) — offline.

Local HTTP server simulating: sitemap index (gzip with header or raw),
sitemap leaves with handle URLs, item pages with language metadata
(eu/spa/none) and bitstream link, and a minimal valid PDF (pdfminer).
"""
import gzip
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
import requests

from src.crawler import CrawlState
from src.filesources import AddiSource


# ------------------------------------------------------------- minimal PDF
def make_pdf(text: str = "Hau euskal proba testua da.") -> bytes:
    """1-page PDF with valid xref (extractable by pdfminer)."""
    objs = []
    objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objs.append(b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>")
    objs.append(b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>")
    stream = f"BT /F1 24 Tf 100 700 Td ({text}) Tj ET\n".encode('latin-1')
    objs.append(b"<< /Length " + str(len(stream)).encode() +
                b" >>\nstream\n" + stream + b"endstream")
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out = b"%PDF-1.4\n"
    offsets = []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += str(i).encode() + b" 0 obj\n" + body + b"\nendobj\n"
    xref_pos = len(out)
    out += b"xref\n0 " + str(len(objs) + 1).encode() + b"\n"
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += ("%010d 00000 n \n" % off).encode()
    out += (b"trailer\n<< /Size " + str(len(objs) + 1).encode() +
            b" /Root 1 0 R >>\nstartxref\n" + str(xref_pos).encode() +
            b"\n%%EOF\n")
    return out


# ------------------------------------------------------------- HTML/sitemap
def item_page(port: int, handle: str, lang: str | None,
              title: str = "Hau titulua da.") -> str:
    """DSpace item page: language metadata + PDF link."""
    lang_meta = (''
                 if lang is None else
                 f'<meta name="DC.language.iso" content="{lang}" '
                 f'xml:lang="{lang}_ES" scheme="DCTERMS.RFC1766" />')
    return f"""<!doctype html><html><head>
<meta name="DC.title" content="{title}" />
{lang_meta}
</head><body>
<h1>{title}</h1>
<a href="/bitstream/handle/10810/{handle}/artikulua.pdf?sequence=1&amp;isAllowed=y">PDF</a>
</body></html>"""


SITEMAP_INDEX = """<?xml version="1.0" encoding="UTF-8"?>
<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <sitemap><loc>http://127.0.0.1:%d/map0.xml</loc></sitemap>
</sitemapindex>"""

SITEMAP_MAP = """<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url><loc>http://127.0.0.1:%d/handle/10810/1</loc></url>
  <url><loc>http://127.0.0.1:%d/handle/10810/2</loc></url>
  <url><loc>http://127.0.0.1:%d/handle/10810/3</loc></url>
</urlset>"""


# ------------------------------------------------------------- server
class _Handler(BaseHTTPRequestHandler):
    routes: dict = {}
    gzip_with_header: set = set()   # routes served gzipped WITH Content-Encoding
    visited: list = []

    def do_GET(self):  # noqa: N802
        self.visited.append(self.path)
        body = self.routes.get(self.path)
        if body is None:
            self.send_response(404)
            self.end_headers()
            return
        if self.path in self.gzip_with_header:
            body = gzip.compress(body)
            self.send_response(200)
            self.send_header('Content-Type', 'text/xml')
            self.send_header('Content-Encoding', 'gzip')
        else:
            self.send_response(200)
            self.send_header('Content-Type', 'text/html')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # silence
        pass


@pytest.fixture
def server():
    handler = _Handler
    handler.routes = {}
    handler.gzip_with_header = set()
    handler.visited = []
    httpd = HTTPServer(('127.0.0.1', 0), handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield httpd, port, handler.routes, handler
    httpd.shutdown()


def _state() -> CrawlState:
    return CrawlState()


def _src(port: int, state: CrawlState, tmp_path, max_docs: int = 5):
    return AddiSource('addi', 'UPV/EHU ADDI (open access)', state,
                      requests.Session(), tmp_path,
                      base_url=f'http://127.0.0.1:{port}',
                      max_docs=max_docs, delay_s=0,
                      on_error=state.count)


# ---------------------------------------------------------------- tests
def test_iter_descarga_solo_items_eu(server, tmp_path):
    """Only the Basque item emits a doc; spa and no-language items are skipped
    without downloading their PDFs (counted as non_eu_lang)."""
    httpd, port, routes, handler = server
    routes['/sitemap'] = (SITEMAP_INDEX % port).encode()
    routes['/map0.xml'] = (SITEMAP_MAP % (port, port, port)).encode()
    routes['/handle/10810/1'] = item_page(port, 1, 'spa').encode()
    routes['/handle/10810/2'] = item_page(port, 2, 'eu').encode()
    routes['/handle/10810/3'] = item_page(port, 3, None).encode()
    pdf = make_pdf()
    routes['/bitstream/handle/10810/2/artikulua.pdf?sequence=1&isAllowed=y'] = pdf

    state = _state()
    docs = list(_src(port, state, tmp_path).iter())
    assert len(docs) == 1
    doc = docs[0]
    assert doc.url == f'http://127.0.0.1:{port}/handle/10810/2'
    assert doc.is_plain_text and 'euskal proba' in doc.text_or_html
    assert doc.source == 'addi'
    assert doc.meta['lang'] == 'eu'
    assert state.counters['non_eu_lang'] == 2
    # PDFs for non-Basque items were NEVER requested
    pdf_reqs = [p for p in handler.visited if 'bitstream' in p]
    assert pdf_reqs == ['/bitstream/handle/10810/2/artikulua.pdf?sequence=1&isAllowed=y']


def test_sitemap_gzip_con_header_y_crudo(server, tmp_path):
    """Sitemap index arrives gzipped: with Content-Encoding (requests
    decompresses automatically) and raw without header (magic-bytes fallback)."""
    httpd, port, routes, handler = server
    routes['/map0.xml'] = (SITEMAP_MAP % (port, port, port)).encode()
    routes['/handle/10810/2'] = item_page(port, 2, 'eu').encode()
    pdf = make_pdf()
    routes['/bitstream/handle/10810/2/artikulua.pdf?sequence=1&isAllowed=y'] = pdf

    # case 1: gzip with header
    handler.gzip_with_header.add('/sitemap')
    routes['/sitemap'] = (SITEMAP_INDEX % port).encode()
    docs1 = list(_src(port, _state(), tmp_path, max_docs=1).iter())
    assert len(docs1) == 1 and '10810/2' in docs1[0].url

    # case 2: raw gzip without header (magic bytes 1f 8b)
    handler.visited = []
    routes['/sitemap'] = gzip.compress((SITEMAP_INDEX % port).encode())
    docs2 = list(_src(port, _state(), tmp_path, max_docs=1).iter())
    assert len(docs2) == 1 and '10810/2' in docs2[0].url


def test_resume_done(server, tmp_path):
    """Item already in cursors['addi']['done'] is not processed again."""
    httpd, port, routes, handler = server
    routes['/sitemap'] = (SITEMAP_INDEX % port).encode()
    routes['/map0.xml'] = (SITEMAP_MAP % (port, port, port)).encode()
    routes['/handle/10810/2'] = item_page(port, 2, 'eu').encode()
    pdf = make_pdf()
    routes['/bitstream/handle/10810/2/artikulua.pdf?sequence=1&isAllowed=y'] = pdf

    state = _state()
    state.cursors['addi'] = {
        'done': [f'http://127.0.0.1:{port}/handle/10810/2']}
    docs = list(_src(port, state, tmp_path).iter())
    assert docs == []
    assert not any('bitstream' in p for p in handler.visited)


def test_pdf_error_sin_ocr(server, tmp_path):
    """Unreadable (scanned) PDF -> pdf_error counted, not emitted."""
    httpd, port, routes, handler = server
    routes['/sitemap'] = (SITEMAP_INDEX % port).encode()
    routes['/map0.xml'] = (SITEMAP_MAP % (port, port, port)).encode()
    routes['/handle/10810/2'] = item_page(port, 2, 'eu').encode()
    routes['/bitstream/handle/10810/2/artikulua.pdf?sequence=1&isAllowed=y'] = \
        b'esto no es un pdf valido'

    state = _state()
    docs = list(_src(port, state, tmp_path).iter())
    assert docs == []
    assert state.counters['pdf_error'] == 1


def test_item_langs_variantes():
    """Language extraction from metadata (attribute ordering, multiple tags)."""
    src = _src(1, _state(), '/tmp')
    assert src._item_langs(
        '<meta name="DC.language.iso" content="eu" xml:lang="eu_ES" />') == ['eu']
    assert src._item_langs('<meta name="DC.language" content="spa" />') == ['spa']
    assert src._item_langs(
        '<meta name="DC.language.iso" content="eu" />'
        '<meta name="DC.language" content="eus" />') == ['eu', 'eus']
    assert src._item_langs('<html><body>sin meta</body></html>') == []
    # content before name
    assert src._item_langs('<meta content="eu" name="DC.language.iso" />') == ['eu']


def test_pdf_link_urljoin_y_unescape():
    """Relative bitstream link resolves to an absolute URL and HTML entities
    are unescaped (&amp; -> &)."""
    src = AddiSource('addi', 'x', _state(), requests.Session(), '/tmp',
                     base_url='https://addi.ehu.eus')
    html = ('<a href="/bitstream/handle/10810/55342/TFG_1.pdf'
            '?sequence=1&amp;isAllowed=y">x</a>')
    assert src._pdf_link(html) == \
        'https://addi.ehu.eus/bitstream/handle/10810/55342/TFG_1.pdf?sequence=1&isAllowed=y'
    assert src._pdf_link('<a href="/imagen.png">x</a>') is None
