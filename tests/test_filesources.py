"""Tests for file sources (booktegi/susa) using a fake session, offline."""
from src.crawler import CrawlState
from src.epub import extract_epub
from src.filesources import ArmiarmaHtmlSource, BooktegiSource, SusaEbookSource
from tests.test_epub import build_epub

EPUB_BYTES = build_epub()


class FakeFileResp:
    def __init__(self, status=200, content=b'', text=None, headers=None):
        self.status_code = status
        self.content = content
        # .text derived from content (utf-8/latin-1) if not explicitly provided
        self.text = text if text is not None else content.decode(
            'utf-8', errors='replace')
        self.headers = headers or {}

    def iter_content(self, chunk_size=65536):
        for i in range(0, len(self.content), chunk_size):
            yield self.content[i:i + chunk_size]

    def close(self):
        pass

    def json(self):
        raise ValueError


class FakeFileSession:
    """Serves responses by exact URL; records request order."""

    def __init__(self, responses):
        self.responses = responses   # {url: FakeFileResp | callable}
        self.calls = []
        self.headers = {}

    def get(self, url, timeout=None, stream=False, headers=None, **kw):
        self.calls.append(url)
        r = self.responses[url]
        if callable(r):
            r = r()
        return r


SITEMAP_INDEX = ('<?xml version="1.0"?><sitemapindex>'
                 '<sitemap><loc>https://www.booktegi.eus/liburuak-sitemap.xml'
                 '</loc></sitemap>'
                 '<sitemap><loc>https://www.booktegi.eus/page-sitemap.xml'
                 '</loc></sitemap></sitemapindex>')

LIBURUAK_SITEMAP = ('<?xml version="1.0"?><urlset>'
                    '<url><loc>https://www.booktegi.eus/liburuak/</loc></url>'
                    '<url><loc>https://www.booktegi.eus/liburuak/bi-et-hiru/'
                    '</loc></url>'
                    '<url><loc>https://www.booktegi.eus/liburuak/kontalaria/'
                    '</loc></url>'
                    '</urlset>')

BOOK_PAGE = ('<html><body><article>'
             '<a href="/wp-content/uploads/2021/12/bi_et_hiru.epub">epub</a>'
             '<a href="/wp-content/uploads/2021/12/bi_et_hiru.pdf">pdf</a>'
             '</article></body></html>')

BOOK_PAGE_PDF_ONLY = ('<html><body><article>'
                      '<a href="/wp-content/uploads/2022/01/kontalaria.pdf">pdf'
                      '</a></article></body></html>')


def booktegi_responses():
    return {
        'https://www.booktegi.eus/sitemap_index.xml':
            FakeFileResp(content=SITEMAP_INDEX.encode()),
        'https://www.booktegi.eus/liburuak-sitemap.xml':
            FakeFileResp(content=LIBURUAK_SITEMAP.encode()),
        'https://www.booktegi.eus/liburuak/bi-et-hiru/':
            FakeFileResp(content=BOOK_PAGE.encode()),
        'https://www.booktegi.eus/liburuak/kontalaria/':
            FakeFileResp(content=BOOK_PAGE_PDF_ONLY.encode()),
    }


def test_booktegi_descubre_y_prefiere_epub(tmp_path):
    responses = booktegi_responses()
    responses['https://www.booktegi.eus/wp-content/uploads/2021/12/'
             'bi_et_hiru.epub'] = FakeFileResp(content=EPUB_BYTES)
    session = FakeFileSession(responses)
    state = CrawlState()
    src = BooktegiSource('booktegi', 'privada', state, session,
                         tmp_path, max_docs=1, delay_s=0.0, on_error=state.count)
    docs = list(src.iter())

    assert len(docs) == 1
    doc = docs[0]
    assert doc.url == 'https://www.booktegi.eus/liburuak/bi-et-hiru/'
    assert doc.is_plain_text is True
    assert 'karteroak' in doc.text_or_html       # text from synthetic epub
    assert doc.meta['file'] == 'bi_et_hiru.epub'
    # downloaded the .epub (not the .pdf)
    assert any(u.endswith('.epub') for u in session.calls)
    assert not any(u.endswith('.pdf') for u in session.calls)
    # streaming: tmp is empty after extraction
    assert list(tmp_path.iterdir()) == []
    # resumable: book page is marked done
    assert state.cursors['booktegi'] == {
        'done': ['https://www.booktegi.eus/liburuak/bi-et-hiru/']}


def test_booktegi_resume_salta_ya_descargados(tmp_path):
    responses = booktegi_responses()
    responses['https://www.booktegi.eus/wp-content/uploads/2021/12/'
             'bi_et_hiru.epub'] = FakeFileResp(content=EPUB_BYTES)
    responses['https://www.booktegi.eus/wp-content/uploads/2022/01/'
             'kontalaria.pdf'] = FakeFileResp(content=b'%PDF corrupto')
    session = FakeFileSession(responses)

    state = CrawlState()
    state.cursors['booktegi'] = {
        'done': ['https://www.booktegi.eus/liburuak/bi-et-hiru/']}
    src = BooktegiSource('booktegi', 'privada', state, session,
                         tmp_path, max_docs=5, delay_s=0.0, on_error=state.count)
    docs = list(src.iter())

    # processes only the new book (kontalaria); its corrupted PDF is rejected
    assert len(docs) == 0
    assert state.counters['pdf_error'] == 1
    # already-completed book page is not fetched again
    assert 'https://www.booktegi.eus/liburuak/bi-et-hiru/' not in session.calls


SUSA_CATALOG = (
    '<html><body>'
    '<a href="jaitsi?f=Mitxelena O, Etxe arrotz hau.epub">epub</a>'
    '<a href="jaitsi?f=Mitxelena O, Etxe arrotz hau.pdf">pdf</a>'
    '<a href="jaitsi?f=Gelman J, Poesia kaiera.epub">epub</a>'
    '<a href="jaitsi?f=Elorriaga U, Iazko hezurrak.epub">epub</a>'
    '</body></html>'
).encode('iso-8859-1')


def test_susa_catalogo_filtra_poesia_y_prefiere_epub(tmp_path):
    responses = {
        'https://susa-literatura.eus/ebook/':
            FakeFileResp(content=SUSA_CATALOG),
    }
    from urllib.parse import quote
    for fname in ('Mitxelena O, Etxe arrotz hau',
                  'Elorriaga U, Iazko hezurrak'):
        url = (f'https://susa-literatura.eus/ebook/'
               f"jaitsi?f={quote(fname + '.epub', safe=',')}")
        responses[url] = FakeFileResp(content=EPUB_BYTES)

    session = FakeFileSession(responses)
    state = CrawlState()
    src = SusaEbookSource('susa', 'privada', state, session, tmp_path,
                          max_docs=5, delay_s=0.0, on_error=state.count)
    docs = list(src.iter())

    assert len(docs) == 2
    files = {d.meta['file'] for d in docs}
    assert files == {'Mitxelena O, Etxe arrotz hau.epub',
                     'Elorriaga U, Iazko hezurrak.epub'}
    # poetry collection excluded and never downloaded
    assert not any('Poesia' in u for u in session.calls)
    # same title in epub+pdf: ONLY the epub is downloaded
    assert not any(u.endswith('.pdf') for u in session.calls)


def test_armiarma_url_filter_bloquea_estructurales():
    f = ArmiarmaHtmlSource.url_filter
    assert f('https://www.ipuina.eus/aitona-eta-biloba/')
    assert f('https://www.ipuina.eus/antzaren-zain/')
    assert not f('https://www.ipuina.eus/author/arturo-campion/')
    assert not f('https://www.ipuina.eus/autoreak/')
    assert not f('https://www.ipuina.eus/kronologia/')
    assert not f('https://www.ipuina.eus/feed/')
    assert not f('https://www.ipuina.eus/wp-content/x.png')
