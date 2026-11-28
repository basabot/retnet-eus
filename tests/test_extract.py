"""Tests for DOM extraction (<p> only, excluding nav/footer/aside/tables/lists)."""
from src.extract import clean_plain_text, extract_doc, extract_text
from src.sources import RawDoc

HTML = """<html><body>
<nav><p>Nabigazio menua</p></nav>
<header><p>Goiburua</p></header>
<script>var x = 1;</script>
<style>.a { color: red; }</style>
<table><tr><td>t</td></tr></table>
<ul><li>zerrenda</li></ul>
<aside><p>albokoa</p></aside>
<form><p>formularioa</p></form>
<p>Lehenengo   paragrafoa.</p>
<p>Bigarren paragrafoa.</p>
<footer><p>Oina</p></footer>
</body></html>"""


def test_solo_parrafos_sin_estructura():
    text = extract_text(HTML)
    assert text == 'Lehenengo paragrafoa.\n\nBigarren paragrafoa.'


def test_nav_y_footer_excluidos():
    text = extract_text(HTML)
    for fragmento in ('Nabigazio', 'Goiburua', 'Oina', 'albokoa',
                      'zerrenda', 'formularioa'):
        assert fragmento not in text


def test_espacios_internos_normalizados():
    assert 'Lehenengo   paragrafoa' not in extract_text(HTML)


def test_vacio():
    assert extract_text('<p></p><nav><p>x</p></nav>') == ''


def test_parrafos_dentro_de_tabla_maquetacion():
    # Gara (2006) lays out articles in tables: <p> elements inside are valid
    # text; <td> cells without <p> are still discarded.
    html = ('<table><tr><td>'
            '<p>Lehenengo paragrafoa luzea da artikulu barruan.</p>'
            '<p>Bigarren paragrafoa ere luzea da, ondo neurtuta.</p>'
            '</td><td>zutabe hutsa</td></tr></table>')
    text = extract_text(html)
    assert 'Lehenengo paragrafoa luzea da artikulu barruan.' in text
    assert 'Bigarren paragrafoa ere luzea da, ondo neurtuta.' in text
    assert 'zutabe hutsa' not in text


def test_documento_plano_pasa_tal_cual():
    doc = RawDoc(url='u', text_or_html='Testu   plain.  Ez da garbitu hemen.',
                 is_plain_text=True, source='s', license='l')
    assert extract_doc(doc) == 'Testu   plain.  Ez da garbitu hemen.'


def test_plano_sin_encabezados_ni_vinetas():
    wiki = ('== Titulu nagusia ==\n'
            'Lehenengo paragrafoa luzea da.\n\n'
            '* lehen vinieta\n'
            '* bigarren vinieta\n'
            '# zenbakitutako elementua\n\n'
            '=== Azpiatala ===\n'
            'Bigarren paragrafoa.')
    assert clean_plain_text(wiki) == ('Lehenengo paragrafoa luzea da.'
                                      '\n\nBigarren paragrafoa.')


def test_plano_via_extract_doc_limpia_wiki():
    doc = RawDoc(url='u', text_or_html='== A ==\nParrafoa.\n* vinieta',
                 is_plain_text=True, source='s', license='l')
    assert extract_doc(doc) == 'Parrafoa.'


def test_plano_con_spaces_en_vinetas():
    assert clean_plain_text('  * vinieta sangratua\nParrafoa.') == 'Parrafoa.'


def test_documento_html_pasa_por_extract():
    doc = RawDoc(url='u', text_or_html='<p>Kaixo.</p>', is_plain_text=False,
                 source='s', license='l')
    assert extract_doc(doc) == 'Kaixo.'
