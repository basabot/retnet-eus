"""Tests for src/wikidump: streaming dump parser + markup stripping.

Offline: dumps are synthesized with bz2 + XML in tmp_path.
"""
import bz2

from src.wikidump import iter_pages, strip_wiki_markup

WIKI_NS = 'http://www.mediawiki.org/xml/export-0.11/'


def write_dump(path, pages):
    """Write a synthetic bz2-compressed XML dump."""
    ns = f'xmlns="{WIKI_NS}"'
    parts = [f'<mediawiki {ns}>']
    for p in pages:
        redirect = f'<redirect title="X"/>' if p.get('redirect') else ''
        parts.append(
            f'<page><title>{p["title"]}</title><ns>{p.get("ns", 0)}</ns>'
            f'{redirect}'
            f'<revision><text xml:space="preserve">{p["text"]}</text></revision>'
            f'</page>')
    parts.append('</mediawiki>')
    with bz2.BZ2File(str(path), 'w') as f:
        f.write(''.join(parts).encode('utf-8'))


def test_iter_pages_ns0_y_redirecciones(tmp_path):
    dump = tmp_path / 'd.xml.bz2'
    write_dump(dump, [
        {'title': 'Artikulu ona', 'ns': 0,
         'text': 'Hau da lehen artikuluaren testua.'},
        {'title': 'Redirect bat', 'ns': 0, 'redirect': True, 'text': '#BIRZUZENDU X'},
        {'title': 'Txikipedia:Zerbait', 'ns': 104,
         'text': 'Ez luke agertu behar.'},
    ])
    # by default, redirects and non-zero namespaces are skipped
    pages = list(iter_pages(dump))
    assert [p['title'] for p in pages] == ['Artikulu ona']
    assert pages[0]['text'] == 'Hau da lehen artikuluaren testua.'
    assert pages[0]['redirect'] is False


def test_iter_pages_redireccion_se_marca_si_se_piden(tmp_path):
    dump = tmp_path / 'd.xml.bz2'
    write_dump(dump, [
        {'title': 'Beste bat', 'ns': 0, 'redirect': True, 'text': '#BIRZUZENDU Beste'},
    ])
    pages = list(iter_pages(dump, skip_redirects=False))
    assert pages[0]['redirect'] is True


def test_iter_pages_keep_otros_ns(tmp_path):
    dump = tmp_path / 'd.xml.bz2'
    write_dump(dump, [
        {'title': 'Txikipedia:A', 'ns': 104, 'text': 'Hau Txikipedia da.'},
        {'title': 'Art', 'ns': 0, 'text': 'Hau ns0 da.'},
    ])
    pages = list(iter_pages(dump, keep_namespaces={104}))
    assert [p['title'] for p in pages] == ['Txikipedia:A']


def test_strip_templates_anidadas():
    t = ('Hasiera {{datu biografia|izena=Joxe '
         '{{azpitan}}}} eta {{hiri infotaula}} jarraitua.')
    out = strip_wiki_markup(t)
    assert 'azpitan' not in out
    assert out.count('{{') == 0 and out.count('}}') == 0
    assert 'Hasiera' in out and 'jarraitua' in out


def test_strip_tablas_y_referencias():
    t = ('Lehena.\n{| class="wikitable"\n| a || b\n|}\nBigarrena. '
         '<ref>Erreferentzia bat</ref> Hirugarrena.<ref name="x"/>')
    out = strip_wiki_markup(t)
    assert 'wikitable' not in out
    assert 'Erreferentzia' not in out
    assert 'Lehena' in out and 'Bigarrena' in out and 'Hirugarrena' in out


def test_strip_tabla_multilinea_con_plantillas_dentro():
    # cells with '}' from nested templates: a naive [^}]* regex would fail
    t = ('Aurretik.\n{| class="wikitable"\n| Herrialdea || Biztanleria\n'
         '|-\n| Armenia || 2.970.495 {{eta}} {{bestea}}\n|}\nOndoren.')
    out = strip_wiki_markup(t)
    assert 'Armenia' not in out
    assert 'Biztanleria' not in out
    assert 'Aurretik' in out and 'Ondoren' in out


def test_strip_enlaces_internos():
    assert strip_wiki_markup('[[Euskal Herria]]') == 'Euskal Herria'
    assert strip_wiki_markup('[[Euskal Herria|EH]]') == 'EH'
    # media/categories/templates/interwiki links are stripped completely
    assert strip_wiki_markup('[[Fitxategi:Argi.jpg|thumb|argazkia]]') == ''
    assert strip_wiki_markup('[[Kategoria:Geografia]]') == ''
    assert strip_wiki_markup('[[eu:Wikipedia]]') == ''


def test_strip_enlaces_anidados():
    # [[Fitxategi:...|thumb|<small>[[Himalaia]]</small>...]] is removed entirely
    t = ('Testua. [[Fitxategi:Himalaya.jpg|thumb|250px|eskuinera|'
         '<small>[[Himalaia]]</small> daude.]] Jarraitua.')
    out = strip_wiki_markup(t)
    assert 'Fitxategi' not in out
    assert 'Himalaia' not in out
    assert 'Testua' in out and 'Jarraitua' in out


def test_strip_enlace_con_template_dentro_se_descarta():
    # display link containing a template is also stripped
    t = 'Aurretik. [[Fitxategi:x.jpg|thumb|{{izenburua}}]] Ondoren.'
    out = strip_wiki_markup(t)
    assert 'Fitxategi' not in out
    assert 'Ondoren' in out


def test_strip_enlaces_externos_y_enfasis():
    t = ('Ikus [https://www.ehu.eus EHUk] eta [http://x.eus] eta '
         "'''beltza''' eta ''etzana''.")
    out = strip_wiki_markup(t)
    assert 'EHUk' in out
    assert 'http' not in out
    assert 'beltza' in out and 'etzana' in out


def test_strip_magia_y_entidades():
    t = '__NOTOC__ Kaixo &amp; agur.'
    out = strip_wiki_markup(t)
    assert 'NOTOC' not in out
    assert 'Kaixo & agur.' in out


def test_plantilla_rota_no_se_traga_el_articulo():
    t = 'Hasi {{ plantilla hau ez da itxi ETA jarraitzen du testua...'
    out = strip_wiki_markup(t)
    # unclosed template is kept literally from '{', so the trailing text is not lost
    assert 'jarraitzen du testua' in out
