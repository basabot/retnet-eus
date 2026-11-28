"""Tests for EPUB extraction over an in-memory synthetic EPUB."""
import io
import zipfile

import pytest

from src.epub import EpubError, extract_epub

PAR1 = ('Eguerdian, karteroak Mitxelena jaunaren atean jo zuenean, alaba '
        'bidaldu zuen aitona azaltzera sukaldeko atean. ')
CH1 = PAR1 * 3 + 'Minutu bat barru, sukaldean zan alaba. Aita, karta da.'

XHTML = """<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml"><head><title>t</title></head>
<body>
<nav>aurrerago</nav>
<p>{}</p>
<p>{}</p>
</body></html>
"""

CONTAINER = """<?xml version="1.0"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles><rootfile full-path="OEBPS/content.opf"
  media-type="application/oebps-package+xml"/></rootfiles>
</container>
"""

OPF = """<?xml version="1.0"?>
<package xmlns="http://www.idpf.org/2007/opf" version="2.0" unique-id="uid">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:title>Proba</dc:title><dc:identifier id="uid">x</dc:identifier>
  </metadata>
  <manifest>
    <item id="portada" href="portada.xhtml" media-type="application/xhtml+xml"/>
    <item id="indizea" href="indizea.xhtml" media-type="application/xhtml+xml"/>
    <item id="cap1" href="cap1.xhtml" media-type="application/xhtml+xml"/>
    <item id="cap2" href="cap2.xhtml" media-type="application/xhtml+xml"/>
    <item id="estiloa" href="style.css" media-type="text/css"/>
  </manifest>
  <spine>
    <itemref idref="portada"/>
    <itemref idref="indizea"/>
    <itemref idref="cap1"/>
    <itemref idref="cap2"/>
  </spine>
</package>
"""

#: Cover: <80 alphanumeric chars -> discarded by heuristic.
PORTADA = XHTML.format('Kaixo', '')

#: Index: mostly numbers -> discarded by heuristic.
INDIZEA = XHTML.format('1', '2. kapitulua 3')

CAP1 = XHTML.format(CH1, 'Bigarrena. ' + CH1)
CAP2 = XHTML.format(CH1, 'Hirugarrena.')


def build_epub() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as zf:
        zf.writestr('META-INF/container.xml', CONTAINER)
        zf.writestr('OEBPS/content.opf', OPF)
        zf.writestr('OEBPS/portada.xhtml', PORTADA)
        zf.writestr('OEBPS/indizea.xhtml', INDIZEA)
        zf.writestr('OEBPS/cap1.xhtml', CAP1)
        zf.writestr('OEBPS/cap2.xhtml', CAP2)
        zf.writestr('OEBPS/style.css', 'p { color: red; }')
    return buf.getvalue()


def test_extrae_parrafos_y_descarta_portada_indice():
    text = extract_epub(build_epub())
    # only cap1 + cap2 (short cover and numeric index excluded)
    assert text.count('karteroak') == 9          # CH1 x3 occurrences: cap1(2) + cap2(1)
    assert 'aurrerago' not in text               # nav excluded
    assert 'Kaixo' not in text                   # cover discarded
    assert '\n\n' in text                        # paragraphs joined


def test_zip_corrupto_lanza_epuberror():
    with pytest.raises(EpubError):
        extract_epub(b'no es un zip')


def test_sin_texto_lanza_epuberror():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as zf:
        zf.writestr('META-INF/container.xml', CONTAINER)
        zf.writestr('OEBPS/content.opf',
                    OPF.replace('idref="cap1"', 'idref="portada"')
                       .replace('idref="cap2"', 'idref="portada"')
                       .replace('idref="indizea"', 'idref="portada"'))
        zf.writestr('OEBPS/portada.xhtml', PORTADA)
    with pytest.raises(EpubError):
        extract_epub(buf.getvalue())
