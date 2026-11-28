"""Tests for PDF text post-processing (no real PDF) and pdfminer errors."""
import pytest

from src.pdfextract import PdfExtractError, clean_pdf_text, extract_pdf

HEADER = 'Susa literatura — ipuinak'
FOOTER = 'www.susa-literatura.eus'


def _book_pages() -> str:
    pages = []
    for i in range(10):
        body = (f'Etxea handia zen eta gizonak mendira igo ziren goizean '
                f'goizik, {i}. egunean. ' * 6)
        pages.append(f'{HEADER}\n{body}\n{i + 1}\n{FOOTER}')
    return '\x0c'.join(pages)


def test_cabeceras_y_pies_repetidos_eliminados():
    out = clean_pdf_text(_book_pages())
    assert HEADER not in out
    assert FOOTER not in out
    assert 'www.susa' not in out
    # body is preserved intact (6 repetitions x 10 pages)
    assert out.count('Etxea handia') == 60


def test_numeracion_de_pagina_eliminada():
    out = clean_pdf_text(_book_pages())
    # lines '1'..'10' must be stripped (page-number lines are always removed)
    for line in out.split('\n'):
        assert not line.strip().isdigit()


def test_desguinado():
    text = 'hitza-\nkidea da eta mendia-\ngoian zegoen gaur.\x0cbestea'
    out = clean_pdf_text(text)
    assert 'hitzakidea' in out
    assert 'mendiagoian' in out
    # without a preceding hyphen, line breaks are preserved (paragraphs/pages)
    assert 'bestea' in out


def test_desguinado_no_corta_mayusculas_tras_guion():
    # 'euro-\nBat' (hyphen followed by uppercase) is not de-hyphenated
    # per the regex ([a-zà-ÿ] after \n): stays separated
    out = clean_pdf_text('euro-\nBatasuna\x0c')
    assert 'euro-\nBatasuna' in out or 'euro-Batasuna' in out


def test_espacios_colapsados():
    out = clean_pdf_text('a  b   c\t\td\n\ne\x0cf')
    assert 'a b c d' in out


def test_pdf_corrupto_lanza_error():
    with pytest.raises(PdfExtractError):
        extract_pdf(b'%PDF-1.4 basura absoluta no parseable')


def test_pdf_vacio_sin_texto_lanza_error():
    # minimal valid PDF with no text -> PdfExtractError (no OCR fallback)
    minimal = (b'%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n'
               b'2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n'
               b'3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 10 10]>>'
               b'endobj\ntrailer<</Root 1 0 R>>\n')
    with pytest.raises(PdfExtractError):
        extract_pdf(minimal)
