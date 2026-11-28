"""Tests for the charset whitelist."""
from src.charset import WHITELIST, clean_text, to_uint8


def test_emoji_y_simbolos_eliminados():
    assert clean_text('Kaixo 😀 mundua!') == 'Kaixo mundua!'
    assert clean_text('prezioa: 5€ — 50% §') == 'prezioa: 5 — 50'
    assert clean_text('a\tb') == 'a b'


def test_digitos_y_puntuacion_se_conservan():
    s = '3 urte, 12 hilabete; eta 100 lasai. Zer? (bai)'
    assert clean_text(s) == s


def test_diacriticos_y_latin_extendido():
    s = 'ñ ü ç á é í ó ú à è ì ò ù â ê î ô û ä ë ï ö ÿ å æ ø œ ß ð þ ł ħ ı'
    assert clean_text(s) == s
    for ch in 'ñüçáàŁĦ':
        assert ch in WHITELIST


def test_no_lowercase():
    assert clean_text('KAIXO kaixo') == 'KAIXO kaixo'


def test_espacios_multiples_colapsados():
    assert clean_text('a  b   c     d') == 'a b c d'


def test_crlf_y_saltos_normalizados():
    assert clean_text('a\r\nb\r\n\r\n\r\nc') == 'a\nb\n\nc'
    assert clean_text('a\rb') == 'a\nb'


def test_nbsp_mapea_a_espacio():
    # U+00A0 is not in the whitelist: mapped to space BEFORE filtering
    assert clean_text('kaixo\u00a0mundua') == 'kaixo mundua'
    assert clean_text('a\u00a0\u00a0b') == 'a b'


def test_to_uint8_bytes_utf8():
    assert to_uint8('ñ') == b'\xc3\xb1'  # UTF-8 multibyte -> 2 uint8
    assert to_uint8('A1.') == b'A1.'
    assert to_uint8('x😀y') == b'xy'


def test_control_invisible_eliminado():
    assert clean_text('kaixo\x00mun\x7fdia') == 'kaixomundia'
    assert clean_text('a\u200bb') == 'ab'  # zero-width space
