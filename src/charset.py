"""Character whitelist and text -> UTF-8 byte conversion.

Preserves extended Latin letters and Basque diacritics, basic punctuation,
ASCII digits 0-9, spaces, and newlines. Everything else is stripped.
Does NOT lowercase (the model requires natural casing).
"""
from __future__ import annotations

import re
import unicodedata

# --- explicit whitelist construction ----------------------------------------

#: Allowed basic punctuation.
PUNCTUATION = frozenset('.,;:!?¿¡"\'()—-…')

#: ASCII digits.
DIGITS = frozenset('0123456789')

#: Preserved whitespace separators.
SEPARATORS = frozenset(' \n')

#: ASCII letters + Unicode category L letters in:
#:   - Latin-1 Supplement / Latin Extended-A / Latin Extended-B (U+00C0..U+024F)
#:   - Latin Extended Additional (U+1E00..U+1EFF)
#: (automatically excludes symbols such as × U+00D7 or ÷ U+00F7)
def _latin_letters() -> frozenset[str]:
    letters: set[str] = set()
    for cp in range(ord('a'), ord('z') + 1):
        letters.add(chr(cp))
    for cp in range(ord('A'), ord('Z') + 1):
        letters.add(chr(cp))
    for block in (range(0x00C0, 0x0250), range(0x1E00, 0x1F00)):
        for cp in block:
            ch = chr(cp)
            if unicodedata.category(ch).startswith('L'):
                letters.add(ch)
    return frozenset(letters)


LATIN_LETTERS = _latin_letters()

#: Complete corpus character whitelist.
WHITELIST = LATIN_LETTERS | PUNCTUATION | DIGITS | SEPARATORS

_MULTI_NEWLINE = re.compile(r'\n{3,}')
_MULTI_SPACE = re.compile(r'[ \t]+')


def clean_text(text: str) -> str:
    """Filter non-whitelisted characters and normalize spaces/newlines.

    - ``\\r\\n`` and ``\\r`` are normalized to ``\\n``.
    - Tabs and consecutive spaces are collapsed to a single space.
    - Three or more consecutive newlines are collapsed to ``\\n\\n`` (paragraph).
    - Casing is preserved.
    """
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    text = text.replace('\u00a0', ' ')  # nbsp -> space (before whitelist filter)
    # Keep whitelisted chars only; tab -> space; strip everything else.
    kept: list[str] = []
    for ch in text:
        if ch in WHITELIST:
            kept.append(ch)
        elif ch == '\t':
            kept.append(' ')
    text = ''.join(kept)
    lines = [_MULTI_SPACE.sub(' ', line).strip() for line in text.split('\n')]
    text = '\n'.join(lines)
    text = _MULTI_NEWLINE.sub('\n\n', text)
    return text.strip('\n ')


def to_uint8(text: str) -> bytes:
    """Clean text -> UTF-8 byte sequence (uint8 per byte)."""
    return clean_text(text).encode('utf-8')
