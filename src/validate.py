"""Document validation: length, code detection, bilingualism, and fastText LID.

Poetry/forums are controlled at source selection; automatic rejection filters
applied here are ``short`` (<300 words), ``code``, ``bilingual``, and
``non_eu`` (fastText).
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Protocol

log = logging.getLogger(__name__)

#: Download URL for the fastText language identification model.
LID_MODEL_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"

#: Word token pattern: letters only (no digits or underscores).
WORD_RE = re.compile(r'[^\W\d_]+', re.UNICODE)

#: Sample length cap for fastText on long documents (books).
#: lid.176 predicts per line: feeding a full book as one line is slow and
#: unstable. Sample from the CENTER of the text (the start often has covers
#: or publisher credits that skew language detection).
FASTTEXT_SAMPLE_CHARS = 100_000

#: Unambiguous code snippet markers.
CODE_MARKERS = ('```', 'def ', 'import ', 'function(', 'class ')

#: Abnormal code-symbol density threshold relative to text length.
CODE_SYMBOL_DENSITY = 0.004

#: Spanish stopwords (~30) not shared with Basque.
ES_STOPWORDS = frozenset((
    'de', 'la', 'que', 'el', 'en', 'y', 'a', 'los', 'se', 'del', 'las',
    'un', 'por', 'con', 'no', 'una', 'su', 'para', 'es', 'al', 'lo',
    'como', 'más', 'pero', 'sus', 'le', 'ya', 'este', 'si', 'porque',
))

#: English stopwords (~30) not shared with Basque.
EN_STOPWORDS = frozenset((
    'the', 'of', 'and', 'to', 'in', 'is', 'that', 'for', 'it', 'as',
    'with', 'was', 'on', 'be', 'at', 'by', 'this', 'had', 'not', 'are',
    'but', 'from', 'or', 'have', 'an', 'they', 'which', 'one', 'you',
))


class LanguageDetector(Protocol):
    """Minimal language detector interface (injectable for tests)."""

    def predict(self, text: str) -> tuple[str, float]:
        """Return (label, probability), e.g., ('__label__eu', 0.98)."""
        ...


class FastTextDetector:
    """fastText detector (lid.176.bin) with lazy import."""

    def __init__(self, model_path: str) -> None:
        path = Path(model_path)
        if not path.exists():
            raise RuntimeError(
                f"Modelo fastText no encontrado en '{model_path}'. "
                f"Descárgalo con:\n  curl -L {LID_MODEL_URL} -o {model_path}"
            )
        import fasttext  # fasttext-predict package exposes the 'fasttext' module
        self._model = fasttext.load_model(str(path))

    def predict(self, text: str) -> tuple[str, float]:
        # fastText processes a single line: collapse newlines/whitespace.
        line = ' '.join(text.split())
        labels, probs = self._model.predict(line)
        return labels[0], float(probs[0])


def count_words(text: str) -> int:
    """Count word tokens (>=2 characters) in the document."""
    return sum(1 for w in WORD_RE.findall(text) if len(w) >= 2)


def merged_validation_config(cfg: dict, spec: dict | None) -> dict:
    """Effective validation config for a source: global defaults + override.

    Each source in ``config.yaml`` may define its own
    ``validation: {min_words: X, fasttext_prob: Y}``; omitted keys inherit
    global settings. Returns a complete config dict for ``DocumentValidator``.
    """
    merged = dict(cfg.get('validation', {}))
    if spec and isinstance(spec.get('validation'), dict):
        merged.update(spec['validation'])
    return {'validation': merged}


def center_sample(text: str, limit: int = FASTTEXT_SAMPLE_CHARS) -> str:
    """Extract up to ``limit`` chars from the CENTER of the document.

    One book = one document: language validation runs on this sample
    because full books are too large for a single ``predict`` line.
    """
    if len(text) <= limit:
        return text
    start = (len(text) - limit) // 2
    return text[start:start + limit]


class DocumentValidator:
    """Validation chain: short -> code -> bilingual -> non_eu.

    fastText detection uses :func:`center_sample` (100k-char central slice),
    which is representative and stable for full-length books.
    """

    def __init__(self, config: dict, detector: LanguageDetector | None = None) -> None:
        v = config.get('validation', {})
        self.min_words = int(v.get('min_words', 300))
        self.min_prob = float(v.get('fasttext_prob', 0.95))
        self.model_path = str(v.get('fasttext_model', 'data/models/lid.176.bin'))
        self.bilingual_ratio = float(v.get('bilingual_stopword_ratio', 0.05))
        self._detector = detector

    def detector(self) -> LanguageDetector:
        """Lazy detector: model is loaded only when needed."""
        if self._detector is None:
            self._detector = FastTextDetector(self.model_path)
        return self._detector

    def validate(self, text: str) -> tuple[bool, str]:
        """Return (ok, reason); reason is 'ok' or the rejection cause."""
        words = [w for w in WORD_RE.findall(text) if len(w) >= 2]
        if len(words) < self.min_words:
            return False, 'short'
        if self._looks_like_code(text):
            return False, 'code'
        if self._stopword_density(words) > self.bilingual_ratio:
            return False, 'bilingual'
        label, prob = self.detector().predict(center_sample(text))
        if label != '__label__eu' or prob < self.min_prob:
            return False, 'non_eu'
        return True, 'ok'

    def _looks_like_code(self, text: str) -> bool:
        for marker in CODE_MARKERS:
            if marker in text:
                return True
        symbols = sum(text.count(c) for c in '{}[]<>')
        return symbols / max(len(text), 1) > CODE_SYMBOL_DENSITY

    def _stopword_density(self, words: list[str]) -> float:
        tokens = [w.lower() for w in words]
        hits = sum(1 for t in tokens if t in ES_STOPWORDS or t in EN_STOPWORDS)
        return hits / max(len(tokens), 1)
