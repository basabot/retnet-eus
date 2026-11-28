"""Validator tests (short/code/bilingual/non_eu) using a stubbed detector."""
from types import SimpleNamespace

from src.validate import DocumentValidator

CFG = {'validation': {'min_words': 300, 'fasttext_prob': 0.95,
                      'fasttext_model': '/inexistente/lid.176.bin',
                      'bilingual_stopword_ratio': 0.05}}

# Basque filler: 400 words outside es/en stoplists.
PALABRAS = ['etxea', 'gizona', 'neska', 'mutila', 'ikaslea', 'irakaslea',
            'eskola', 'mutilak', 'liburua', 'umea']
FILLER = ' '.join(PALABRAS * 40)


def make_validator(detector=None):
    return DocumentValidator(CFG, detector=detector)


def stub(label='__label__eu', prob=0.97):
    # LanguageDetector protocol: predict(text) -> (label: str, prob: float)
    return SimpleNamespace(predict=lambda t: (label, prob))


def test_corto_rechazado():
    ok, reason = make_validator().validate('kaixo mundua')
    assert not ok and reason == 'short'


def test_codigo_rechazado():
    doc = FILLER + '\n```python\ndef foo(): pass\n```'
    ok, reason = make_validator().validate(doc)
    assert not ok and reason == 'code'


def test_codigo_por_densidad_simbolos():
    doc = FILLER + ' ' + ('{ } [ ] < > ' * 60)
    ok, reason = make_validator().validate(doc)
    assert not ok and reason == 'code'


def test_bilingue_rechazado():
    doc = FILLER + ' ' + ' '.join(
        ['de', 'la', 'que', 'el', 'en', 'los', 'se', 'del', 'las',
         'un', 'por', 'con'] * 4)
    ok, reason = make_validator().validate(doc)
    assert not ok and reason == 'bilingual'


def test_stub_acepta_eu():
    ok, reason = make_validator(detector=stub()).validate(FILLER)
    assert ok and reason == 'ok'


def test_stub_prob_baja_rechaza():
    ok, reason = make_validator(detector=stub(prob=0.90)).validate(FILLER)
    assert not ok and reason == 'non_eu'


def test_stub_otro_idioma_rechaza():
    ok, reason = make_validator(detector=stub(label='__label__es')).validate(FILLER)
    assert not ok and reason == 'non_eu'
