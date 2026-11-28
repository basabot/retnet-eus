"""Tests for WikiApiSource connector: pagination, politeness, and 429 resilience."""
import time

import requests

from src.sources import WikiApiSource


class FakeApiResp:
    def __init__(self, payload=None, status=200, headers=None):
        self.status_code = status
        self._payload = payload
        self.headers = headers or {}

    def json(self):
        if self._payload is None:
            raise ValueError('no json')
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


class FakeApiSession:
    """Fake session: returns scripted responses and records every call."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.headers = {}

    def get(self, url, params=None, timeout=None, headers=None, **kwargs):
        self.calls.append({'url': url, 'params': dict(params or {}),
                           'headers': dict(headers or {})})
        r = self.responses.pop(0)
        if isinstance(r, dict):
            r = FakeApiResp(r)
        return r


def batch(pages, cont=None):
    d = {'query': {'pages': pages}}
    if cont:
        d['continue'] = cont
    return d


def page(title, extract):
    return {'title': title, 'extract': extract}


def make_source(session, **kw):
    defaults = dict(api_url='https://wiki.example/w/api.php', namespace=104,
                    source_name='w', license='CC-BY-SA-4.0', session=session,
                    delay_s=0.0, retries=3, backoff_base=0.0)
    defaults.update(kw)
    return WikiApiSource(**defaults)


def test_paginacion_con_429_intermedio_recuperado():
    session = FakeApiSession([
        batch([page('A', 'aaa'), page('B', 'bbb')], {'apcontinue': 'C'}),
        FakeApiResp(status=429, headers={'Retry-After': '0'}),
        batch([page('C', 'ccc')]),
    ])
    errors = []
    src = make_source(session, on_error=errors.append)
    docs = list(src.iter())

    assert [d.meta['title'] for d in docs] == ['A', 'B', 'C']
    assert len(session.calls) == 3            # 429 retried, not fatal
    assert errors == []                       # no abort

    # politeness and query metadata
    p0 = session.calls[0]
    assert p0['params']['maxlag'] == '5'
    assert p0['headers']['Api-User-Agent'] == 'retnet-eus-crawler/0.1 (+contacto local)'
    # continuation token from batch 1 is passed on the second request
    assert session.calls[1]['params'].get('apcontinue') == 'C'


def test_error_persistente_notifica_on_error():
    session = FakeApiSession([
        FakeApiResp(status=429, headers={'Retry-After': '0'})] * 3)
    errors = []
    src = make_source(session, on_error=errors.append)
    docs = list(src.iter())
    assert docs == []
    assert len(session.calls) == 3            # exhausted all 3 retries
    assert errors == ['http_error']           # counted, not silently ignored


def test_error_500_reintentable_y_recuperado():
    session = FakeApiSession([
        FakeApiResp(status=503),
        batch([page('X', 'xxx')]),
    ])
    errors = []
    src = make_source(session, on_error=errors.append)
    docs = list(src.iter())
    assert [d.meta['title'] for d in docs] == ['X']
    assert errors == []


def test_cursor_reanuda_desde_continuacion():
    session = FakeApiSession([batch([page('Z', 'zzz')])])
    src = make_source(session, cursor={'apcontinue': 'M'})
    docs = list(src.iter())
    assert len(docs) == 1
    assert session.calls[0]['params']['apcontinue'] == 'M'


def test_delay_entre_peticiones_api():
    session = FakeApiSession([
        batch([page('A', 'aaa')], {'apcontinue': 'B'}),
        batch([page('B', 'bbb')]),
    ])
    src = make_source(session, delay_s=0.1)
    t0 = time.monotonic()
    docs = list(src.iter())
    elapsed = time.monotonic() - t0
    assert len(docs) == 2
    assert elapsed >= 0.09  # minimum delay between the 2 requests


def test_max_pages_limita_emision():
    session = FakeApiSession([
        batch([page('A', 'a'), page('B', 'b'), page('C', 'c')]),
    ])
    src = make_source(session, max_pages=2)
    docs = list(src.iter())
    assert [d.meta['title'] for d in docs] == ['A', 'B']
