"""Tests for the stratified dev evaluator (src/evalstrat.py)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from src.evalstrat import StratifiedDevEvaluator


def _dev_fixture(tmp_path: Path):
    """Two strata with distinct texts; manifest in stream order."""
    crawl = b"crawldata " * 8000           # ~88 KB -> fits 5 windows of 2048+1
    lit = b"literatura berezia da hau " * 3000
    blob = crawl + lit
    dev = tmp_path / "corpus_dev.bin"
    dev.write_bytes(blob)
    m = tmp_path / "manifest_dev.jsonl"
    with m.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"sha256": "a", "offset": 0, "bytes": len(crawl),
                            "fuente": "euscrawl", "estrato": "crawl"}) + "\n")
        f.write(json.dumps({"sha256": "b", "offset": len(crawl),
                            "bytes": len(lit), "fuente": "susa",
                            "estrato": "literatura"}) + "\n")
    return dev, m


def test_evaluador_estratificado_estructura_y_pesos(tmp_path):
    dev, m = _dev_fixture(tmp_path)
    ev = StratifiedDevEvaluator(dev, m, weights={"crawl": 0.9,
                                                 "literatura": 0.1},
                                seq_len=2048, windows_per_estratum=3)
    model = torch.nn.Linear(1, 256)  # dummy: logits via ad-hoc module
    # constant-logit dummy model: finite and equal loss per window
    class Const(torch.nn.Module):
        def forward(self, x):
            return torch.zeros(x.shape[0], x.shape[1], 256)

    out = ev.evaluate(Const())
    assert set(out["por_estrato"]) == {"crawl", "literatura"}
    for est, d in out["por_estrato"].items():
        assert d["ventanas"] == 3
        # constant logits -> loss = ln(256)
        assert math.isclose(d["loss_nats"], math.log(256), rel_tol=1e-4)
        assert math.isclose(d["bpb"], 8.0, rel_tol=1e-4)
    assert math.isclose(out["bpb_agregado"], 0.9 * 8.0 + 0.1 * 8.0,
                        rel_tol=1e-6)
    assert out["pesos"] == {"crawl": 0.9, "literatura": 0.1}


def test_evaluador_determinista(tmp_path):
    dev, m = _dev_fixture(tmp_path)
    ev = StratifiedDevEvaluator(dev, m, seq_len=2048, windows_per_estratum=4)
    class Const(torch.nn.Module):
        def forward(self, x):
            return torch.zeros(x.shape[0], x.shape[1], 256)
    a = ev.evaluate(Const())
    b = ev.evaluate(Const())
    assert a == b, "same seeds -> same windows -> identical result"


def test_evaluador_restaura_modo_train(tmp_path):
    """Regression: evaluate() must not leave model.training=False (broke grad ckpt)."""
    dev, m = _dev_fixture(tmp_path)
    ev = StratifiedDevEvaluator(dev, m, seq_len=2048, windows_per_estratum=2)

    class Const(torch.nn.Module):
        def forward(self, x):
            return torch.zeros(x.shape[0], x.shape[1], 256)

    model = Const()
    model.train()
    assert model.training is True
    ev.evaluate(model)
    assert model.training is True, "must restore model.training after evaluation"

    model.eval()
    ev.evaluate(model)
    assert model.training is False, "must preserve model.eval() if already in eval"
