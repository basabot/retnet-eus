"""Tests for the BPE Transformer baseline and bits/byte evaluator (src/bpe_baseline.py)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from src.bpe_baseline import (
    BPETokenDataset,
    BPETransformerConfig,
    StratifiedBPEDevEvaluator,
    build_bpe_model,
    count_non_embedding_parameters,
    decode_utf8_clean,
)
from src.model import ModelConfig, build_model


def _make_tiny_bpe_env(tmp_path: Path):
    """Train a tiny ByteLevel BPE tokenizer and create synthetic train/dev splits."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    text = ("Kaixo mundua, euskara ederra da eta morfologia aberatsa du. "
            "Donostia, Bilbo, Gasteiz, Iruñea eta Baiona. ") * 200
    raw = text.encode("utf-8")
    train_bin = tmp_path / "train.bin"
    train_bin.write_bytes(raw)
    dev_bin = tmp_path / "dev.bin"
    dev_bin.write_bytes(raw)
    dev_man = tmp_path / "dev_manifest.jsonl"
    dev_man.write_text(
        json.dumps({"offset": 0, "bytes": len(raw), "fuente": "susa",
                    "estrato": "literatura"}) + "\n", encoding="utf-8")

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=400, show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=[])
    tok.train_from_iterator([text], trainer=trainer)
    tok_path = tmp_path / "bpe_tiny.json"
    tok.save(str(tok_path))
    return train_bin, dev_bin, dev_man, tok_path, tok.get_vocab_size()


def test_paridad_no_embedding_con_retnet_85m():
    """Scientific parity: BPE Transformer matches RetNet non-embedding parameters (<0.05%)."""
    retnet = build_model(ModelConfig())
    bpe = build_bpe_model(BPETransformerConfig())
    n_ret = count_non_embedding_parameters(retnet)
    n_bpe = count_non_embedding_parameters(bpe)
    rel_diff = abs(n_ret - n_bpe) / n_ret
    assert rel_diff < 5e-4, f"RetNet={n_ret:,} vs BPE={n_bpe:,} (diff={rel_diff:.4%})"
    # Weight tying enabled by default
    assert bpe.head.weight is bpe.tok_emb.weight
    # Init regression: with weight tying, initial loss should be near ln(V) ~= 10.37
    x = torch.randint(0, bpe.cfg.vocab_size, (1, 16))
    y = torch.randint(0, bpe.cfg.vocab_size, (1, 16))
    with torch.no_grad():
        loss0 = torch.nn.functional.cross_entropy(
            bpe(x).reshape(-1, bpe.cfg.vocab_size).float(), y.reshape(-1)).item()
    ln_v = math.log(bpe.cfg.vocab_size)
    assert 0.85 * ln_v < loss0 < 1.25 * ln_v, f"anomalous initial loss: {loss0:.2f} vs ln(V)={ln_v:.2f}"


def test_bpe_causalidad_y_sin_bias():
    """Causal attention: logits[:, :k] do not depend on future tokens; bias-free Linear layers."""
    cfg = BPETransformerConfig(vocab_size=256, hidden_dim=32, num_layers=2,
                               num_heads=4, ffn_dim=64, max_seq_len=32)
    m = build_bpe_model(cfg).eval()
    for mod in m.modules():
        if isinstance(mod, torch.nn.Linear):
            assert mod.bias is None
    x = torch.randint(0, 256, (1, 16))
    with torch.no_grad():
        full = m(x)
        trunc = m(x[:, :7])
    assert torch.allclose(full[:, :7], trunc, atol=1e-5)


def test_decode_utf8_clean_bordes_truncados():
    """Trims split UTF-8 bytes at window boundaries (e.g. 'ñ' = C3 B1)."""
    s = "Iruñea eta euskara"
    raw = s.encode("utf-8")
    # slice right through the middle of 'ñ' at both start and end
    sliced = raw[4:] + raw[:4]  # starts at 0xB1, ends at 0xC3
    clean, nb = decode_utf8_clean(sliced)
    assert len(clean.encode("utf-8")) == nb
    assert clean.startswith("ea") and clean.endswith("Iru")


def test_stratified_bpe_evaluator_bpb_exacto_y_restaura_train(tmp_path):
    """Uniform model (logits=0) over vocab V yields bpb == log2(V) / (B/tok)."""
    _, dev_bin, dev_man, tok_path, V = _make_tiny_bpe_env(tmp_path)
    ev = StratifiedBPEDevEvaluator(
        dev_bin, dev_man, tok_path, weights={"literatura": 1.0},
        byte_window=512, max_seq_len=256, windows_per_estratum=3)

    class UniformModel(torch.nn.Module):
        def forward(self, x):
            return torch.zeros(x.shape[0], x.shape[1], V)

    m = UniformModel()
    m.train()
    res = ev.evaluate(m)
    assert m.training is True, "must restore model.training after evaluation"
    est = res["por_estrato"]["literatura"]
    expected_bpb = math.log2(V) / est["bytes_per_token"]
    assert math.isclose(est["bpb"], expected_bpb, rel_tol=1e-4)
    assert math.isclose(res["bpb_agregado"], expected_bpb, rel_tol=1e-4)


def test_bpe_dataset_streaming_y_offset(tmp_path):
    """BPETokenDataset yields (x, y) shifted by 1 and respects index_offset."""
    train_bin, _, _, tok_path, _ = _make_tiny_bpe_env(tmp_path)
    ds0 = BPETokenDataset(train_bin, tok_path, seq_len=32, seed=7,
                          samples_per_epoch=8, index_offset=0)
    ds2 = BPETokenDataset(train_bin, tok_path, seq_len=32, seed=7,
                          samples_per_epoch=8, index_offset=2)
    x0, y0 = ds0[2]
    x2, y2 = ds2[0]
    assert x0.shape == (32,) and y0.shape == (32,)
    assert torch.equal(y0[:-1], x0[1:])
    assert torch.equal(x0, x2) and torch.equal(y0, y2)


# ------------------------------------------------------------------ training CLI
def _tiny_bpe_train_cfg(tmp_path: Path, **over):
    from scripts.train_bpe_baseline import BPETrainingConfig

    train_bin, dev_bin, dev_man, tok_path, V = _make_tiny_bpe_env(tmp_path)
    base = dict(
        vocab_size=V, hidden_dim=48, num_layers=1, num_heads=4, ffn_dim=96,
        max_seq_len=64, seq_len=32, byte_window=256,
        eval_windows_per_estratum=2, batch_size=2, num_workers=0,
        pin_memory=False, dtype=torch.float32,
        corpus_path=str(train_bin), tokenizer_path=str(tok_path),
        dev_corpus_path=str(dev_bin), dev_manifest_path=str(dev_man),
        split_stats_path=str(tmp_path / "missing_stats.json"),
        peak_lr=1e-3, warmup_steps=1, max_steps=3,
        log_every=0, eval_every=0, checkpoint_every=2,
        checkpoint_dir=str(tmp_path / "ckpts_bpe"), seed=0, cpu=True)
    base.update(over)
    return BPETrainingConfig(**base)


def test_bpe_final_checkpoint_is_saved_before_final_eval(tmp_path, monkeypatch):
    """A crash in the final BPE evaluation must not lose the trained weights."""
    import pytest
    import scripts.train_bpe_baseline as tb

    cfg = _tiny_bpe_train_cfg(tmp_path)

    def _boom(self, *a, **k):
        raise RuntimeError("bpe dev eval exploded")

    monkeypatch.setattr(tb.StratifiedBPEDevEvaluator, "evaluate", _boom)
    with pytest.raises(RuntimeError, match="bpe dev eval exploded"):
        tb.train_bpe(cfg)
    final = Path(cfg.checkpoint_dir) / "final.pt"
    assert final.exists()
    assert torch.load(final, map_location="cpu", weights_only=False)["step"] == 3


def test_bpe_train_aborts_on_non_finite_loss(tmp_path, monkeypatch):
    """A NaN loss stops the BPE run before optimizer.step()/checkpointing."""
    import pytest
    import scripts.train_bpe_baseline as tb

    cfg = _tiny_bpe_train_cfg(tmp_path, checkpoint_every=1)
    real_build = tb.build_bpe_model

    def _poisoned(model_cfg):
        m = real_build(model_cfg)
        with torch.no_grad():
            m.tok_emb.weight.fill_(float("nan"))
        return m

    monkeypatch.setattr(tb, "build_bpe_model", _poisoned)
    with pytest.raises(FloatingPointError, match="step 1"):
        tb.train_bpe(cfg)
    assert not list(Path(cfg.checkpoint_dir).glob("*.pt"))


def test_bpe_cli_exposes_optimizer_and_scheduler_parity_flags():
    """The baseline must be trainable with the same recipe as the byte model."""
    from scripts.train_bpe_baseline import parse_args

    d = parse_args([])
    assert (d.optimizer, d.scheduler, d.decay_steps) == ("adamw", "cosine", None)
    c = parse_args(["--optimizer", "muon", "--scheduler", "wsd",
                    "--decay-steps", "5"])
    assert (c.optimizer, c.scheduler, c.decay_steps) == ("muon", "wsd", 5)


def test_bpe_trains_with_muon_wsd_and_keeps_tied_embedding_on_adamw(tmp_path):
    """Muon + WSD on the BPE Transformer: hidden 2D matrices on Muon, the tied
    token embedding / head on AdamW, WSD state in the checkpoint."""
    import scripts.train_bpe_baseline as tb

    cfg = _tiny_bpe_train_cfg(tmp_path, optimizer="muon", scheduler="wsd",
                              decay_steps=1, max_steps=4, checkpoint_every=4)
    summary = tb.train_bpe(cfg)
    assert summary["steps"] == 4 and math.isfinite(summary["final_bpb"])

    ck = torch.load(Path(cfg.checkpoint_dir) / "final.pt", map_location="cpu",
                    weights_only=False)
    assert ck["scheduler"]["decay_steps"] == 1          # WSD state
    groups = ck["optimizer"]["param_groups"]
    assert any(g.get("use_muon") for g in groups)
    assert any(g.get("use_muon") is False for g in groups)

    from src.optim import build_muon_optimizer
    model = build_bpe_model(cfg.model_config())
    opt = build_muon_optimizer(model)
    muon_ids = {id(p) for g in opt.param_groups if g["use_muon"] for p in g["params"]}
    assert id(model.tok_emb.weight) not in muon_ids
    assert id(model.blocks[0].attn.q_proj.weight) in muon_ids
