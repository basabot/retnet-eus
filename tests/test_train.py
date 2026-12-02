"""Tests for src/train.py — byte-level training loop (Phase 2).

Run on CPU with tiny configs and a synthetic corpus (tmp_path); offline.
The periodic-pattern corpus (repeated phrase) is learnable, verifying that
the training loop decreases loss (random bytes would not).
"""
from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from src.model import ModelConfig, build_model
from src.train import (CosineWithWarmup, TrainingConfig, WSDWithWarmup,
                       evaluate, load_checkpoint, micro_step, save_checkpoint,
                       split_params_by_decay, train)


def _make_corpus(tmp_path: Path, nbytes: int = 20_000,
                 structured: bool = True, seed: int = 0):
    """Synthetic corpus: learnable periodic phrase (or random bytes)."""
    import numpy as np
    if structured:
        phrase = b"kaixo mundua, euskara ederra da. "
        data = (phrase * (nbytes // len(phrase) + 1))[:nbytes]
    else:
        data = np.random.default_rng(seed).integers(
            0, 256, size=nbytes, dtype=np.uint8).tobytes()
    corpus = tmp_path / "corpus.bin"
    corpus.write_bytes(data)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps({
        "url": "sintetico", "fuente": "test", "licencia": "test",
        "sha256": "x", "palabras": 1, "bytes": nbytes}) + "\n",
        encoding="utf-8")
    return corpus, manifest


def _tiny_cfg(tmp_path: Path, **over) -> TrainingConfig:
    """Tiny config for fast CPU tests (1-layer model, fp32)."""
    corpus, manifest = _make_corpus(tmp_path, structured=True)
    base = dict(
        hidden_dim=64, num_layers=1, num_heads=4, ffn_dim=128,
        max_seq_len=256, seq_len=64, batch_size=2, eval_batch_size=2,
        split_ratio=0.05, num_workers=0, pin_memory=False,
        peak_lr=3e-4, warmup_steps=5, max_steps=10, weight_decay=0.1,
        beta1=0.9, beta2=0.95, eps=1e-8, floor_lr=1e-5,
        grad_accum=1, grad_clip=1.0,
        log_every=0, eval_every=0, checkpoint_every=0,
        checkpoint_dir=str(tmp_path / "ckpts"),
        corpus_path=str(corpus), manifest_path=str(manifest),
        dev_corpus_path=None, dev_manifest_path=None, split_stats_path=None,
        seed=0, cpu=True, dtype=torch.float32,
    )
    base.update(over)
    return TrainingConfig(**base)


def _tiny_model(dtype=torch.float32):
    return build_model(ModelConfig(hidden_dim=64, num_layers=1, num_heads=4,
                                   ffn_dim=128, max_seq_len=64), dtype=dtype)


# ------------------------------------------------------------------ a)
def test_split_params_by_decay():
    """Weight decay ONLY on Linear weights (2-D); RMSNorm (1-D) without decay."""
    m = _tiny_model()
    groups = split_params_by_decay(m, 0.1)
    assert len(groups) == 2
    decay, no_decay = groups[0]["params"], groups[1]["params"]
    assert groups[0]["weight_decay"] == 0.1
    assert groups[1]["weight_decay"] == 0.0
    # 1 block: 8 Linears (q,k,v,g,wo + gate,up,down) + head + bit proj = 10;
    # 6 1-D norms (retention pre-norm + q_norm + k_norm + group_norm, FFN pre-norm, final) without decay
    assert len(decay) == 10 and len(no_decay) == 6
    assert all(p.dim() >= 2 for p in decay)
    assert all(p.dim() < 2 for p in no_decay)


# ------------------------------------------------------------------ b)
def test_scheduler_warmup_cos_floor():
    """Schedule curve: ramps up in warmup, decays via cosine, respects floor."""
    m = _tiny_model()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
    sched = CosineWithWarmup(opt, peak_lr=3e-4, warmup_steps=10,
                             max_steps=100, floor_lr=1e-5)
    # linear warmup: increases and reaches peak
    assert sched.get_lr(0) < sched.get_lr(4) < sched.get_lr(9)
    assert sched.get_lr(9) == pytest.approx(3e-4, rel=1e-3)
    # cosine: peak at end of warmup, decays, floor at end
    assert sched.get_lr(10) == pytest.approx(3e-4, rel=1e-3)
    assert sched.get_lr(50) < sched.get_lr(20)
    assert sched.get_lr(100) == pytest.approx(1e-5, rel=1e-3)
    # step() updates optimizer
    sched.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(sched.get_lr(1), rel=1e-6)


# ------------------------------------------------------------------ c)
def test_grad_accum_batch_efectivo_equivalente():
    """grad_accum=2 (2 micro-batches of 2) == grad_accum=1 (batch of 4).

    Mean cross-entropy over the effective batch is identical and the
    accumulated gradients (divided by grad_accum) match.
    """
    torch.manual_seed(0)
    mc = ModelConfig(hidden_dim=32, num_layers=1, num_heads=4, ffn_dim=64,
                     max_seq_len=64)

    def make():
        torch.manual_seed(0)  # identical deterministic init for both cases
        return build_model(mc)  # fp32

    x0 = torch.randint(0, 256, (2, 16))
    y0 = torch.randint(0, 256, (2, 16))
    x1 = torch.randint(0, 256, (2, 16))
    y1 = torch.randint(0, 256, (2, 16))
    dev = torch.device("cpu")

    # Case A: grad_accum=2 with two micro-batches of 2
    mA = make()
    optA = torch.optim.AdamW(mA.parameters(), lr=1e-2)
    cfgA = TrainingConfig(vocab_size=256, grad_accum=2, seq_len=16,
                          batch_size=2, dtype=torch.float32)
    la = (micro_step(mA, x0, y0, cfgA, dev)
          + micro_step(mA, x1, y1, cfgA, dev)) / 2
    optA.step()

    # Case B: grad_accum=1 with concatenated batch of 4
    mB = make()
    optB = torch.optim.AdamW(mB.parameters(), lr=1e-2)
    cfgB = TrainingConfig(vocab_size=256, grad_accum=1, seq_len=16,
                          batch_size=4, dtype=torch.float32)
    lb = micro_step(mB, torch.cat([x0, x1]), torch.cat([y0, y1]), cfgB, dev)
    optB.step()

    assert la == pytest.approx(lb, abs=1e-4)
    # loose tolerance: fp32 accumulation order (2 halves vs 1 full batch)
    # adds ~1e-6 noise; mathematical equivalence is exact.
    for pa, pb in zip(mA.parameters(), mB.parameters()):
        assert torch.allclose(pa, pb, atol=1e-4, rtol=1e-4), \
            "weights diverge after optimizer step"


# ------------------------------------------------------------------ d)
def test_checkpoint_roundtrip(tmp_path):
    """save -> load: identical state_dicts and restored step."""
    torch.manual_seed(0)
    m = _tiny_model(dtype=torch.bfloat16)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    sched = CosineWithWarmup(opt, 1e-3, 10, 100)
    sched.step()
    sched.step()
    path = tmp_path / "ck.pt"
    save_checkpoint(path, m, opt, sched, step=7)

    ck = load_checkpoint(path)
    assert set(ck) == {"model", "optimizer", "scheduler", "step",
                       "rng_state", "cuda_rng_state", "samples_seen"}
    assert ck["step"] == 7
    assert ck["scheduler"]["step"] == 2
    assert ck["samples_seen"] == 0

    m2 = _tiny_model(dtype=torch.bfloat16)
    m2.load_state_dict(ck["model"])
    for pa, pb in zip(m.state_dict().values(), m2.state_dict().values()):
        assert torch.equal(pa, pb)


# ------------------------------------------------------------------ e)
def test_bucle_bf16_corpus_estructurado_baja_loss(tmp_path):
    """Loop runs in bf16 (autocast, no GradScaler) on a corpus with a
    learnable pattern: dev loss decreases and is never NaN."""
    torch.manual_seed(0)
    cfg = _tiny_cfg(tmp_path, dtype=torch.bfloat16, max_steps=30,
                    warmup_steps=5)
    model = build_model(cfg.model_config(), dtype=torch.bfloat16)
    dev = torch.device("cpu")
    from src.train import _make_dev_loader
    dev_loader = _make_dev_loader(cfg)

    before = evaluate(model, dev_loader, cfg, dev)["loss"]
    assert math.isfinite(before)

    summary = train(cfg, model=model, device=dev, _dev_loader=dev_loader)
    assert summary["steps"] == 30
    assert math.isfinite(summary["final_loss"])
    assert not math.isnan(summary["final_loss"])
    assert summary["final_loss"] < before, \
        f"loss should decrease on a learnable corpus: {before:.3f} -> {summary['final_loss']:.3f}"


# ------------------------------------------------------------------ f)
def test_micro_step_logits_shapes():
    """logits [B,L,256] -> valid scalar loss; shifted targets match."""
    torch.manual_seed(0)
    m = _tiny_model(dtype=torch.bfloat16)
    x = torch.randint(0, 256, (2, 16), dtype=torch.uint8)
    y = torch.randint(0, 256, (2, 16))
    cfg = TrainingConfig(vocab_size=256, grad_accum=1, seq_len=16,
                         batch_size=2, dtype=torch.bfloat16)
    loss = micro_step(m, x, y, cfg, torch.device("cpu"))
    assert math.isfinite(loss) and loss > 0
    logits = m(x)
    assert logits.shape == (2, 16, 256)
    assert F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)).ndim == 0


# ------------------------------------------------------------------ g)
def test_resume_continua_desde_step(tmp_path):
    """--resume_from resumes cleanly: step is restored and remaining steps run."""
    torch.manual_seed(0)
    cfg = _tiny_cfg(tmp_path, max_steps=4, checkpoint_every=2)
    s1 = train(cfg)
    assert s1["steps"] == 4
    ck2 = Path(cfg.checkpoint_dir) / "step_2.pt"
    assert ck2.exists()

    cfg2 = replace(cfg, resume_from=str(ck2))
    s2 = train(cfg2)
    assert s2["steps"] == 4, "resumed run must complete up to max_steps"
    assert s2["samples_seen"] == s1["samples_seen"] == 4 * cfg.batch_size


# ------------------------------------------------------------------ h)
def test_master_weights_y_adamw_fp32_con_autocast_bf16(tmp_path):
    """With bf16 autocast, both master weights AND AdamW state stay in fp32.
    train() must promote a bf16 model to fp32 (AdamW state inherits parameter
    dtype via zeros_like)."""
    torch.manual_seed(0)
    cfg = _tiny_cfg(tmp_path, dtype=torch.bfloat16, max_steps=2,
                    warmup_steps=1, checkpoint_every=1)
    m = _tiny_model(dtype=torch.bfloat16)
    train(cfg, model=m)
    assert all(p.dtype is torch.float32 for p in m.parameters()), \
        "master weights must be fp32 even when autocast runs in bf16"
    ck = load_checkpoint(Path(cfg.checkpoint_dir) / "final.pt")
    estados = ck["optimizer"]["state"].values()
    assert estados, "checkpoint must include AdamW optimizer state"
    for s in estados:
        assert s["exp_avg"].dtype is torch.float32
        assert s["exp_avg_sq"].dtype is torch.float32


def test_cli_parse_args_defaults():
    """CLI produces canonical post-dedup + RetNet 85M defaults."""
    from src.train import parse_args
    cfg = parse_args([])
    assert cfg.hidden_dim == 768 and cfg.num_layers == 12 and cfg.num_heads == 12
    assert cfg.ffn_dim == 1792 and cfg.max_seq_len == 16384
    assert cfg.input_layer == "bits"
    assert cfg.corpus_path == "data/corpus/split/corpus_train.bin"
    assert cfg.manifest_path == "data/corpus/split/manifest_train.jsonl"
    assert cfg.dev_corpus_path == "data/corpus/split/corpus_dev.bin"
    assert cfg.dev_manifest_path == "data/corpus/split/manifest_dev.jsonl"
    assert cfg.split_stats_path == "data/corpus/split/split_stats.json"
    assert cfg.peak_lr == 3e-4 and cfg.warmup_steps == 2000
    assert cfg.weight_decay == 0.1 and cfg.grad_clip == 1.0
    cfg2 = parse_args(["--hidden-dim", "64", "--max-steps", "5",
                       "--input-layer", "embedding",
                       "--dev-corpus-path", "",
                       "--curriculum-order", "berria,susa"])
    assert cfg2.hidden_dim == 64 and cfg2.max_steps == 5
    assert cfg2.input_layer == "embedding"
    assert cfg2.dev_corpus_path is None
    assert cfg2.curriculum_order == ["berria", "susa"]


def test_train_usa_dev_estratificado_externo_y_failsafe(tmp_path):
    """train() evaluates on dev_corpus_path + dev_manifest_path and fails fast if missing."""
    dev_bin = tmp_path / "dev.bin"
    dev_bin.write_bytes(b"euskara testua da hau. " * 400)
    dev_man = tmp_path / "dev_manifest.jsonl"
    dev_man.write_text(json.dumps({
        "offset": 0, "bytes": dev_bin.stat().st_size,
        "fuente": "susa", "estrato": "literatura"}) + "\n", encoding="utf-8")
    stats = tmp_path / "split_stats.json"
    stats.write_text(json.dumps({"weights": {"literatura": 1.0}}), encoding="utf-8")

    cfg = _tiny_cfg(tmp_path, max_steps=2, warmup_steps=1, eval_every=1,
                    dev_corpus_path=str(dev_bin),
                    dev_manifest_path=str(dev_man),
                    split_stats_path=str(stats),
                    eval_windows_per_estratum=2)
    summary = train(cfg)
    assert "final_por_estrato" in summary
    assert "literatura" in summary["final_por_estrato"]
    assert math.isfinite(summary["final_bpb"])

    # Fail-safe: nonexistent dev_corpus_path must raise FileNotFoundError
    cfg_missing = replace(cfg, dev_corpus_path=str(tmp_path / "no_existe.bin"))
    with pytest.raises(FileNotFoundError, match="dev_corpus_path"):
        train(cfg_missing)


def test_running_loss_se_resetea_entre_logs(tmp_path, caplog):
    """Regression: running_loss resets after each log (does not grow linearly)."""
    import logging
    cfg = _tiny_cfg(tmp_path, max_steps=6, warmup_steps=1, log_every=2)
    with caplog.at_level(logging.INFO, logger="src.train"):
        train(cfg)
    losses = []
    for rec in caplog.records:
        if rec.message.startswith("step "):
            parts = rec.message.split()
            losses.append(float(parts[parts.index("loss") + 1]))
    # With reset, loss at step 6 stays <= ~6.0 (ln(256)=5.54), never 3x larger
    assert len(losses) >= 3
    assert all(0.0 < l < 7.0 for l in losses), f"inflated running_loss: {losses}"


def test_wsd_scheduler_curva_y_roundtrip():
    """WSD: linear warmup -> constant plateau -> cosine decay to floor."""
    m = _tiny_model()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
    sched = WSDWithWarmup(opt, peak_lr=3e-4, warmup_steps=10,
                          max_steps=100, decay_steps=20, floor_lr=1e-5)
    assert sched.get_lr(0) < sched.get_lr(9)
    assert sched.get_lr(9) == pytest.approx(3e-4, rel=1e-3)
    # stable plateau [10, 80)
    assert sched.get_lr(10) == pytest.approx(3e-4, rel=1e-6)
    assert sched.get_lr(50) == pytest.approx(3e-4, rel=1e-6)
    assert sched.get_lr(79) == pytest.approx(3e-4, rel=1e-6)
    # final decay [80, 100]
    assert sched.get_lr(90) < 3e-4 and sched.get_lr(90) > 1e-5
    assert sched.get_lr(100) == pytest.approx(1e-5, rel=1e-3)
    sched.step()
    sd = sched.state_dict()
    # Resume contract: the checkpoint restores the position; the curve comes
    # from the (identical) config. See test_wsd_resume_honors_extended_max_steps.
    sched2 = WSDWithWarmup(opt, peak_lr=3e-4, warmup_steps=10,
                           max_steps=100, decay_steps=20, floor_lr=1e-5)
    sched2.load_state_dict(sd)
    assert sched2.get_lr() == pytest.approx(sched.get_lr(), rel=1e-6)


def test_muon_wsd_gated_y_checkpoint_roundtrip(tmp_path):
    """Hybrid Muon + WSD + Gated Retention + z-loss train and resume cleanly."""
    torch.manual_seed(0)
    cfg = _tiny_cfg(
        tmp_path, optimizer="muon", scheduler="wsd", decay_steps=4,
        retention_mode="gated", z_loss=1e-4, max_steps=12, warmup_steps=2,
        peak_lr=1e-3, checkpoint_every=6,
    )
    from src.train import _make_dev_loader
    dev_loader = _make_dev_loader(cfg)
    model = build_model(cfg.model_config())
    before = evaluate(model, dev_loader, cfg, torch.device("cpu"))["loss"]
    s1 = train(cfg, model=model, _dev_loader=dev_loader)
    assert s1["final_loss"] < before, f"Muon+Gated must reduce loss: {before:.3f}->{s1['final_loss']:.3f}"

    ck6 = Path(cfg.checkpoint_dir) / "step_6.pt"
    assert ck6.exists()
    cfg2 = replace(cfg, resume_from=str(ck6))
    s2 = train(cfg2, _dev_loader=dev_loader)
    assert s2["steps"] == 12
    assert math.isfinite(s2["final_loss"])


def test_cli_flags_nivel1_y_nivel2():
    """CLI exposes Muon, WSD, Gated Retention, QK-Norm, z-loss, and compile."""
    from src.train import parse_args
    cfg = parse_args([
        "--optimizer", "muon", "--scheduler", "wsd", "--decay-steps", "5000",
        "--retention-mode", "gated", "--no-qk-norm", "--z-loss", "0.0002",
        "--compile",
    ])
    assert cfg.optimizer == "muon"
    assert cfg.scheduler == "wsd" and cfg.decay_steps == 5000
    assert cfg.retention_mode == "gated"
    assert cfg.qk_norm is False
    assert cfg.z_loss == pytest.approx(2e-4)
    assert cfg.compile_model is True


def test_ab_input_layer_corpus_dir_and_gated_mode(tmp_path):
    """ab_input_layer accepts custom --corpus-dir (e.g. latxa_open) and --retention-mode gated."""
    import json
    from scripts.ab_input_layer import main as ab_main

    corpus_dir = tmp_path / "latxa_open"
    corpus_dir.mkdir()
    payload = ("Euskara eta bertsolaritza bizi-bizi daude gaur egun. " * 80).encode("utf-8")
    (corpus_dir / "corpus_train.bin").write_bytes(payload)
    (corpus_dir / "corpus_dev.bin").write_bytes(payload)
    (corpus_dir / "manifest_dev.jsonl").write_text(
        json.dumps({"offset": 0, "bytes": len(payload), "estrato": "wiki"}) + "\n",
        encoding="utf-8",
    )
    (corpus_dir / "split_stats.json").write_text(
        json.dumps({"weights": {"wiki": 1.0}}), encoding="utf-8",
    )
    out_dir = tmp_path / "ab_out"
    ab_main([
        "--corpus-dir", str(corpus_dir),
        "--retention-mode", "gated",
        "--optimizer", "muon",
        "--scheduler", "wsd",
        "--steps", "2",
        "--eval-every", "2",
        "--seeds", "0",
        "--warmup-steps", "1",
        "--seq-len", "64",
        "--batch-size", "2",
        "--grad-accum", "1",
        "--chunk-size", "32",
        "--windows-per-estratum", "1",
        "--hidden-dim", "32",
        "--num-layers", "1",
        "--num-heads", "4",
        "--ffn-dim", "64",
        "--out-dir", str(out_dir),
        "--cpu",
    ])
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert "bits" in summary and "embedding" in summary
    assert len(summary["bits"]["bpb"]) == 1
    assert (out_dir / "bits_seed0.json").exists()
    assert (out_dir / "embedding_seed0.json").exists()


# ------------------------------------------------------------------ resume / fail-safe
def test_wsd_resume_honors_extended_max_steps(caplog):
    """Resuming with a larger step budget keeps the plateau: the checkpoint
    contributes only the position, the current config defines the curve."""
    import logging
    m = _tiny_model()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    old = WSDWithWarmup(opt, peak_lr=1e-3, warmup_steps=2, max_steps=100,
                        decay_steps=10, floor_lr=1e-5)
    for _ in range(50):
        old.step()
    sd = old.state_dict()

    new = WSDWithWarmup(opt, peak_lr=1e-3, warmup_steps=2, max_steps=200,
                        decay_steps=10, floor_lr=1e-5)
    with caplog.at_level(logging.WARNING, logger="src.train"):
        new.load_state_dict(sd)
    assert new.max_steps == 200
    assert new.get_lr() == pytest.approx(1e-3, rel=1e-6)       # step 50: plateau
    assert new.get_lr(120) == pytest.approx(1e-3, rel=1e-6)    # still plateau
    assert new.get_lr(200) == pytest.approx(1e-5, rel=1e-3)
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-3, rel=1e-6)
    assert any("max_steps" in r.message for r in caplog.records), \
        "a schedule mismatch between checkpoint and config must be logged"


def test_cosine_resume_honors_config_and_warns(caplog):
    import logging
    m = _tiny_model()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    old = CosineWithWarmup(opt, 1e-3, 2, 100, floor_lr=1e-5)
    for _ in range(100):
        old.step()
    new = CosineWithWarmup(opt, 1e-3, 2, 200, floor_lr=1e-5)
    with caplog.at_level(logging.WARNING, logger="src.train"):
        new.load_state_dict(old.state_dict())
    assert new.max_steps == 200
    assert new.get_lr() > 1e-5 * 10, "extended run must not sit at floor_lr"
    assert any("max_steps" in r.message for r in caplog.records)


def test_scheduler_resume_same_config_is_silent_and_exact(caplog):
    import logging
    m = _tiny_model()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    old = WSDWithWarmup(opt, 1e-3, 2, 100, decay_steps=10)
    for _ in range(95):
        old.step()
    new = WSDWithWarmup(opt, 1e-3, 2, 100, decay_steps=10)
    with caplog.at_level(logging.WARNING, logger="src.train"):
        new.load_state_dict(old.state_dict())
    assert new.get_lr() == pytest.approx(old.get_lr(), rel=1e-12)
    assert not caplog.records


def test_wsd_resume_past_old_decay_start_warns_lr_jump(caplog):
    """Extending from a checkpoint already inside the old decay phase jumps LR
    back to the plateau; that must be logged, never silent."""
    import logging
    m = _tiny_model()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    old = WSDWithWarmup(opt, 1e-3, 2, 100, decay_steps=10)
    for _ in range(98):
        old.step()
    new = WSDWithWarmup(opt, 1e-3, 2, 200, decay_steps=10)
    with caplog.at_level(logging.WARNING, logger="src.train"):
        new.load_state_dict(old.state_dict())
    assert any("decay" in r.message and "lr" in r.message.lower()
               for r in caplog.records)


def test_train_resume_with_larger_max_steps_keeps_training_lr(tmp_path):
    """End to end: step_N.pt + larger --max-steps must not run at floor_lr."""
    cfg = _tiny_cfg(tmp_path, scheduler="wsd", decay_steps=2, max_steps=6,
                    warmup_steps=1, peak_lr=1e-3, checkpoint_every=4)
    train(cfg)
    ck4 = Path(cfg.checkpoint_dir) / "step_4.pt"
    cfg2 = replace(cfg, resume_from=str(ck4), max_steps=12, checkpoint_every=8)
    train(cfg2)
    ck8 = load_checkpoint(Path(cfg.checkpoint_dir) / "step_8.pt")
    assert ck8["scheduler"]["max_steps"] == 12
    lr8 = ck8["optimizer"]["param_groups"][0]["lr"]
    assert lr8 == pytest.approx(1e-3, rel=1e-6), f"expected plateau lr, got {lr8}"


def test_check_finite_step_raises_with_context():
    from src.train import check_finite_step
    check_finite_step(1.0, 0.5, step=3)
    check_finite_step(1.0, None, step=3)
    with pytest.raises(FloatingPointError, match="step 7"):
        check_finite_step(float("nan"), 0.5, step=7)
    with pytest.raises(FloatingPointError, match="step 8"):
        check_finite_step(1.0, float("inf"), step=8)


def test_train_aborts_on_non_finite_loss_before_checkpoint(tmp_path):
    """A NaN loss must stop the run before optimizer.step()/checkpointing."""
    cfg = _tiny_cfg(tmp_path, max_steps=3, checkpoint_every=1)
    model = build_model(cfg.model_config())
    with torch.no_grad():
        model.head.weight.fill_(float("nan"))
    with pytest.raises(FloatingPointError, match="step 1"):
        train(cfg, model=model)
    assert not list(Path(cfg.checkpoint_dir).glob("*.pt")), \
        "no checkpoint may be written from a non-finite step"


def test_final_checkpoint_is_saved_before_final_eval(tmp_path):
    """A crash in the final evaluation must not lose the trained weights."""
    cfg = _tiny_cfg(tmp_path, max_steps=3, checkpoint_every=2)

    class _Boom:
        def __iter__(self):
            raise RuntimeError("dev eval exploded")

    with pytest.raises(RuntimeError, match="dev eval exploded"):
        train(cfg, _dev_loader=_Boom())
    final = Path(cfg.checkpoint_dir) / "final.pt"
    assert final.exists()
    assert load_checkpoint(final)["step"] == 3


# ------------------------------------------------------------------ overfit smoke gate
def test_overfit_smoke_cli_covers_production_graph_flags():
    """The smoke gate must be able to exercise the graph the long run uses."""
    from scripts.overfit_smoke import parse_args
    cfg, args = parse_args([
        "--compile", "--use-fla", "--chunk-size", "256",
        "--gradient-checkpointing", "--retention-mode", "gated",
        "--optimizer", "muon", "--qk-norm-pre-rope", "--muon-gates-adamw"])
    assert cfg.compile_model is True
    assert cfg.use_fla is True
    assert cfg.chunk_size == 256
    assert cfg.gradient_checkpointing is True
    assert cfg.retention_mode == "gated" and cfg.optimizer == "muon"
    assert cfg.qk_norm_pre_rope is True and cfg.muon_gates_adamw is True
    d, _ = parse_args([])
    assert (d.compile_model, d.use_fla, d.gradient_checkpointing) == (False, False, False)
    assert (d.qk_norm_pre_rope, d.muon_gates_adamw) == (False, False)
    assert d.chunk_size == 64


def test_overfit_smoke_applies_compile_chunk_and_grad_ckpt(tmp_path, monkeypatch):
    import scripts.overfit_smoke as osm

    seen = {}
    real_build = osm.build_model

    def _build(model_cfg):
        m = real_build(model_cfg)
        seen["model"], seen["model_cfg"] = m, model_cfg
        return m

    compiled = []
    monkeypatch.setattr(osm, "build_model", _build)
    monkeypatch.setattr(osm.torch, "compile",
                        lambda m: (compiled.append(m), m)[1])
    cfg = _tiny_cfg(tmp_path, chunk_size=32, compile_model=True,
                    gradient_checkpointing=True)
    r = osm.overfit_smoke(cfg, steps=3, lr=3e-3)
    assert len(r["curva"]) == 3
    assert compiled == [seen["model"]], "cfg.compile_model must reach torch.compile"
    assert seen["model"].gradient_checkpointing is True
    assert seen["model_cfg"].chunk_size == 32 and seen["model_cfg"].use_chunkwise


# ------------------------------------------------------------------ opt-in architecture A/B flags
def test_cli_arch_ab_flags_are_opt_in():
    from src.train import parse_args
    d = parse_args([])
    assert d.qk_norm_pre_rope is False and d.muon_gates_adamw is False
    assert d.model_config().qk_norm_pre_rope is False
    c = parse_args(["--qk-norm-pre-rope", "--muon-gates-adamw"])
    assert c.qk_norm_pre_rope is True and c.muon_gates_adamw is True
    assert c.model_config().qk_norm_pre_rope is True


@pytest.mark.parametrize("mode,gate_names", [
    ("gated", ("decay_proj",)), ("delta", ("decay_proj", "beta_proj"))])
def test_muon_gate_projections_move_to_adamw_only_when_requested(mode, gate_names):
    from src.optim import build_muon_optimizer
    model = build_model(ModelConfig(hidden_dim=64, num_layers=1, num_heads=4,
                                    ffn_dim=128, max_seq_len=64,
                                    retention_mode=mode), dtype=torch.float32)
    gates = {id(p) for n, p in model.named_parameters()
             if any(f".{g}." in n for g in gate_names)}
    assert len(gates) == len(gate_names)

    def muon_ids(opt):
        return {id(p) for g in opt.param_groups if g["use_muon"] for p in g["params"]}

    def adam_decay_ids(opt):
        return {id(p) for g in opt.param_groups
                if not g["use_muon"] and g["weight_decay"] > 0 for p in g["params"]}

    default = build_muon_optimizer(model)
    assert gates <= muon_ids(default), "default grouping must stay unchanged"
    moved = build_muon_optimizer(model, gates_on_adamw=True)
    assert not (gates & muon_ids(moved))
    assert gates <= adam_decay_ids(moved)
    assert id(model.blocks[0].retention.q_proj.weight) in muon_ids(moved)


def test_train_with_arch_ab_flags_runs_and_resumes(tmp_path):
    cfg = _tiny_cfg(tmp_path, optimizer="muon", scheduler="wsd", decay_steps=2,
                    retention_mode="gated", qk_norm_pre_rope=True,
                    muon_gates_adamw=True, max_steps=4, warmup_steps=1,
                    peak_lr=1e-3, checkpoint_every=2)
    s1 = train(cfg)
    assert math.isfinite(s1["final_loss"])
    ck = load_checkpoint(Path(cfg.checkpoint_dir) / "step_2.pt")
    assert "blocks.0.retention.q_norm_pre.weight" in ck["model"]
    s2 = train(replace(cfg, resume_from=str(Path(cfg.checkpoint_dir) / "step_2.pt")))
    assert s2["steps"] == 4
    # A default-order model must refuse this checkpoint (no silent cross-load).
    with pytest.raises(RuntimeError, match="q_norm"):
        train(replace(cfg, qk_norm_pre_rope=False,
                      resume_from=str(Path(cfg.checkpoint_dir) / "step_2.pt")))
