"""Tests for src/model.py — byte-level RetNet graph (Phase 2).

Mathematical structure validation (without train.py). Runs on CPU with
small configs.
"""
from __future__ import annotations

import pytest
import torch

from src.model import (BitLevelProjection, ModelConfig, RetentionLayer,
                       RetNetModel, build_model, count_parameters)


def tiny_cfg(**overrides) -> ModelConfig:
    """Small config for fast CPU tests."""
    base = dict(hidden_dim=64, num_layers=2, num_heads=4, ffn_dim=128,
                max_seq_len=256, dtype=torch.float32)
    base.update(overrides)
    return ModelConfig(**base)


# ---------------------------------------------------------------- projection
def test_bit_decomposition_valores():
    """Decomposition of known bytes: LSB first."""
    x = torch.tensor([[0, 1, 2, 3, 128, 255]], dtype=torch.uint8)  # [1,6]
    bits = BitLevelProjection.decompose(x)                          # [1,6,8] fp32
    assert bits.dtype == torch.float32, "bit mask must be float32"
    b = bits[0]                                                     # [6,8]
    assert torch.equal(b[0], torch.zeros(8))
    assert torch.equal(b[1], torch.tensor([1., 0, 0, 0, 0, 0, 0, 0]))
    assert torch.equal(b[2], torch.tensor([0., 1, 0, 0, 0, 0, 0, 0]))
    assert torch.equal(b[3], torch.tensor([1., 1, 0, 0, 0, 0, 0, 0]))
    assert torch.equal(b[4], torch.tensor([0., 0, 0, 0, 0, 0, 0, 1]))
    assert torch.equal(b[5], torch.ones(8))


def test_bit_projection_shape_y_cero():
    """Shape [B,L,D]; bias-free => zero input -> zero output."""
    proj = BitLevelProjection(hidden_dim=64)
    x = torch.zeros(2, 16, dtype=torch.uint8)
    out = proj(x)
    assert out.shape == (2, 16, 64)
    assert torch.all(out == 0), "no bias: zero in -> zero out"


def test_no_embedding():
    """Invariant: nn.Embedding is disallowed across the default model."""
    model = build_model(tiny_cfg())
    for mod in model.modules():
        assert not isinstance(mod, torch.nn.Embedding), \
            f"nn.Embedding found: {mod}"


# ----------------------------------------------------------------- param count
def test_param_count_default_en_rango():
    """Default config: ~85M parameter family (6.134 GB at ~20:1)."""
    cfg = ModelConfig()  # D=768, L=12, h=12, ffn=2048
    model = build_model(cfg)
    n = count_parameters(model)
    assert 80_000_000 <= n <= 90_000_000, f"param count {n} out of range"
    print(f"\n[INFO] param count DEFAULT = {n:,} ({n/1e6:.1f}M)")


def test_param_count_escalable():
    """The same code scales to a small model (parameterization)."""
    small = build_model(tiny_cfg())
    big = build_model(ModelConfig())  # default
    assert count_parameters(small) < count_parameters(big)


# -------------------------------------------------------------------- forward
def test_forward_shapes_tiny():
    """forward uint8 [B,L] -> logits [B,L,256]."""
    cfg = tiny_cfg()
    model = build_model(cfg)
    x = torch.randint(0, 256, (2, 32), dtype=torch.uint8)
    logits = model(x)
    assert logits.shape == (2, 32, cfg.vocab_size)
    assert logits.dtype == torch.float32


def test_forward_bf16_no_crash():
    """bf16 forward pass with small config does not crash."""
    cfg = tiny_cfg(dtype=torch.bfloat16)
    model = build_model(cfg, dtype=torch.bfloat16)
    x = torch.randint(0, 256, (2, 16), dtype=torch.uint8)
    logits = model(x)
    assert logits.shape == (2, 16, 256)
    assert logits.dtype == torch.bfloat16


# ------------------------------------------------------- retention consistency
def test_retention_paralela_vs_recurrente():
    """Parallel form (QK^T ⊙ D)V must match recurrent form
    (s_n = gamma s_{n-1} + k_n v_n^T) — catches mask bugs."""
    cfg = tiny_cfg(hidden_dim=32, num_heads=4, ffn_dim=64, num_layers=1)
    layer = RetentionLayer(cfg).float()
    x = torch.randn(2, 12, 32)
    with torch.no_grad():
        out_p = layer(x)
        out_r = layer.forward_recurrent(x)
    assert out_p.shape == out_r.shape == (2, 12, 32)
    max_err = (out_p - out_r).abs().max().item()
    assert max_err < 1e-3, f"parallel vs recurrent: max_err={max_err}"
    print(f"\n[INFO] paralela vs recurrente max_err = {max_err:.2e}")


def test_retention_mascara_causal():
    """Decay mask is causal: out[n] does not depend on pos > n."""
    cfg = tiny_cfg(hidden_dim=16, num_heads=2, ffn_dim=32, num_layers=1)
    layer = RetentionLayer(cfg).float()
    x = torch.randn(1, 8, 16)
    with torch.no_grad():
        out_full = layer(x)
        # context truncated to 4: out[0:4] must equal that of x[0:4]
        out_trunc = layer(x[:, :4])
    assert torch.allclose(out_full[:, :4], out_trunc, atol=1e-4), \
        "output at n must not depend on future positions"


def test_gamma_multi_escala():
    """Distinct gamma per head, values in 0.90-0.999."""
    cfg = tiny_cfg()
    layer = RetentionLayer(cfg)
    g = layer._gamma
    assert g.shape == (cfg.num_heads,)
    assert len(set(g.tolist())) == cfg.num_heads, "gamma must differ per head"
    assert g.min() >= 0.90 and g.max() <= 0.999999


def test_rmsnorm_no_bias():
    """RMSNorm without bias (weight only)."""
    cfg = tiny_cfg()
    model = build_model(cfg)
    for mod in model.modules():
        if isinstance(mod, torch.nn.Linear):
            assert mod.bias is None, "no bias anywhere in the model"


def test_retention_recurrent_bf16_no_dtype_mismatch():
    """forward_recurrent in bf16 must not promote state to fp32 (regression).

    Fixed bug: fp32 gamma promoted state s to fp32 and einsum with bf16 q
    raised 'expected scalar type Float but found BFloat16'.
    """
    cfg = tiny_cfg(dtype=torch.bfloat16)
    model = build_model(cfg, dtype=torch.bfloat16)
    layer = model.blocks[0].retention
    x = torch.randn(2, 16, cfg.hidden_dim, dtype=torch.bfloat16)
    out = layer.forward_recurrent(x)
    assert out.dtype == torch.bfloat16
    assert out.shape == x.shape
    # approximate agreement with parallel form (loose: bf16 precision)
    par = layer.forward(x)
    assert (par - out).abs().max().item() < 1.0


# ------------------------------------------------------- chunkwise retention
def test_chunkwise_equiv_paralela_fp32():
    """forward_chunkwise reproduces the parallel form EXACTLY (fp32).
    Configs L=64/chunk=16 and L=33/chunk=8 (partial final chunk)."""
    for L, C in [(64, 16), (33, 8)]:
        cfg = tiny_cfg(hidden_dim=32, num_heads=4, ffn_dim=64, num_layers=1)
        layer = RetentionLayer(cfg).float()
        x = torch.randn(2, L, 32)
        with torch.no_grad():
            p = layer(x)
            c = layer.forward_chunkwise(x, C)
        assert p.shape == c.shape == (2, L, 32)
        assert torch.allclose(p, c, atol=1e-4, rtol=0), \
            f"L={L} C={C} chunkwise != parallel: max_err={(p - c).abs().max().item()}"


def test_chunkwise_equiv_paralela_bf16():
    """Agreement in bf16 (chunked accumulation, reduced precision).
    Documented loose tolerance: bf16 accumulation order introduces ~0.6% noise
    relative to output norm (~5); the fp32 test already enforces exact
    structural equivalence. The 0.1 bound is much tighter than the 1.0 bound
    in the existing bf16 recurrent test and would catch a state exponent bug."""
    for L, C in [(64, 16), (33, 8)]:
        cfg = tiny_cfg(hidden_dim=32, num_heads=4, ffn_dim=64, num_layers=1,
                       dtype=torch.bfloat16)
        layer = RetentionLayer(cfg).to(torch.bfloat16)
        x = torch.randn(2, L, 32, dtype=torch.bfloat16)
        with torch.no_grad():
            p = layer(x)
            c = layer.forward_chunkwise(x, C)
        e = (p - c).abs().max().item()
        assert e < 0.1, f"L={L} C={C} bf16 max_err={e} (out_mag={p.abs().max().item()})"


def test_chunkwise_chunk_ge_L_degenera():
    """chunk_size >= L => single chunk (S=0) => exact single pass."""
    cfg = tiny_cfg(hidden_dim=32, num_heads=4, ffn_dim=64, num_layers=1)
    layer = RetentionLayer(cfg).float()
    x = torch.randn(2, 64, 32)
    with torch.no_grad():
        p = layer(x)
        c = layer.forward_chunkwise(x, 64)   # C == L
        c2 = layer.forward_chunkwise(x, 128)  # C > L
    assert torch.equal(p, c), "C==L must be identical to parallel"
    assert torch.equal(p, c2), "C>L must be identical to parallel"


def test_chunkwise_varios_chunks_y_parcial():
    """Coverage for multiple chunks with a partial final chunk and batch > 1."""
    cfg = tiny_cfg(hidden_dim=64, num_heads=4, ffn_dim=64, num_layers=1)
    layer = RetentionLayer(cfg).float()
    x = torch.randn(3, 100, 64)  # 100 = 3*32 + 4 (partial)
    with torch.no_grad():
        p = layer(x)
        c = layer.forward_chunkwise(x, 32)
    assert torch.allclose(p, c, atol=1e-4, rtol=0)


def test_model_use_chunkwise_flag():
    """use_chunkwise=True flag on RetNetModel uses chunked forward; default
    (False) uses the parallel form."""
    cfg = tiny_cfg(hidden_dim=32, num_heads=4, ffn_dim=64, num_layers=1,
                   max_seq_len=64, chunk_size=8)
    x = torch.randint(0, 256, (2, 64), dtype=torch.uint8)
    par = build_model(cfg)                       # use_chunkwise default False
    par.eval()
    cw = build_model(replace_cfg(cfg, use_chunkwise=True))
    cw.load_state_dict(par.state_dict())         # same weights (flag adds no params)
    cw.eval()
    with torch.no_grad():
        lp = par(x)
        lc = cw(x)
    assert cw.use_chunkwise is True and cw.chunk_size == 8
    assert torch.allclose(lp, lc, atol=1e-4, rtol=0), \
        "forward with use_chunkwise must match parallel"


def replace_cfg(cfg, **overrides):
    from dataclasses import replace
    return replace(cfg, **overrides)


def test_gamma_base_7_semividas_byte_level():
    """Byte-level calibrated gamma = 1 - 2^(-7 - h)
    (fast head half-life ~88 bytes = 4x the ~22 positions in the paper,
    which assumed BPE token positions at ~4.5 bytes/token)."""
    import math as _m
    cfg = tiny_cfg()
    layer = RetentionLayer(cfg)
    g = layer._gamma
    assert g[0].item() == _m.nextafter(1 - 2 ** -7, 1) or abs(g[0].item() - (1 - 2 ** -7)) < 1e-9
    from src.model import gamma_half_lives
    hl = gamma_half_lives(cfg)
    assert hl[0] == pytest.approx(88.38, rel=0.01), \
        f"fast head half-life ~88 bytes, got {hl[0]:.1f}"
    assert all(hl[i] < hl[i + 1] for i in range(len(hl) - 1)), \
        "half-lives must increase monotonically per head"


# --------------------------------------------- 85M default + ablation
def test_config_default_85m():
    """Full RetNet defaults: 85M family
    (D=768, L=12, h=12, ffn=1792 with GroupNorm + Swish gate) and gamma_base=7."""
    cfg = ModelConfig()
    assert (cfg.hidden_dim, cfg.num_layers, cfg.num_heads,
            cfg.ffn_dim) == (768, 12, 12, 1792)
    assert cfg.gamma_base == 7.0
    m = build_model(cfg)
    n = count_parameters(m)
    assert 84_500_000 < n < 86_000_000, f"expected ~85.17M, got {n:,}"


def test_retention_group_norm_y_swish_gate_y_chunkwise_autocast():
    """Full RetNet (Sun et al. 2023): bias-free g_proj, 1D group_norm_weight,
    and chunkwise vs parallel equivalence with fp32 master weights + bf16 autocast."""
    cfg = tiny_cfg(hidden_dim=32, num_heads=4, ffn_dim=64, num_layers=1)
    layer = RetentionLayer(cfg).float()
    assert layer.g_proj.bias is None
    assert layer.group_norm_weight.shape == (32,)
    assert layer.group_norm_weight.dim() == 1
    x = torch.randn(2, 64, 32)
    with torch.no_grad(), torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        p = layer(x)
        c = layer.forward_chunkwise(x, chunk_size=16)
    assert torch.isfinite(p).all() and torch.isfinite(c).all()
    assert (p.float() - c.float()).abs().max().item() < 0.05


def test_input_layer_embedding_brazo_ablacion():
    """Arm B of A/B ablation (ablation only): nn.Embedding(256, D) as input
    layer; the default (project identity) remains BitLevelProjection."""
    import torch.nn as nn
    cfg = tiny_cfg(num_layers=1)
    m_def = build_model(cfg)
    assert isinstance(m_def.input_proj, BitLevelProjection), \
        "default must remain BitLevelProjection"
    cfg_b = tiny_cfg(num_layers=1)
    cfg_b.input_layer = "embedding"
    m_b = build_model(cfg_b)
    assert isinstance(m_b.input_proj, nn.Embedding)
    assert m_b.input_proj.num_embeddings == 256
    assert m_b.input_proj.embedding_dim == cfg_b.hidden_dim
    x = torch.randint(0, 256, (2, 16), dtype=torch.uint8)
    logits = m_b(x)
    assert logits.shape == (2, 16, 256)
    assert torch.isfinite(logits.float()).all()


def test_step_recurrent_equivale_a_forward_paralelo():
    """Incremental O(1) step-by-step inference matches parallel forward exactly."""
    torch.manual_seed(0)
    cfg = tiny_cfg(hidden_dim=32, num_layers=2, num_heads=4, ffn_dim=64)
    model = build_model(cfg).float().eval()
    x = torch.randint(0, 256, (2, 20), dtype=torch.uint8)
    with torch.no_grad():
        logits_par = model(x)
        states = model.init_recurrent_states(2, x.device)
        outs = []
        for pos in range(x.shape[1]):
            lt, states = model.step_recurrent(x[:, pos:pos + 1], states, pos)
            outs.append(lt)
        logits_inc = torch.cat(outs, dim=1)
    max_err = (logits_par - logits_inc).abs().max().item()
    assert max_err < 1e-4, f"step_recurrent != parallel forward: max_err={max_err}"


def test_generate_bytes_greedy_determinista_y_restaura_train():
    """generate_bytes(temperature=0) is deterministic, respects length, and preserves mode."""
    torch.manual_seed(0)
    cfg = tiny_cfg(hidden_dim=32, num_layers=1, num_heads=4, ffn_dim=64)
    model = build_model(cfg).float()
    model.train()
    prompt = b"Kaixo "
    a = model.generate_bytes(prompt, max_new_bytes=12, temperature=0.0)
    b = model.generate_bytes(prompt, max_new_bytes=12, temperature=0.0)
    assert a == b
    assert a.startswith(prompt) and len(a) == len(prompt) + 12
    assert model.training is True


def test_gated_retention_equivalencia_4_modos():
    """GLA / Gated Retention: parallel == recurrent == chunkwise == step_recurrent O(1)."""
    torch.manual_seed(42)
    cfg = tiny_cfg(hidden_dim=32, num_layers=2, num_heads=4, ffn_dim=64,
                   retention_mode="gated")
    model = build_model(cfg).float().eval()
    # Perturb decay_proj so alpha_{h,t} varies dynamically per byte
    for blk in model.blocks:
        torch.nn.init.normal_(blk.retention.decay_proj.weight, std=0.3)

    layer = model.blocks[0].retention
    h_in = torch.randn(2, 37, 32)  # 37 = 2*16 + 5 (partial final chunk)
    with torch.no_grad():
        out_par = layer(h_in)
        out_rec = layer.forward_recurrent(h_in)
        out_chk = layer.forward_chunkwise(h_in, chunk_size=16)
    assert (out_par - out_rec).abs().max().item() < 1e-4
    assert (out_par - out_chk).abs().max().item() < 1e-4

    # Full model: parallel forward vs byte-by-byte step_recurrent
    x = torch.randint(0, 256, (2, 20), dtype=torch.uint8)
    with torch.no_grad():
        logits_par = model(x)
        states = model.init_recurrent_states(2, x.device)
        outs = []
        for pos in range(x.shape[1]):
            lt, states = model.step_recurrent(x[:, pos:pos + 1], states, pos)
            outs.append(lt)
        logits_inc = torch.cat(outs, dim=1)
    assert (logits_par - logits_inc).abs().max().item() < 1e-4


def test_gated_retention_arranca_en_gamma_byte_level():
    """With decay_proj=0 at init, Gated Retention matches fixed gamma_h exactly."""
    cfg = tiny_cfg(hidden_dim=32, num_layers=1, num_heads=4, ffn_dim=64,
                   retention_mode="gated")
    layer = RetentionLayer(cfg).float()
    h = torch.randn(2, 10, 32)
    alpha = layer._log_decay(h).exp()
    expected = layer._gamma.view(1, 4, 1).expand_as(alpha)
    assert torch.allclose(alpha, expected, atol=1e-5)


def test_qk_norm_y_use_fla_failsafe():
    """Configurable QK-Norm; use_fla=True fails explicitly if fla is missing."""
    l_on = RetentionLayer(tiny_cfg(qk_norm=True))
    l_off = RetentionLayer(tiny_cfg(qk_norm=False))
    assert l_on.q_norm is not None and l_on.k_norm is not None
    assert l_off.q_norm is None and l_off.k_norm is None

    l_fla = RetentionLayer(tiny_cfg(use_fla=True))
    try:
        import fla  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="flash-linear-attention"):
            l_fla(torch.randn(1, 8, 64))


# ----------------------------------------------------------- Gated DeltaNet
def test_gated_deltanet_chunkwise_recurrent_y_step_equivalentes():
    """Gated DeltaNet: chunkwise(C=8, C=16, C=L) == forward_recurrent == step_recurrent O(1)."""
    torch.manual_seed(7)
    cfg = tiny_cfg(hidden_dim=32, num_layers=2, num_heads=4, ffn_dim=64,
                   retention_mode="delta", chunk_size=16)
    model = build_model(cfg).float().eval()
    # Perturb decay_proj and beta_proj so alpha_t and beta_t vary dynamically per byte
    for blk in model.blocks:
        torch.nn.init.normal_(blk.retention.decay_proj.weight, std=0.4)
        torch.nn.init.normal_(blk.retention.beta_proj.weight, std=0.4)

    layer = model.blocks[0].retention
    h_in = torch.randn(2, 37, 32)  # 37 = 4*8 + 5 (partial final chunk)
    with torch.no_grad():
        out_rec = layer.forward_recurrent(h_in)
        out_c8 = layer.forward_chunkwise(h_in, chunk_size=8)
        out_c16 = layer.forward_chunkwise(h_in, chunk_size=16)
        out_full = layer.forward_chunkwise(h_in, chunk_size=64)
        out_fwd = layer(h_in)
    assert (out_rec - out_c8).abs().max().item() < 1e-4
    assert (out_rec - out_c16).abs().max().item() < 1e-4
    assert (out_rec - out_full).abs().max().item() < 1e-4
    assert (out_rec - out_fwd).abs().max().item() < 1e-4

    # Causality: truncating sequence must not alter prefix outputs
    with torch.no_grad():
        out_trunc = layer.forward_chunkwise(h_in[:, :13], chunk_size=8)
    assert torch.allclose(out_c8[:, :13], out_trunc, atol=1e-4)

    # Full model: chunkwise forward vs byte-by-byte O(1) step_recurrent
    x = torch.randint(0, 256, (2, 21), dtype=torch.uint8)
    with torch.no_grad():
        logits_cw = model(x)
        states = model.init_recurrent_states(2, x.device)
        outs = []
        for pos in range(x.shape[1]):
            lt, states = model.step_recurrent(x[:, pos:pos + 1], states, pos)
            outs.append(lt)
        logits_inc = torch.cat(outs, dim=1)
    assert (logits_cw - logits_inc).abs().max().item() < 1e-4


def test_gated_deltanet_backward_muon_bf16_y_param_count():
    """Gated DeltaNet trains cleanly with Muon, handles bf16, and stays in ~85M family."""
    from src.optim import build_muon_optimizer

    torch.manual_seed(0)
    cfg = tiny_cfg(hidden_dim=32, num_layers=2, num_heads=4, ffn_dim=64,
                   retention_mode="delta", use_chunkwise=True, chunk_size=8)
    model = build_model(cfg).float()
    opt = build_muon_optimizer(model, lr=1e-3)
    x = torch.randint(0, 256, (2, 20), dtype=torch.uint8)
    y = torch.randint(0, 256, (2, 20), dtype=torch.long)
    logits = model(x)
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"missing gradient for {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite gradient for {name}"
    opt.step()

    # bf16 forward + recurrent parity without dtype errors
    cfg_bf16 = tiny_cfg(hidden_dim=32, num_layers=1, num_heads=4, ffn_dim=64,
                        retention_mode="delta", dtype=torch.bfloat16)
    m_bf16 = build_model(cfg_bf16, dtype=torch.bfloat16)
    x_bf16 = torch.randn(2, 19, 32, dtype=torch.bfloat16)
    l_bf16 = m_bf16.blocks[0].retention
    out_cw = l_bf16.forward_chunkwise(x_bf16, chunk_size=8)
    out_rec = l_bf16.forward_recurrent(x_bf16)
    assert out_cw.dtype == torch.bfloat16 and out_rec.dtype == torch.bfloat16
    assert (out_cw - out_rec).abs().max().item() < 0.1

    # 85M default config with delta mode remains in [80M, 90M]
    n_delta = count_parameters(build_model(ModelConfig(retention_mode="delta")))
    assert 80_000_000 <= n_delta <= 90_000_000


# ---------------------------------------------------------------- QK-Norm order (opt-in)
def _qk_norms(layer: RetentionLayer):
    if layer.q_norm_pre is not None:
        return layer.q_norm_pre, layer.k_norm_pre
    return layer.q_norm, layer.k_norm


def _randomize_qk_gains(model_or_layer) -> None:
    """Non-uniform per-dim gains (the trained regime; ones-init hides the order)."""
    g = torch.Generator().manual_seed(7)
    for mod in model_or_layer.modules():
        if isinstance(mod, RetentionLayer):
            for norm in _qk_norms(mod):
                with torch.no_grad():
                    norm.weight.copy_(0.5 + torch.rand(norm.weight.shape, generator=g))


def test_qk_norm_pre_rope_is_opt_in_and_default_keys_unchanged():
    assert ModelConfig().qk_norm_pre_rope is False
    layer = RetentionLayer(tiny_cfg())
    assert layer.q_norm is not None and layer.q_norm_pre is None
    keys = set(build_model(tiny_cfg()).state_dict())
    assert "blocks.0.retention.q_norm.weight" in keys
    assert not any("norm_pre" in k for k in keys)


def test_qk_norm_pre_rope_requires_qk_norm():
    with pytest.raises(ValueError, match="qk_norm"):
        RetentionLayer(tiny_cfg(qk_norm=False, qk_norm_pre_rope=True))


def test_qk_norm_order_mismatch_fails_loud_on_load():
    """Both orders must not share state-dict keys: checkpoints carry no config,
    so a silent cross-load would compute a different function."""
    post = build_model(tiny_cfg())
    pre = build_model(tiny_cfg(qk_norm_pre_rope=True))
    assert "blocks.0.retention.q_norm_pre.weight" in pre.state_dict()
    assert count_parameters(pre) == count_parameters(post)
    with pytest.raises(RuntimeError, match="q_norm"):
        pre.load_state_dict(post.state_dict())
    with pytest.raises(RuntimeError, match="q_norm"):
        post.load_state_dict(pre.state_dict())


@pytest.mark.parametrize("pre_rope,shift_invariant", [(True, True), (False, False)])
def test_qk_norm_order_relative_position_invariance(pre_rope, shift_invariant):
    """With trained (non-uniform) gains, Q.K must depend only on i-j when the
    gains are applied before RoPE; after RoPE the score also depends on the
    absolute position (documents the default's behavior)."""
    torch.manual_seed(0)
    layer = RetentionLayer(tiny_cfg(qk_norm_pre_rope=pre_rope)).float().eval()
    _randomize_qk_gains(layer)
    x = torch.randn(1, 1, 64).expand(1, 24, 64).contiguous()   # same content at every position
    with torch.no_grad():
        _, q, k, _, _, _ = layer._project(x)
    scores = torch.einsum("bhid,bhjd->bhij", q.float(), k.float())   # [1,H,L,L]
    a = scores[..., 12:20, 4:12]          # pairs (i, j)
    b = scores[..., 16:24, 8:16]          # pairs (i+4, j+4)
    max_diff = (a - b).abs().max().item()
    if shift_invariant:
        assert max_diff < 1e-4
    else:
        assert max_diff > 1e-2


@pytest.mark.parametrize("mode", ["fixed", "gated", "delta"])
def test_qk_norm_pre_rope_equivalence_all_forms(mode):
    """pre-RoPE QK-Norm: parallel == recurrent == chunkwise == step_recurrent."""
    torch.manual_seed(3)
    cfg = tiny_cfg(hidden_dim=32, num_layers=2, num_heads=4, ffn_dim=64,
                   retention_mode=mode, qk_norm_pre_rope=True)
    model = build_model(cfg).float().eval()
    _randomize_qk_gains(model)
    for blk in model.blocks:
        if blk.retention.decay_proj is not None:
            torch.nn.init.normal_(blk.retention.decay_proj.weight, std=0.3)
        if blk.retention.beta_proj is not None:
            torch.nn.init.normal_(blk.retention.beta_proj.weight, std=0.3)
    layer = model.blocks[0].retention
    h_in = torch.randn(2, 37, 32)
    with torch.no_grad():
        out_rec = layer.forward_recurrent(h_in)
        out_chk = layer.forward_chunkwise(h_in, chunk_size=16)
        if mode != "delta":                 # delta has no dense parallel form
            assert (layer(h_in) - out_rec).abs().max().item() < 1e-4
    assert (out_rec - out_chk).abs().max().item() < 1e-4

    x = torch.randint(0, 256, (2, 20), dtype=torch.uint8)
    with torch.no_grad():
        logits_par = model(x)
        states = model.init_recurrent_states(2, x.device)
        outs = []
        for pos in range(x.shape[1]):
            lt, states = model.step_recurrent(x[:, pos:pos + 1], states, pos)
            outs.append(lt)
    assert (logits_par - torch.cat(outs, dim=1)).abs().max().item() < 1e-4
