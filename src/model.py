"""RETNET-EUS Phase 2 — byte-level RetNet / GLA computational graph (model.py).

Multi-Scale Retention (RetNet) and data-dependent gated variant (GLA) directly
over raw UTF-8 bytes: no BPE tokenizer and no ``nn.Embedding`` in the primary
bit-level model.

All architectural hyperparameters are parameterized in :class:`ModelConfig` so
the model can be scaled to any corpus budget (Chinchilla ~20:1) without code
changes.

Precision policy: bf16 across the forward pass EXCEPT:
  - input bit decomposition (float32),
  - 1D RoPE rotations (float32, to preserve angular resolution).
fp32 master weights and AdamW optimizer states are managed by ``src/train.py``
via standard mixed precision (``torch.amp.autocast(bf16)``).

Memory profile (bf16, batch=1, N=16384):
  - parallel form: O(B * h * N^2) scores, suitable only for short sequences or
    large-VRAM HPC nodes;
  - chunkwise form (:meth:`RetentionLayer.forward_chunkwise`): O(N) memory,
    mathematically equivalent to the parallel form by splitting ``L`` into
    chunks of ``ModelConfig.chunk_size`` (default 64); peak score buffer drops
    from ``B * h * L^2`` to ``B * h * C^2``;
  - recurrent form (:meth:`RetentionLayer.forward_recurrent` /
    :meth:`RetentionLayer.step_recurrent`): O(1) state memory ``[B, h, d, d]``
    in fp32 for constant-memory autoregressive inference.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

__all__ = ["ModelConfig", "BitLevelProjection", "RMSNorm", "RotaryEmbedding",
           "RetentionLayer", "SwiGLUFFN", "RetNetBlock", "RetNetModel",
           "build_model", "count_parameters", "gamma_half_lives"]


@dataclass
class ModelConfig:
    """Parameterized RetNet / GLA model configuration.

    Defaults define the ~85M byte-level RetNet architecture (Sun et al., 2023):
    ``D=768, L=12, h=12, ffn=1792`` (~85.17M params with per-head GroupNorm and
    Swish output gate), sized for the deduplicated Basque corpus.
    """
    hidden_dim: int = 768         # D
    num_layers: int = 12          # L
    num_heads: int = 12           # h
    ffn_dim: int = 1792           # ffn (SwiGLU, multiple of 128; ~85.17M total)
    max_seq_len: int = 16384      # bytes (context window)
    vocab_size: int = 256         # 1 logit per byte value
    dtype: torch.dtype = torch.bfloat16
    # RoPE: rotate full head_dim (rotate-half), standard frequency base.
    rope_base: float = 10000.0
    # Per-head multi-scale decay: gamma_h = 1 - 2^(-base - h/ratio)
    # base=7 is calibrated at byte granularity — the paper's -5 assumed BPE
    # tokens (~4.5 bytes/token); at byte level half-lives scale ~4x
    # (fastest head: ~22 positions -> ~88 bytes).
    gamma_base: float = 7.0
    gamma_ratio: float = 1.0
    # RMSNorm epsilon (prevents division by zero in bf16).
    eps: float = 1e-6
    # Chunkwise retention (O(N) memory for large-batch long-context training):
    # when True, RetNetModel.forward splits L into chunks of chunk_size and
    # calls forward_chunkwise on each block. Default False uses parallel form.
    use_chunkwise: bool = False
    chunk_size: int = 64
    # Input layer selection (for bit-vs-embedding ablation): "bits" uses
    # BitLevelProjection (primary byte-level model); "embedding" uses
    # nn.Embedding(256, D) as the ablation control arm.
    input_layer: str = "bits"
    # Stability, GLA, and Gated DeltaNet options:
    # - qk_norm: per-head RMSNorm on Q and K after RoPE (stabilizes long bf16 runs).
    # - qk_norm_pre_rope (opt-in, A/B only; default False = unchanged behavior):
    #   apply the QK-Norm *before* RoPE. The learned per-dimension gains then
    #   commute with the rotation, so Q.K depends only on the relative offset;
    #   applied after RoPE (default) trained gains make it depend on the
    #   absolute position too. The two orders use different parameter names
    #   (q_norm / q_norm_pre) so a checkpoint from one cannot be loaded into
    #   the other by mistake (checkpoints carry no config).
    # - retention_mode: "fixed" (standard RetNet gamma_h), "gated" (GLA-style
    #   data-dependent decay initialized at gamma_h), or "delta" (Gated DeltaNet:
    #   data-dependent decay + delta rule associative memory update).
    # - use_fla: use Triton kernels from flash-linear-attention if installed.
    qk_norm: bool = True
    qk_norm_pre_rope: bool = False
    retention_mode: str = "fixed"
    use_fla: bool = False


class RMSNorm(nn.Module):
    """Bias-free Pre-Norm RMSNorm (replaces LayerNorm)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))  # bf16 after .to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x [..., D]; compute variance in fp32 for bf16 numerical stability
        xf = x.float()
        rms = xf.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (xf * rms).to(x.dtype) * self.weight.to(x.dtype)


class BitLevelProjection(nn.Module):
    """Input layer: decomposes each byte into 8 bits and projects via SwiGLU.

    Replaces ``nn.Embedding`` in the primary bit-level architecture.
    Memory: transient ``bits [B, L, 8]`` in fp32 = ``B*L*8*4`` B; bias-free
    projection ``8 -> 2*D`` (bf16 weights) = ``8*2*D*2`` B.
    """

    def __init__(self, hidden_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        # SwiGLU: bias-free projection to 2*D followed by SiLU gating.
        self.proj = nn.Linear(8, 2 * hidden_dim, bias=False)

    @staticmethod
    def decompose(x: torch.Tensor) -> torch.Tensor:
        """Byte ``[B, L]`` uint8 -> bits ``[B, L, 8]`` float32 (bit 0 = LSB)."""
        bits = torch.stack([(x >> i) & 1 for i in range(8)], dim=-1)  # [B,L,8] uint8
        return bits.float()  # initial bit vector is always float32

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,L] uint8
        bits = self.decompose(x)                     # [B,L,8] float32
        dtype = self.proj.weight.dtype               # bf16 after .to(dtype)
        y = self.proj(bits.to(dtype))                # [B,L,2D] bf16
        a, b = y.chunk(2, dim=-1)
        out = F.silu(a) * b                          # SwiGLU -> [B,L,D]
        return out


class RotaryEmbedding(nn.Module):
    """1D RoPE (rotate-half) always computed in float32 to preserve angular precision.

    cos/sin tables are computed on the fly from ``_inv_freq``; ``_inv_freq`` is
    stored as a plain attribute (not a registered buffer) so ``model.to(bf16)``
    never downcasts it.

    Memory: ``freqs [L, D/2]`` in float32 = ``L*D/2*4`` B; cos/sin use 2x that.
    """

    def __init__(self, dim: int, max_seq_len: int, base: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self._inv_freq = inv_freq  # plain attribute (not buffer) to avoid dtype casting

    def forward(self, x: torch.Tensor, seq_len: int) -> torch.Tensor:
        """Rotate ``x`` ``[B, H, L, d]`` (or ``[B, L, D]``) in float32."""
        device = x.device
        inv_freq = self._inv_freq.to(device=device, dtype=torch.float32)
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)                       # [L, d/2] fp32
        cos = freqs.cos()                                      # [L, d/2]
        sin = freqs.sin()
        xf = x.float()                                         # fp32
        d = xf.shape[-1]
        half = d // 2
        x1 = xf[..., :half]                                    # [..., d/2]
        x2 = xf[..., half:]
        # GPT-NeoX style rotate-half:
        #   out1 = x1*cos - x2*sin ; out2 = x1*sin + x2*cos
        cos_b = cos[:seq_len].unsqueeze(0).unsqueeze(0)        # [1,1,L,d/2]
        sin_b = sin[:seq_len].unsqueeze(0).unsqueeze(0)
        out1 = x1 * cos_b - x2 * sin_b
        out2 = x1 * sin_b + x2 * cos_b
        out = torch.cat([out1, out2], dim=-1)
        return out

    def forward_step(self, x: torch.Tensor, pos: int) -> torch.Tensor:
        """Single-position fp32 RoPE rotation at ``pos`` for O(1) inference.

        Takes ``x`` of shape ``[B, H, 1, d]`` and returns ``[B, H, 1, d]`` fp32.
        """
        device = x.device
        inv_freq = self._inv_freq.to(device=device, dtype=torch.float32)
        freqs = float(pos) * inv_freq                          # [d/2] fp32
        cos_b = freqs.cos().view(1, 1, 1, -1)
        sin_b = freqs.sin().view(1, 1, 1, -1)
        xf = x.float()
        half = xf.shape[-1] // 2
        x1, x2 = xf[..., :half], xf[..., half:]
        return torch.cat([x1 * cos_b - x2 * sin_b,
                          x1 * sin_b + x2 * cos_b], dim=-1)


class RetentionLayer(nn.Module):
    """Multi-scale retention (RetNet / GLA) supporting parallel, chunkwise, and recurrent forms.

    Parallel form: ``Ret(X) = ((Q K^T / sqrt(d_head)) ⊙ D) V``, where
    ``D[i, j] = gamma_h^(i-j)`` for ``i >= j`` and ``0`` otherwise (or
    data-dependent cumulative log-decay in ``gated`` mode).

    See :meth:`forward_chunkwise` for O(N) training memory and
    :meth:`forward_recurrent` / :meth:`step_recurrent` for O(1) inference.
    """
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.hidden_dim = cfg.hidden_dim
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.hidden_dim // cfg.num_heads
        assert self.head_dim * self.num_heads == self.hidden_dim, \
            "hidden_dim must be divisible by num_heads"
        if cfg.retention_mode not in ("fixed", "gated", "delta"):
            raise ValueError(
                "retention_mode must be 'fixed', 'gated', or 'delta', "
                f"got {cfg.retention_mode!r}")
        self.retention_mode = cfg.retention_mode
        self.use_fla = cfg.use_fla
        # Bias-free Q, K, V, G (Swish output gate) and output projection (Sun et al., 2023).
        self.q_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False)
        self.g_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False)
        self.wo = nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False)
        self.norm = RMSNorm(cfg.hidden_dim, cfg.eps)
        # Per-head QK-Norm (bias-free fp32 RMSNorm): prevents logit/retention spikes.
        # Exactly one of (q_norm, k_norm) [after RoPE, default] or
        # (q_norm_pre, k_norm_pre) [before RoPE, opt-in] exists when qk_norm is on.
        if cfg.qk_norm_pre_rope and not cfg.qk_norm:
            raise ValueError("qk_norm_pre_rope=True requires qk_norm=True")
        post_rope = cfg.qk_norm and not cfg.qk_norm_pre_rope
        pre_rope = cfg.qk_norm and cfg.qk_norm_pre_rope
        self.q_norm = RMSNorm(self.head_dim, cfg.eps) if post_rope else None
        self.k_norm = RMSNorm(self.head_dim, cfg.eps) if post_rope else None
        self.q_norm_pre = RMSNorm(self.head_dim, cfg.eps) if pre_rope else None
        self.k_norm_pre = RMSNorm(self.head_dim, cfg.eps) if pre_rope else None
        # Per-head GroupNorm (bias-free RMSNorm): stabilizes output scale across
        # heads with different gamma_h (1 / (1 - gamma_h)) on long sequences.
        self.group_norm_weight = nn.Parameter(torch.ones(cfg.hidden_dim))
        self.rope = RotaryEmbedding(self.head_dim, cfg.max_seq_len,
                                    cfg.rope_base)
        # gamma_h = 1 - 2^(-gamma_base - h/ratio), h in 0..H-1 (multi-scale;
        # base 7 = byte-level calibration, see ModelConfig.gamma_base)
        h_idx = torch.arange(self.num_heads, dtype=torch.float32)
        gamma = 1.0 - torch.pow(2.0, -cfg.gamma_base - h_idx / cfg.gamma_ratio)
        self._gamma = gamma  # plain attribute (fp32), not cast by .to()
        if self.retention_mode in ("gated", "delta"):
            # Data-dependent decay (GLA / Gated DeltaNet):
            # alpha_{h,t} = sigmoid(logit(gamma_h) + decay_proj(h_t)_h)
            # Initialized to start exactly at the byte-level gamma_h half-lives.
            self.decay_proj = nn.Linear(cfg.hidden_dim, self.num_heads, bias=False)
            nn.init.zeros_(self.decay_proj.weight)
            gamma_clamped = gamma.clamp(1e-6, 1.0 - 1e-6)
            self.decay_bias = nn.Parameter(torch.logit(gamma_clamped))
        else:
            self.decay_proj = None
            self.decay_bias = None
        if self.retention_mode == "delta":
            # Delta-rule write learning rate: beta_{h,t} = sigmoid(beta_proj(h_t)_h + beta_bias_h)
            self.beta_proj = nn.Linear(cfg.hidden_dim, self.num_heads, bias=False)
            nn.init.zeros_(self.beta_proj.weight)
            self.beta_bias = nn.Parameter(torch.zeros(self.num_heads))
        else:
            self.beta_proj = None
            self.beta_bias = None

    def _log_decay(self, h: torch.Tensor) -> torch.Tensor:
        """Data-dependent log-decay ``[B, H, L]`` in fp32 (<= 0)."""
        assert self.decay_proj is not None and self.decay_bias is not None
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            logits = (F.linear(h.float(), self.decay_proj.weight.float())
                      + self.decay_bias.float().view(1, 1, -1))
            return F.logsigmoid(logits).transpose(1, 2)  # [B, H, L] fp32

    def _beta(self, h: torch.Tensor) -> torch.Tensor:
        """Delta-rule learning rate ``beta in (0, 1)`` of shape ``[B, H, L]`` in fp32."""
        assert self.beta_proj is not None and self.beta_bias is not None
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            logits = (F.linear(h.float(), self.beta_proj.weight.float())
                      + self.beta_bias.float().view(1, 1, -1))
            return torch.sigmoid(logits).transpose(1, 2)  # [B, H, L] fp32

    def _l2_norm_qk(self, q: torch.Tensor, k: torch.Tensor
                    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Unit L2-normalization on Q and K (required for Gated DeltaNet contraction)."""
        with torch.amp.autocast(device_type=q.device.type, enabled=False):
            qf = F.normalize(q.float(), p=2, dim=-1, eps=self.cfg.eps)
            kf = F.normalize(k.float(), p=2, dim=-1, eps=self.cfg.eps)
        return qf.to(q.dtype), kf.to(k.dtype)

    def _decay_mask(self, seq_len: int, device, dtype) -> torch.Tensor:
        """Causal exponential decay mask ``D [H, L, L] = tril(gamma_h^(i-j))``."""
        L = seq_len
        i = torch.arange(L, device=device)[:, None]
        j = torch.arange(L, device=device)[None, :]
        delta = i - j                                  # [L,L]
        mask = delta >= 0
        gamma = self._gamma.to(device=device, dtype=torch.float32)
        gamma = gamma.view(-1, 1, 1)                   # [H,1,1]
        delta_c = delta.clamp_min(0).unsqueeze(0)      # [1,L,L]
        d = torch.where(mask.unsqueeze(0), torch.pow(gamma, delta_c),
                        torch.zeros_like(gamma, dtype=torch.float32))
        return d.to(dtype)                             # [H,L,L]

    @staticmethod
    def _gated_decay_mask(log_g: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Causal gated decay mask ``D [B, H, L, L] = exp(G_i - G_j)`` for ``i >= j``, else 0."""
        L = log_g.shape[-1]
        with torch.amp.autocast(device_type=log_g.device.type, enabled=False):
            csum = log_g.float().cumsum(dim=-1)                        # [B, H, L]
            diff = csum.unsqueeze(-1) - csum.unsqueeze(-2)             # [B, H, L, L]
            mask = torch.tril(torch.ones(L, L, device=log_g.device, dtype=torch.bool))
            d = torch.where(mask, diff.clamp_max(0.0).exp(), torch.zeros_like(diff))
        return d.to(dtype)

    def _project(self, x: torch.Tensor):
        """Pre-norm + Q, K, V projections with fp32 RoPE and optional QK-Norm."""
        h = self.norm(x)                               # pre-norm [B,L,D]
        B, L, D = h.shape
        q = self.q_proj(h).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        if self.q_norm_pre is not None:
            q = self.q_norm_pre(q)
            k = self.k_norm_pre(k)
        q = self.rope(q, L).to(q.dtype)                # RoPE fp32 -> bf16
        k = self.rope(k, L).to(k.dtype)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        if self.retention_mode == "delta":
            q, k = self._l2_norm_qk(q, k)
        return h, q, k, v, B, L

    def _finalize(self, out: torch.Tensor, h: torch.Tensor,
                  residual: torch.Tensor) -> torch.Tensor:
        """Per-head GroupNorm (fp32 RMSNorm) + Swish output gate + ``wo``."""
        B, _, L, _ = out.shape
        out_f = out.float()
        rms = out_f.pow(2).mean(-1, keepdim=True).add(self.cfg.eps).rsqrt()
        w = self.group_norm_weight.view(1, self.num_heads, 1, self.head_dim)
        out = (out_f * rms).to(h.dtype) * w.to(h.dtype)
        out = out.transpose(1, 2).contiguous().view(B, L, self.hidden_dim)
        gate = F.silu(self.g_proj(h))
        return residual + self.wo(gate * out)

    def _forward_fla(self, h: torch.Tensor, q: torch.Tensor, k: torch.Tensor,
                     v: torch.Tensor) -> torch.Tensor:
        """Optional Triton backend via flash-linear-attention (MIT)."""
        if self.retention_mode == "delta":
            try:
                from fla.ops.gated_delta_rule import chunk_gated_delta_rule
            except ImportError as exc:
                raise ImportError(
                    "use_fla=True with retention_mode='delta' requires "
                    "'flash-linear-attention' (pip install flash-linear-attention)"
                ) from exc
            g = self._log_decay(h).transpose(1, 2)       # [B, L, H]
            beta = self._beta(h).transpose(1, 2)         # [B, L, H]
            out, _ = chunk_gated_delta_rule(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                g=g, beta=beta, scale=1.0 / math.sqrt(self.head_dim),
                use_qk_l2norm_in_kernel=False)
            return out.transpose(1, 2)
        if self.retention_mode == "gated":
            try:
                from fla.ops.simple_gla import chunk_simple_gla
            except ImportError as exc:
                raise ImportError(
                    "use_fla=True requires 'flash-linear-attention' "
                    "(pip install flash-linear-attention)") from exc
            g = self._log_decay(h).transpose(1, 2)  # [B, L, H]
            # fla simple_gla expects [B, L, H, d] layout
            out, _ = chunk_simple_gla(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                g=g, scale=1.0 / math.sqrt(self.head_dim), head_first=False)
            return out.transpose(1, 2)
        try:
            from fla.ops.simple_gla import chunk_simple_gla
        except ImportError as exc:
            raise ImportError(
                "use_fla=True requires 'flash-linear-attention' "
                "(pip install flash-linear-attention)") from exc
        B, H, L, _ = q.shape
        log_g = self._gamma.to(q.device, torch.float32).log().view(1, 1, H).expand(B, L, H)
        out, _ = chunk_simple_gla(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            g=log_g, scale=1.0 / math.sqrt(self.head_dim), head_first=False)
        return out.transpose(1, 2)

    def _forward_delta_chunkwise(self, h: torch.Tensor, q: torch.Tensor,
                                 k: torch.Tensor, v: torch.Tensor,
                                 chunk_size: int) -> torch.Tensor:
        """Exact WY chunkwise Gated DeltaNet (Yang et al., ICLR 2025).

        Mathematically identical to :meth:`forward_recurrent` and
        :meth:`step_recurrent` for any ``chunk_size >= 1``:
          ``S_t = alpha_t * S_{t-1} + beta_t * k_t (v_t - alpha_t * k_t^T S_{t-1})^T``
          ``o_t = (q_t / sqrt(d))^T S_t``.
        """
        B, H, L, d = q.shape
        dev, dtype = q.device, q.dtype
        scale = 1.0 / math.sqrt(self.head_dim)
        log_g_all = self._log_decay(h)   # [B, H, L] fp32
        beta_all = self._beta(h)         # [B, H, L] fp32
        s = torch.zeros(B, H, d, d, device=dev, dtype=torch.float32)
        out_chunks: list[torch.Tensor] = []

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            for c0 in range(0, L, chunk_size):
                c1 = min(c0 + chunk_size, L)
                c_len = c1 - c0
                qc = q[:, :, c0:c1].float()       # [B, H, C, d]
                kc = k[:, :, c0:c1].float()
                vc = v[:, :, c0:c1].float()
                gc = log_g_all[:, :, c0:c1]       # [B, H, C]
                bc = beta_all[:, :, c0:c1]        # [B, H, C]

                csum_c = gc.cumsum(dim=-1)                                   # [B, H, C]
                d_mask = self._gated_decay_mask(gc, torch.float32)           # [B, H, C, C] (i >= j)
                strict_lower = torch.tril(
                    torch.ones(c_len, c_len, device=dev, dtype=torch.bool), diagonal=-1)
                decay_strict = d_mask.masked_fill(~strict_lower, 0.0)        # i > j only

                kk = torch.matmul(kc, kc.transpose(-1, -2))                  # [B, H, C, C]
                eye = torch.eye(c_len, device=dev, dtype=torch.float32)
                # Unit lower triangular system (I + M) X = [rhs_w | rhs_u]
                a_mat = eye + bc.unsqueeze(-1) * decay_strict * kk           # [B, H, C, C]
                exp_csum = csum_c.clamp_max(0.0).exp()                       # [B, H, C]
                rhs_w = (bc * exp_csum).unsqueeze(-1) * kc                   # [B, H, C, d]
                rhs_u = bc.unsqueeze(-1) * vc                                # [B, H, C, d]
                sol = torch.linalg.solve_triangular(
                    a_mat, torch.cat([rhs_w, rhs_u], dim=-1),
                    upper=False, unitriangular=True)
                w_mat, u_raw = sol.chunk(2, dim=-1)                          # [B, H, C, d] each

                u_eff = u_raw - torch.matmul(w_mat, s) if c0 > 0 else u_raw  # [B, H, C, d]
                scores = torch.matmul(qc, kc.transpose(-1, -2)) * scale      # [B, H, C, C]
                o_intra = torch.matmul(scores * d_mask, u_eff)               # [B, H, C, d]
                if c0 > 0:
                    o_rec = torch.matmul((qc * exp_csum.unsqueeze(-1)) * scale, s)
                    out_chunks.append((o_intra + o_rec).to(dtype))
                else:
                    out_chunks.append(o_intra.to(dtype))

                if c1 < L:
                    g_end = csum_c[:, :, -1:]                                # [B, H, 1]
                    w_in = (g_end - csum_c).clamp_max(0.0).exp().unsqueeze(-1)
                    s = (g_end.clamp_max(0.0).exp().unsqueeze(-1) * s
                         + torch.matmul(kc.transpose(-1, -2), u_eff * w_in))
        return torch.cat(out_chunks, dim=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x [B, L, D]; parallel form (validation / short sequences / HPC).
        if self.retention_mode == "delta":
            return self.forward_chunkwise(x, chunk_size=self.cfg.chunk_size)
        residual = x
        h, q, k, v, B, L = self._project(x)            # [B,h,L,d] bf16
        if self.use_fla:
            out = self._forward_fla(h, q, k, v)
            return self._finalize(out, h, residual)
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-1, -2)) * scale   # [B,h,L,L]
        if self.retention_mode == "gated":
            d_mask = self._gated_decay_mask(self._log_decay(h), scores.dtype)
        else:
            d_mask = self._decay_mask(L, x.device, scores.dtype)    # [H,L,L]
        scores = scores * d_mask                                 # causal+decay
        out = torch.matmul(scores, v)                            # [B,h,L,d]
        return self._finalize(out, h, residual)

    def forward_recurrent(self, x: torch.Tensor) -> torch.Tensor:
        """O(1)-memory recurrent form (inference and equivalence testing).

        - ``fixed``/``gated``: ``s_n = alpha_n * s_{n-1} + scale * k_n^T v_n``; ``o_n = q_n s_n``.
        - ``delta``: ``s_n = alpha_n * s_{n-1} + beta_n * k_n (v_n - alpha_n * k_n^T s_{n-1})^T``;
          ``o_n = (scale * q_n) s_n``.
        Recurrent state ``[B, h, d, d]`` in fp32 (independent of ``N``).
        """
        residual = x
        h, q, k, v, B, L = self._project(x)
        scale = 1.0 / math.sqrt(self.head_dim)   # matches parallel/chunkwise form
        s = torch.zeros(B, self.num_heads, self.head_dim, self.head_dim,
                        device=x.device, dtype=torch.float32)
        outs: list[torch.Tensor] = []
        if self.retention_mode in ("gated", "delta"):
            alpha_all = self._log_decay(h).exp()                 # [B,H,L] fp32
        else:
            gamma = self._gamma.to(x.device, torch.float32).view(1, self.num_heads, 1, 1)
            alpha_all = None
        beta_all = self._beta(h) if self.retention_mode == "delta" else None
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            qf, kf, vf = q.float(), k.float(), v.float()
            for n in range(L):
                qn = qf[:, :, n, :]                              # [B,h,d] fp32
                kn = kf[:, :, n, :]
                vn = vf[:, :, n, :]
                decay = (alpha_all[:, :, n].view(B, self.num_heads, 1, 1)
                         if alpha_all is not None else gamma)
                if beta_all is not None:
                    s_dec = decay * s
                    v_old = torch.einsum('bhd,bhde->bhe', kn, s_dec)
                    bn = beta_all[:, :, n].unsqueeze(-1)         # [B,h,1]
                    u = bn * (vn - v_old)                        # [B,h,d]
                    s = s_dec + kn.unsqueeze(-1) * u.unsqueeze(-2)
                    on = scale * torch.einsum('bhd,bhde->bhe', qn, s)
                else:
                    s = (decay * s
                         + scale * kn.unsqueeze(-1) * vn.unsqueeze(-2))  # [B,h,d,d] fp32
                    on = torch.einsum('bhd,bhde->bhe', qn, s)    # [B,h,d] fp32
                outs.append(on.to(x.dtype))
        out = torch.stack(outs, dim=2)                           # [B,h,L,d]
        return self._finalize(out, h, residual)

    def forward_chunkwise(self, x: torch.Tensor, chunk_size: int = 64
                          ) -> torch.Tensor:
        """O(N)-memory chunkwise form: reproduces parallel/recurrent forms exactly."""
        residual = x
        h, q, k, v, B, L = self._project(x)            # [B,h,L,d] bf16
        if self.use_fla:
            out = self._forward_fla(h, q, k, v)
            return self._finalize(out, h, residual)
        if self.retention_mode == "delta":
            out = self._forward_delta_chunkwise(h, q, k, v, chunk_size)
            return self._finalize(out, h, residual)
        scale = 1.0 / math.sqrt(self.head_dim)
        dev, dtype = x.device, x.dtype
        # Keep gamma powers and recurrent state S in fp32 (even under bf16
        # autocast) to prevent numerical drift over long sequences.
        s = torch.zeros(B, self.num_heads, self.head_dim, self.head_dim,
                        device=dev, dtype=torch.float32)
        gated = self.retention_mode == "gated"
        log_g_all = self._log_decay(h) if gated else None        # [B,H,L] fp32
        gamma_f = None if gated else self._gamma.to(dev, torch.float32)
        out_chunks: list[torch.Tensor] = []
        for c0 in range(0, L, chunk_size):
            c1 = min(c0 + chunk_size, L)
            c_len = c1 - c0
            qc = q[:, :, c0:c1]                        # [B,h,C,d]
            kc = k[:, :, c0:c1]
            vc = v[:, :, c0:c1]
            scores = torch.matmul(qc, kc.transpose(-1, -2)) * scale   # [B,h,C,C]
            if gated:
                assert log_g_all is not None
                gc = log_g_all[:, :, c0:c1]                           # [B,H,C] fp32
                d_mask = self._gated_decay_mask(gc, scores.dtype)     # [B,H,C,C]
            else:
                d_mask = self._decay_mask(c_len, dev, scores.dtype)   # [H,C,C]
            o_intra = torch.matmul(scores * d_mask, vc)               # [B,h,C,d]
            if c0 > 0:
                with torch.amp.autocast(device_type=dev.type, enabled=False):
                    if gated:
                        csum_c = gc.cumsum(dim=-1)                    # [B,H,C]
                        wq = csum_c.clamp_max(0.0).exp().unsqueeze(-1)
                    else:
                        assert gamma_f is not None
                        wq = gamma_f.unsqueeze(-1).pow(
                            torch.arange(c_len, device=dev, dtype=torch.float32)
                        ).view(1, self.num_heads, c_len, 1)
                    q_scaled = qc.float() * wq
                    o_rec = torch.matmul(q_scaled, s).to(dtype)       # [B,h,C,d]
                out_chunks.append(o_intra + o_rec)
            else:
                out_chunks.append(o_intra)
            if c1 < L:
                with torch.amp.autocast(device_type=dev.type, enabled=False):
                    if gated:
                        csum_c = gc.cumsum(dim=-1)                    # [B,H,C]
                        g_end = csum_c[:, :, -1:]                     # [B,H,1]
                        w_in = (g_end - csum_c).clamp_max(0.0).exp().unsqueeze(-1)
                        in_chunk = torch.matmul(
                            kc.float().transpose(-1, -2),
                            vc.float() * w_in) * scale
                        s = g_end.clamp_max(0.0).exp().unsqueeze(-1) * s + in_chunk
                    else:
                        assert gamma_f is not None
                        w_in = gamma_f.unsqueeze(-1).pow(
                            torch.arange(c_len, 0, -1, device=dev,
                                         dtype=torch.float32))        # [H,C]
                        in_chunk = torch.matmul(
                            kc.float().transpose(-1, -2),
                            vc.float() * w_in.view(1, self.num_heads, c_len, 1)) * scale
                        s = gamma_f.view(1, self.num_heads, 1, 1).pow(c_len) * s + in_chunk
        out = torch.cat(out_chunks, dim=2)             # [B,h,L,d]
        return self._finalize(out, h, residual)

    def init_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Initial recurrent state ``[B, h, d, d]`` in fp32 (O(1) memory)."""
        return torch.zeros(batch_size, self.num_heads, self.head_dim,
                           self.head_dim, device=device, dtype=torch.float32)

    def step_recurrent(self, x_t: torch.Tensor, state: torch.Tensor | None,
                       pos: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Single incremental O(1) decoding step at position ``pos``."""
        residual = x_t
        h = self.norm(x_t)
        B = h.shape[0]
        q = self.q_proj(h).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
        if self.q_norm_pre is not None:
            q = self.q_norm_pre(q)
            k = self.k_norm_pre(k)
        q = self.rope.forward_step(q, pos).to(q.dtype)
        k = self.rope.forward_step(k, pos).to(k.dtype)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        if self.retention_mode == "delta":
            q, k = self._l2_norm_qk(q, k)
        if state is None:
            state = self.init_state(B, x_t.device)
        scale = 1.0 / math.sqrt(self.head_dim)
        with torch.amp.autocast(device_type=x_t.device.type, enabled=False):
            if self.retention_mode in ("gated", "delta"):
                decay = self._log_decay(h).exp().unsqueeze(-1)   # [B, H, 1, 1] fp32
            else:
                decay = self._gamma.to(x_t.device, torch.float32).view(
                    1, self.num_heads, 1, 1)
            qn = q[:, :, 0, :].float()
            kn = k[:, :, 0, :].float()
            vn = v[:, :, 0, :].float()
            if self.retention_mode == "delta":
                s_dec = decay * state.float()
                v_old = torch.einsum('bhd,bhde->bhe', kn, s_dec)
                beta = self._beta(h)[:, :, 0].unsqueeze(-1)      # [B, H, 1] fp32
                u = beta * (vn - v_old)
                new_state = s_dec + kn.unsqueeze(-1) * u.unsqueeze(-2)
                on = (scale * torch.einsum('bhd,bhde->bhe', qn, new_state)).unsqueeze(2).to(x_t.dtype)
            else:
                new_state = decay * state.float() + scale * kn.unsqueeze(-1) * vn.unsqueeze(-2)
                on = torch.einsum('bhd,bhde->bhe', qn, new_state).unsqueeze(2).to(x_t.dtype)
        return self._finalize(on, h, residual), new_state


class SwiGLUFFN(nn.Module):
    """Bias-free SwiGLU FFN: ``gate``/``up`` (``D -> ffn``) + ``down`` (``ffn -> D``)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.gate = nn.Linear(cfg.hidden_dim, cfg.ffn_dim, bias=False)
        self.up = nn.Linear(cfg.hidden_dim, cfg.ffn_dim, bias=False)
        self.down = nn.Linear(cfg.ffn_dim, cfg.hidden_dim, bias=False)
        self.norm = RMSNorm(cfg.hidden_dim, cfg.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.norm(x)                                # pre-norm
        out = F.silu(self.gate(h)) * self.up(h)
        out = self.down(out)
        return residual + out


class RetNetBlock(nn.Module):
    """RetNet block: Pre-Norm retention (residual) + Pre-Norm SwiGLU FFN (residual)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.retention = RetentionLayer(cfg)
        self.ffn = SwiGLUFFN(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ffn(self.retention(x))

    def forward_chunkwise(self, x: torch.Tensor, chunk_size: int) -> torch.Tensor:
        """Full block in chunkwise form (O(N) retention + FFN)."""
        return self.ffn(self.retention.forward_chunkwise(x, chunk_size))

    def step_recurrent(self, x_t: torch.Tensor, state: torch.Tensor | None,
                       pos: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Incremental O(1) step: recurrent retention + FFN."""
        h, new_state = self.retention.step_recurrent(x_t, state, pos)
        return self.ffn(h), new_state


class RetNetModel(nn.Module):
    """Full byte-level RetNet model: bit projection -> L RetNet blocks -> 256-way byte head.

    ``forward``: ``uint8 [B, L] -> logits [B, L, 256]``.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.gradient_checkpointing = False  # toggled from train.py
        # Chunkwise O(N) retention (see RetentionLayer.forward_chunkwise).
        self.use_chunkwise = cfg.use_chunkwise
        self.chunk_size = cfg.chunk_size
        self.input_proj = self._build_input(cfg)
        self.blocks = nn.ModuleList([RetNetBlock(cfg) for _ in range(cfg.num_layers)])
        self.norm = RMSNorm(cfg.hidden_dim, cfg.eps)     # final pre-norm
        self.head = nn.Linear(cfg.hidden_dim, cfg.vocab_size, bias=False)

    @staticmethod
    def _build_input(cfg: ModelConfig) -> nn.Module:
        """Build the input projection selected by ``cfg.input_layer``.

        - ``"bits"``: :class:`BitLevelProjection` (primary byte-level model).
        - ``"embedding"``: ``nn.Embedding(256, D)`` control arm for bit-vs-embedding
          ablations with identical forward semantics (``uint8 [B, L] -> [B, L, D]``).
        """
        if cfg.input_layer == "embedding":
            return nn.Embedding(cfg.vocab_size, cfg.hidden_dim)
        if cfg.input_layer != "bits":
            raise ValueError(
                f"input_layer must be 'bits' or 'embedding', got {cfg.input_layer!r}")
        return BitLevelProjection(cfg.hidden_dim, cfg.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L] uint8 (raw bytes from corpus.bin)
        h = self.input_proj(x.long() if isinstance(self.input_proj,
                                                   nn.Embedding) else x)
        for block in self.blocks:
            if self.use_chunkwise:
                # O(N) memory: per-chunk scores [B, h, C, C] instead of [B, h, L, L].
                if self.gradient_checkpointing and self.training:
                    h = checkpoint(block.forward_chunkwise, h, self.chunk_size,
                                   use_reentrant=False)
                else:
                    h = block.forward_chunkwise(h, self.chunk_size)
            elif self.gradient_checkpointing and self.training:
                # Recompute block activations during backward at the cost of
                # an extra forward; required for seq_len=16384 in limited VRAM.
                h = checkpoint(block, h, use_reentrant=False)
            else:
                h = block(h)
        h = self.norm(h)
        logits = self.head(h)                            # [B,L,256]
        return logits

    def init_recurrent_states(self, batch_size: int,
                              device: torch.device) -> list[torch.Tensor]:
        """Return initial per-layer recurrent states (list of fp32 tensors)."""
        return [blk.retention.init_state(batch_size, device)
                for blk in self.blocks]

    def step_recurrent(self, byte_t: torch.Tensor,
                       states: list[torch.Tensor] | None,
                       pos: int) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Single autoregressive O(1) step for one byte at position ``pos``.

        Args:
            byte_t: ``[B, 1]`` or ``[B]`` uint8.
            states: list of ``num_layers`` fp32 tensors ``[B, h, d, d]`` (or ``None``).
            pos: absolute byte position.
        Returns:
            ``(logits [B, 1, 256], new_states)``.
        """
        if byte_t.ndim == 1:
            byte_t = byte_t.unsqueeze(1)
        h = self.input_proj(byte_t.long() if isinstance(self.input_proj,
                                                        nn.Embedding) else byte_t)
        if states is None:
            states = self.init_recurrent_states(byte_t.shape[0], byte_t.device)
        new_states: list[torch.Tensor] = []
        for blk, st in zip(self.blocks, states):
            h, nst = blk.step_recurrent(h, st, pos)
            new_states.append(nst)
        return self.head(self.norm(h)), new_states

    @torch.no_grad()
    def generate_bytes(self, prompt_bytes: bytes, max_new_bytes: int = 256,
                       temperature: float = 0.8, top_p: float = 0.9,
                       seed: int | None = None,
                       device: torch.device | None = None) -> bytes:
        """Autoregressive byte-by-byte generation in O(1) memory.

        Uses deterministic greedy decoding when ``temperature <= 0.0``.
        """
        if not prompt_bytes:
            raise ValueError("prompt_bytes cannot be empty")
        was_training = self.training
        self.eval()
        try:
            dev = device or next(self.parameters()).device
            gen = torch.Generator(device=dev)
            if seed is not None:
                gen.manual_seed(seed)
            states = self.init_recurrent_states(1, dev)
            logits = None
            for pos, b in enumerate(prompt_bytes):
                bt = torch.tensor([[b]], dtype=torch.uint8, device=dev)
                logits, states = self.step_recurrent(bt, states, pos)

            out = bytearray(prompt_bytes)
            pos = len(prompt_bytes)
            for _ in range(max_new_bytes):
                assert logits is not None
                l = logits[0, 0].float()
                if temperature <= 0.0:
                    nxt = int(torch.argmax(l).item())
                else:
                    probs = F.softmax(l / temperature, dim=-1)
                    if 0.0 < top_p < 1.0:
                        sorted_p, sorted_idx = torch.sort(probs, descending=True)
                        cum = torch.cumsum(sorted_p, dim=-1)
                        mask = (cum - sorted_p) > top_p
                        sorted_p = sorted_p.masked_fill(mask, 0.0)
                        sorted_p = sorted_p / sorted_p.sum().clamp_min(1e-12)
                        pick = int(torch.multinomial(sorted_p, 1, generator=gen).item())
                        nxt = int(sorted_idx[pick].item())
                    else:
                        nxt = int(torch.multinomial(probs, 1, generator=gen).item())
                out.append(nxt)
                bt = torch.tensor([[nxt]], dtype=torch.uint8, device=dev)
                logits, states = self.step_recurrent(bt, states, pos)
                pos += 1
            return bytes(out)
        finally:
            self.train(was_training)


def gamma_half_lives(cfg: ModelConfig) -> list[float]:
    """Per-head retention half-lives in positions (= bytes).

    ``HL_h = ln(2) / -ln(gamma_h)``. With ``gamma_base=7``: fastest head is
    ~88 bytes (~20 BPE tokens at 4.5 B/tok), while the slowest head barely decays.
    """
    import math as _m
    h_idx = torch.arange(cfg.num_heads, dtype=torch.float32)
    gamma = 1.0 - torch.pow(2.0, -cfg.gamma_base - h_idx / cfg.gamma_ratio)
    return [float(_m.log(2.0) / -_m.log(g)) for g in gamma.tolist()]


def build_model(cfg: ModelConfig | None = None, dtype: torch.dtype | None = None
                ) -> RetNetModel:
    """Build a :class:`RetNetModel` with the given config (defaults to 85M)."""
    cfg = cfg or ModelConfig()
    model = RetNetModel(cfg)
    if dtype is not None:
        model = model.to(dtype)
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_parameters_by_module(model: nn.Module) -> dict[str, int]:
    """Parameter count breakdown by top-level submodule."""
    out: dict[str, int] = {}
    for name, mod in model.named_children():
        out[name] = sum(p.numel() for p in mod.parameters())
    return out
