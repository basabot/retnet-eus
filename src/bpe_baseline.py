"""RETNET-EUS — BPE Transformer baseline (matched non-embedding parameters).

Scientific fairness design:
  - Primary comparison matches **non-embedding** parameters against RetNet 85M
    (RetNet backbone = 84,963,072; BPE Transformer D=768, L=12, h=12, ffn=2048
    = 84,953,856 — difference < 0.011%).
  - Tied input/output embeddings (weight tying: ``head.weight = tok_emb.weight``).
  - Same base architecture as RetNet except for the sequence mixer: Pre-Norm
    RMSNorm (fp32), 1D RoPE (fp32), bias-free SwiGLU FFN, and causal SDPA.
  - Exact comparable metric: **bits/byte (bpb)** = (NLL_nats / ln 2) / actual
    UTF-8 bytes covered by predicted tokens, evaluated on the same stratified
    ``corpus_dev.bin`` with the same weights from ``split_stats.json``.
"""
from __future__ import annotations

import json
import math
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset

from src.dataloader import _rand01
from src.model import RMSNorm, RotaryEmbedding, SwiGLUFFN

__all__ = [
    "BPETransformerConfig",
    "CausalSelfAttention",
    "TransformerBlock",
    "BPETransformerModel",
    "build_bpe_model",
    "count_non_embedding_parameters",
    "decode_utf8_clean",
    "BPETokenDataset",
    "StratifiedBPEDevEvaluator",
]


@dataclass
class BPETransformerConfig:
    """Configuration for the BPE Transformer baseline (~84.95M non-embedding)."""
    vocab_size: int = 32000
    hidden_dim: int = 768
    num_layers: int = 12
    num_heads: int = 12
    ffn_dim: int = 2048          # 84,953,856 non-emb (RetNet: 84,963,072)
    max_seq_len: int = 4096      # ~20 KB at 4.92 B/tok (equiv. to 16 KB byte)
    rope_base: float = 10000.0
    eps: float = 1e-6
    tie_weights: bool = True


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with Pre-Norm RMSNorm, fp32 RoPE, and SDPA."""

    def __init__(self, cfg: BPETransformerConfig) -> None:
        super().__init__()
        self.hidden_dim = cfg.hidden_dim
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.hidden_dim // cfg.num_heads
        if self.head_dim * self.num_heads != self.hidden_dim:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.norm = RMSNorm(cfg.hidden_dim, cfg.eps)
        self.q_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False)
        self.wo = nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, cfg.max_seq_len, cfg.rope_base)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.norm(x)
        B, L, D = h.shape
        q = self.q_proj(h).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        q = self.rope(q, L).to(q.dtype)
        k = self.rope(k, L).to(k.dtype)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        return residual + self.wo(out)


class TransformerBlock(nn.Module):
    """Standard Pre-Norm block: causal self-attention + SwiGLU FFN."""

    def __init__(self, cfg: BPETransformerConfig) -> None:
        super().__init__()
        self.attn = CausalSelfAttention(cfg)
        self.ffn = SwiGLUFFN(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ffn(self.attn(x))


class BPETransformerModel(nn.Module):
    """Causal Transformer baseline over BPE tokens (weight tying enabled by default)."""

    def __init__(self, cfg: BPETransformerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.gradient_checkpointing = False
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.hidden_dim)
        self.blocks = nn.ModuleList(
            [TransformerBlock(cfg) for _ in range(cfg.num_layers)])
        self.norm = RMSNorm(cfg.hidden_dim, cfg.eps)
        self.head = nn.Linear(cfg.hidden_dim, cfg.vocab_size, bias=False)
        self._init_weights()
        if cfg.tie_weights:
            self.head.weight = self.tok_emb.weight

    def _init_weights(self) -> None:
        """GPT-2/Llama-style initialization to avoid exploding logits under weight tying."""
        resid_std = 0.02 / math.sqrt(2.0 * max(1, self.cfg.num_layers))
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
        for blk in self.blocks:
            nn.init.normal_(blk.attn.wo.weight, mean=0.0, std=resid_std)
            nn.init.normal_(blk.ffn.down.weight, mean=0.0, std=resid_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L] long (BPE token IDs) -> logits [B, L, vocab_size]
        h = self.tok_emb(x)
        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                h = checkpoint(block, h, use_reentrant=False)
            else:
                h = block(h)
        return self.head(self.norm(h))


def build_bpe_model(cfg: BPETransformerConfig | None = None,
                    dtype: torch.dtype | None = None) -> BPETransformerModel:
    cfg = cfg or BPETransformerConfig()
    model = BPETransformerModel(cfg)
    if dtype is not None:
        model = model.to(dtype)
    return model


def count_non_embedding_parameters(model: nn.Module) -> int:
    """Count backbone parameters excluding input and output layers.

    Works on both :class:`BPETransformerModel` and :class:`src.model.RetNetModel`
    (excludes ``tok_emb``, ``input_proj``, and ``head``; deduplicates unique
    parameters by ``data_ptr`` to respect weight tying).
    """
    excluded = set()
    for attr in ("tok_emb", "input_proj", "head"):
        mod = getattr(model, attr, None)
        if mod is not None:
            for p in mod.parameters():
                excluded.add(p.data_ptr())
    seen: set[int] = set()
    total = 0
    for p in model.parameters():
        ptr = p.data_ptr()
        if ptr in excluded or ptr in seen:
            continue
        seen.add(ptr)
        total += p.numel()
    return total


def decode_utf8_clean(raw: bytes) -> tuple[str, int]:
    """Trim partial UTF-8 bytes at slice boundaries and return ``(text, n_bytes)``.

    Guarantees ``text.encode('utf-8')`` matches the trimmed slice byte-for-byte
    (required for an exact ``bits/byte`` denominator).
    """
    start = 0
    n = len(raw)
    # Skip leading UTF-8 continuation bytes (10xxxxxx)
    while start < n and (raw[start] & 0xC0) == 0x80:
        start += 1
    end = n
    # Trim any truncated UTF-8 sequence at the end
    while end > start:
        try:
            text = raw[start:end].decode("utf-8")
            return text, end - start
        except UnicodeDecodeError:
            end -= 1
    return "", 0


class BPETokenDataset(Dataset):
    """Streaming BPE token dataset over memmapped ``corpus_train.bin``.

    Deterministically samples random byte windows via ``_rand01`` and tokenizes
    on the fly with the BPE tokenizer without duplicating the corpus on disk.
    """

    def __init__(self, corpus_path: str | Path, tokenizer_path: str | Path,
                 seq_len: int, seed: int = 0, samples_per_epoch: int | None = None,
                 bytes_per_token_est: float = 5.5, index_offset: int = 0) -> None:
        from tokenizers import Tokenizer

        self.corpus_path = Path(corpus_path)
        if not self.corpus_path.exists():
            raise FileNotFoundError(f"corpus does not exist: {self.corpus_path}")
        self.tokenizer_path = Path(tokenizer_path)
        if not self.tokenizer_path.exists():
            raise FileNotFoundError(f"tokenizer does not exist: {self.tokenizer_path}")

        self._tok = Tokenizer.from_file(str(self.tokenizer_path))
        self._mm = np.memmap(self.corpus_path, dtype=np.uint8, mode="r")
        self.n = int(self._mm.size)
        self.seq_len = int(seq_len)
        self.seed = int(seed)
        self.index_offset = int(index_offset)
        # Generous byte margin to ensure >= seq_len + 1 tokens
        self._byte_window = min(
            self.n, max(self.seq_len * 2, int((self.seq_len + 16) * bytes_per_token_est)))
        self._max_start = max(0, self.n - self._byte_window)
        approx_tokens = max(1, int(self.n / 4.92))
        self._n_samples = (samples_per_epoch if samples_per_epoch is not None
                           else max(1, approx_tokens // self.seq_len))

    def __len__(self) -> int:
        return self._n_samples

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        idx = i + self.index_offset
        s = int(_rand01(self.seed, idx, salt=0) * (self._max_start + 1))
        raw = bytes(self._mm[s:s + self._byte_window])
        text, _ = decode_utf8_clean(raw)
        ids = self._tok.encode(text, add_special_tokens=False).ids
        # Expand window if tokenization produced fewer tokens (e.g. highly compressible text)
        span = self._byte_window
        while len(ids) < self.seq_len + 1 and s + span < self.n:
            span = min(self.n - s, span * 2)
            text, _ = decode_utf8_clean(bytes(self._mm[s:s + span]))
            ids = self._tok.encode(text, add_special_tokens=False).ids
        if len(ids) < self.seq_len + 1:
            # Tiny synthetic corpus fallback: tile circularly
            if not ids:
                ids = [0]
            rep = (self.seq_len + 1) // len(ids) + 1
            ids = (ids * rep)[:self.seq_len + 1]
        seq = ids[:self.seq_len + 1]
        x = torch.tensor(seq[:-1], dtype=torch.long)
        y = torch.tensor(seq[1:], dtype=torch.long)
        return x, y


class StratifiedBPEDevEvaluator:
    """Stratified dev evaluator in exact bits/byte for BPE models.

    Uses the exact same per-stratum spans, seed, and weights as
    :class:`src.evalstrat.StratifiedDevEvaluator`. For each clean byte window
    ``text``, computes:

        bpb = (sum_t NLL_nats(t) / ln(2)) / predicted_bytes

    where ``predicted_bytes`` is the exact UTF-8 byte length decoded from
    ``ids[1:]`` (i.e., all bytes actually predicted).
    """

    def __init__(self, dev_bin: str | Path, manifest_dev: str | Path,
                 tokenizer_path: str | Path,
                 weights: dict[str, float] | None = None,
                 byte_window: int = 16384, max_seq_len: int = 4096,
                 windows_per_estratum: int = 16,
                 seed: int = 20260828) -> None:
        from tokenizers import Tokenizer

        self.dev_bin = Path(dev_bin)
        self.byte_window = int(byte_window)
        self.max_seq_len = int(max_seq_len)
        self.n_win = int(windows_per_estratum)
        self.seed = int(seed)
        self._tok = Tokenizer.from_file(str(tokenizer_path))

        docs: list[tuple[int, int, str]] = []
        with open(manifest_dev, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                b = int(r.get("bytes", 0))
                if b <= 0:
                    continue
                docs.append((int(r.get("offset", 0)), b,
                             str(r.get("estrato", "?"))))
        if not docs:
            raise ValueError(f"empty dev manifest: {manifest_dev}")

        self.spans: dict[str, list[tuple[int, int]]] = {}
        for off, b, est in docs:
            ss = self.spans.setdefault(est, [])
            if ss and ss[-1][1] == off:
                ss[-1] = (ss[-1][0], off + b)
            else:
                ss.append((off, off + b))
        self.weights = weights or {e: 1.0 / len(self.spans) for e in self.spans}
        self._mm = np.memmap(self.dev_bin, dtype=np.uint8, mode="r")

    def _window_bytes(self, rng: np.random.Generator, est: str) -> bytes | None:
        valid = [(s, e - self.byte_window) for s, e in self.spans[est]
                 if e - s > self.byte_window]
        if not valid:
            return None
        lens = np.array([b - a + 1 for a, b in valid], dtype=np.float64)
        i = int(rng.choice(len(valid), p=lens / lens.sum()))
        a, b = valid[i]
        s = a + int(rng.integers(0, b - a + 1))
        return bytes(self._mm[s:s + self.byte_window])

    @torch.no_grad()
    def evaluate(self, model: nn.Module, device=None,
                 autocast_dtype: torch.dtype | None = None) -> dict:
        was_training = model.training
        model.eval()
        try:
            if device is None:
                try:
                    device = next(model.parameters()).device
                except StopIteration:
                    device = torch.device("cpu")
            per: dict[str, dict] = {}
            for est in sorted(self.spans):
                est_salt = zlib.crc32(est.encode("utf-8")) & 0x7FFFFFFF
                rng = np.random.default_rng(self.seed + est_salt)
                total_nll_nats = 0.0
                total_bytes = 0
                total_tokens = 0
                got = 0
                attempts = 0
                while got < self.n_win and attempts < 4 * self.n_win:
                    attempts += 1
                    raw = self._window_bytes(rng, est)
                    if raw is None:
                        continue
                    text, _ = decode_utf8_clean(raw)
                    ids = self._tok.encode(text, add_special_tokens=False).ids
                    if len(ids) < 2:
                        continue
                    ids = ids[:self.max_seq_len + 1]
                    pred_bytes = len(self._tok.decode(ids[1:]).encode("utf-8"))
                    if pred_bytes <= 0:
                        continue
                    x = torch.tensor(ids[:-1], dtype=torch.long,
                                     device=device).unsqueeze(0)
                    y = torch.tensor(ids[1:], dtype=torch.long, device=device)
                    ctx = (torch.autocast(
                        device_type=("cuda" if device.type == "cuda" else "cpu"),
                        dtype=autocast_dtype)
                        if autocast_dtype is not None else torch.no_grad())
                    with ctx:
                        logits = model(x)
                        nll = F.cross_entropy(
                            logits[0].float(), y, reduction="sum").item()
                    total_nll_nats += nll
                    total_bytes += pred_bytes
                    total_tokens += len(ids) - 1
                    got += 1
                if total_bytes <= 0:
                    continue
                loss_per_byte = total_nll_nats / total_bytes
                bpb = loss_per_byte / math.log(2.0)
                per[est] = {
                    "loss_nats_per_byte": loss_per_byte,
                    "loss_nats_per_token": total_nll_nats / max(1, total_tokens),
                    "bpb": bpb,
                    "bytes_per_token": total_bytes / max(1, total_tokens),
                    "ventanas": got,
                }
            agg = sum(self.weights.get(e, 0.0) * d["bpb"] for e, d in per.items())
            return {"por_estrato": per, "bpb_agregado": agg, "pesos": self.weights}
        finally:
            model.train(was_training)
