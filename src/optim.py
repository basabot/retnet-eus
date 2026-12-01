"""Hybrid Muon + AdamW optimizer in pure PyTorch (zero external dependencies).

Muon (Jordan et al., 2024-2025; Moonlight-style RMS scaling) applies Nesterov
momentum orthogonalized via Newton-Schulz iterations to 2D hidden-block
matrices, while delegating input (``input_proj``/``tok_emb``), output
(``head``), and 1D parameters (norms/biases) to standard AdamW.

Direct subclass of :class:`torch.optim.Optimizer`, fully compatible with
``CosineWithWarmup``, ``WSDWithWarmup``, ``save_checkpoint``, and
``load_checkpoint``.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

__all__ = ["newton_schulz_5", "MuonWithAuxAdam", "build_muon_optimizer"]


def newton_schulz_5(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Quintic Newton-Schulz orthogonalization on a 2D matrix ``g``.

    Runs iterations in bf16 on CUDA (fast on Tensor Cores) and fp32 on CPU,
    returning the tensor in its original input dtype.
    """
    if g.ndim != 2:
        raise ValueError(f"newton_schulz_5 expects a 2D tensor, got {g.ndim}D")
    a, b, c = (3.4445, -4.7750, 2.0315)
    orig_dtype = g.dtype
    work_dtype = torch.bfloat16 if g.device.type == "cuda" else torch.float32
    x = g.to(work_dtype)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / (x.norm() + eps)
    for _ in range(steps):
        aa = x @ x.T
        bb = b * aa + c * (aa @ aa)
        x = a * x + bb @ x
    if transposed:
        x = x.T
    return x.to(orig_dtype)


class MuonWithAuxAdam(torch.optim.Optimizer):
    """Unified optimizer: groups with ``use_muon=True`` use Muon; others use AdamW."""

    def __init__(self, param_groups: list[dict]) -> None:
        defaults = dict(
            lr=3e-4,
            weight_decay=0.1,
            use_muon=False,
            momentum=0.95,
            nesterov=True,
            ns_steps=5,
            betas=(0.9, 0.95),
            eps=1e-8,
        )
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            if group.get("use_muon", False):
                momentum = group["momentum"]
                nesterov = group["nesterov"]
                ns_steps = group["ns_steps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p)
                    buf = state["momentum_buffer"]
                    buf.mul_(momentum).add_(g)
                    u = g.add(buf, alpha=momentum) if nesterov else buf
                    ortho = newton_schulz_5(u, steps=ns_steps)
                    # RMS scaling (Moonlight): keeps LR scale compatible with
                    # AdamW without per-layer hyperparameter tuning.
                    scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(ortho, alpha=-lr * scale)
            else:
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    bc1 = 1.0 - beta1 ** state["step"]
                    bc2 = 1.0 - beta2 ** state["step"]
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    step_size = lr / bc1
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(exp_avg, denom, value=-step_size)
        return loss


def build_muon_optimizer(
    model: nn.Module,
    lr: float = 3e-4,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    momentum: float = 0.95,
    ns_steps: int = 5,
    gates_on_adamw: bool = False,
) -> MuonWithAuxAdam:
    """Split weights into 3 groups: Muon (2D hidden), AdamW decay (input/head), and AdamW no-decay (1D).

    ``gates_on_adamw`` (opt-in, A/B only; default keeps the grouping
    unchanged): move the zero-initialized ``[num_heads, hidden_dim]`` gate
    projections ``decay_proj`` / ``beta_proj`` (GLA / Gated DeltaNet) from Muon
    to AdamW. Muon orthogonalizes the update, so every step moves all gate
    logits by a similar amount regardless of the gradient magnitude.
    """
    muon_params: list[nn.Parameter] = []
    adam_decay: list[nn.Parameter] = []
    adam_no_decay: list[nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_io = (
            name.startswith("input_proj.")
            or name.startswith("tok_emb.")
            or name.startswith("head.")
        )
        is_gate = ".decay_proj." in name or ".beta_proj." in name
        if "bias" in name or p.dim() < 2:
            adam_no_decay.append(p)
        elif is_gate and gates_on_adamw:
            # ASSUMPTION: [2D matrices get weight decay like the I/O matrices;
            # for a zero-init gate, decay pulls toward the fixed gamma_h prior]
            adam_decay.append(p)
        elif p.dim() == 2 and not is_io:
            muon_params.append(p)
        else:
            adam_decay.append(p)

    groups: list[dict] = []
    if muon_params:
        groups.append({
            "params": muon_params,
            "lr": lr,
            "weight_decay": weight_decay,
            "use_muon": True,
            "momentum": momentum,
            "nesterov": True,
            "ns_steps": ns_steps,
        })
    if adam_decay:
        groups.append({
            "params": adam_decay,
            "lr": lr,
            "weight_decay": weight_decay,
            "use_muon": False,
            "betas": betas,
            "eps": eps,
        })
    if adam_no_decay:
        groups.append({
            "params": adam_no_decay,
            "lr": lr,
            "weight_decay": 0.0,
            "use_muon": False,
            "betas": betas,
            "eps": eps,
        })
    return MuonWithAuxAdam(groups)
