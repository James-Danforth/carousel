"""Hybrid Muon + AdamW optimizer (SPEC Section 4).

Uses torch.optim.Muon if available in the installed PyTorch build, otherwise uses
a faithful Newton-Schulz orthogonalized Muon implementation on all 2D hidden
weight matrices inside Prelude, Cyclic Core, and Coda, paired with AdamW on
embeddings, RMSNorms, biases, slot routers, stage modulators, and the LM head.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn


def _zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Quintic Newton-Schulz iteration to compute orthogonalized update U @ V^T."""
    assert g.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    x = g.bfloat16() if g.is_cuda else g.float()
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.T
    return x.to(g.dtype)


class MuonFallback(torch.optim.Optimizer):
    """Single-momentum-buffer Muon optimizer with Newton-Schulz orthogonalization."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            nesterov = group["nesterov"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.ndim != 2:
                    raise ValueError(f"Muon expects 2D matrices, got shape {tuple(g.shape)}")

                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(beta).add_(g)
                update = g.add(buf, alpha=beta) if nesterov else buf

                orth = _zeropower_via_newtonschulz5(update, steps=ns_steps)
                # Match RMS update scale across rectangular matrices
                scale = max(1.0, p.shape[0] / p.shape[1]) ** 0.5
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(orth, alpha=-lr * scale)

        return loss


class HybridMuonAdamW:
    """Unified wrapper coordinating Muon (2D hidden matrices) and AdamW (everything else)."""

    def __init__(
        self,
        muon_opt: torch.optim.Optimizer | None,
        adamw_opt: torch.optim.Optimizer,
    ) -> None:
        self.muon_opt = muon_opt
        self.adamw_opt = adamw_opt
        self.optimizers = [o for o in (muon_opt, adamw_opt) if o is not None]

    @property
    def param_groups(self) -> list[dict]:
        groups: list[dict] = []
        for opt in self.optimizers:
            groups.extend(opt.param_groups)
        return groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        for opt in self.optimizers:
            opt.step()

    def set_lr_scale(self, scale: float) -> None:
        for opt in self.optimizers:
            for g in opt.param_groups:
                if "initial_lr" not in g:
                    g["initial_lr"] = g["lr"]
                g["lr"] = g["initial_lr"] * scale

    def state_dict(self) -> dict:
        return {
            "muon": self.muon_opt.state_dict() if self.muon_opt is not None else None,
            "adamw": self.adamw_opt.state_dict(),
        }

    def load_state_dict(self, state_dict: dict) -> None:
        if self.muon_opt is not None and state_dict.get("muon") is not None:
            self.muon_opt.load_state_dict(state_dict["muon"])
        self.adamw_opt.load_state_dict(state_dict["adamw"])


def build_hybrid_optimizer(
    model: nn.Module,
    lr_muon: float = 0.01,
    lr_adamw: float = 3e-4,
    weight_decay: float = 0.01,
    betas: tuple[float, float] = (0.9, 0.95),
) -> HybridMuonAdamW:
    """Partition parameters per SPEC Section 4 into Muon (2D hidden) vs AdamW."""
    muon_params: list[nn.Parameter] = []
    adamw_decay: list[nn.Parameter] = []
    adamw_no_decay: list[nn.Parameter] = []

    adamw_only_prefixes = (
        "tok_emb",
        "memory.",
        "rag_bus.",
    )
    adamw_only_tokens = (
        "norm",
        "bias",
        "d1",
        "d2",
        "bridge_a",
        "bridge_b",
        "shared_a",
        "anchor_alpha",
    )

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_adamw_only = (
            name.startswith(adamw_only_prefixes)
            or any(tok in name for tok in adamw_only_tokens)
            or p.ndim != 2
        )
        if not is_adamw_only:
            muon_params.append(p)
        else:
            if p.ndim >= 2 and not name.startswith("tok_emb"):
                adamw_decay.append(p)
            else:
                adamw_no_decay.append(p)

    muon_opt: torch.optim.Optimizer | None = None
    if muon_params:
        if hasattr(torch.optim, "Muon"):
            muon_opt = torch.optim.Muon(muon_params, lr=lr_muon, weight_decay=weight_decay)
        else:
            muon_opt = MuonFallback(muon_params, lr=lr_muon, weight_decay=weight_decay)

    adamw_groups = []
    if adamw_decay:
        adamw_groups.append({"params": adamw_decay, "lr": lr_adamw, "weight_decay": weight_decay})
    if adamw_no_decay:
        adamw_groups.append({"params": adamw_no_decay, "lr": lr_adamw, "weight_decay": 0.0})

    adamw_opt = torch.optim.AdamW(adamw_groups, lr=lr_adamw, betas=betas)
    for opt in (muon_opt, adamw_opt):
        if opt is not None:
            for g in opt.param_groups:
                g["initial_lr"] = g["lr"]

    return HybridMuonAdamW(muon_opt=muon_opt, adamw_opt=adamw_opt)
