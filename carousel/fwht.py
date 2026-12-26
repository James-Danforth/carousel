"""Fast Walsh-Hadamard Transform (FWHT) and CyclicLinear primitive.

Implements Section 2.A of SPEC.md:
    y_t = D_{2,t} * H(W @ H(D_{1,t} * x)) + B_t(A_t x)

For power-of-2 dimensions (d = 512 = 2^9), H is the full normalized orthogonal
Walsh-Hadamard transform with zero padding and zero learned parameters.
For non-power-of-2 dimensions (e.g. d_ff = 1920 = 15 * 128), H applies a
block-diagonal normalized Walsh-Hadamard transform of the largest power-of-2
divisor (128), preserving exact orthogonality and zero padding.
"""

from __future__ import annotations

import math
from functools import lru_cache

import torch
import torch.nn as nn
import torch.nn.functional as F


def _largest_pow2_divisor(n: int) -> int:
    """Return the largest power of 2 that divides n."""
    return n & -n


@lru_cache(maxsize=16)
def _build_hadamard_cpu(n: int) -> torch.Tensor:
    """Construct the normalized n x n Sylvester Hadamard matrix (H @ H.T = I)."""
    assert n > 0 and (n & (n - 1)) == 0, f"n must be a power of 2, got {n}"
    h = torch.tensor([[1.0]], dtype=torch.float32)
    size = 1
    while size < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        size *= 2
    return h / math.sqrt(n)


def fwht_butterfly(x: torch.Tensor) -> torch.Tensor:
    """Reference O(d log d) in-place-style butterfly FWHT (normalized).

    Works on any power-of-2 last dimension. Useful for exact numerical verification
    against the fused Hadamard matmul.
    """
    d = x.shape[-1]
    assert d > 0 and (d & (d - 1)) == 0, f"Last dim must be power of 2, got {d}"
    out = x.reshape(-1, d)
    h = 1
    while h < d:
        out = out.reshape(-1, d // (2 * h), 2, h)
        a = out[:, :, 0, :]
        b = out[:, :, 1, :]
        out = torch.stack([a + b, a - b], dim=2).reshape(-1, d)
        h *= 2
    return (out / math.sqrt(d)).reshape_as(x)


class HadamardTransform(nn.Module):
    """Zero-parameter orthogonal Walsh-Hadamard transform using fused matmul.

    Uses a non-persistent buffer (excluded from state_dict and parameter count)
    so PyTorch / Tensor Cores execute H(x) at peak throughput without custom CUDA.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.block_size = _largest_pow2_divisor(dim)
        self.n_blocks = dim // self.block_size
        h_mat = _build_hadamard_cpu(self.block_size)
        self.register_buffer("_h_mat", h_mat, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self._h_mat.to(dtype=x.dtype)
        if self.n_blocks == 1:
            return F.linear(x, h)
        orig_shape = x.shape
        x_blk = x.reshape(*orig_shape[:-1], self.n_blocks, self.block_size)
        y_blk = F.linear(x_blk, h)
        return y_blk.reshape(orig_shape)


class CyclicLinear(nn.Module):
    """Full-matrix cyclic weight transformation around a pinned base weight W.

    y_t = D_{2,t} * H_out(W @ H_in(D_{1,t} * x)) + B_t(A_t x)

    Initialization Guardrails (SPEC Section 4):
        D_{1,t} = 1, D_{2,t} = 1, B_t = 0
    so at step 0, y_t preserves the exact spectral norm and variance of W x.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        t_max: int = 8,
        bridge_rank: int = 16,
        use_bridge: bool = True,
        use_fwht: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.t_max = t_max
        self.bridge_rank = bridge_rank if use_bridge else 0
        self.use_fwht = use_fwht

        # Pinned base weight W (read-only across ticks)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

        # Per-tick diagonal modulators initialized to 1
        self.d1 = nn.Parameter(torch.ones(t_max, in_features))
        self.d2 = nn.Parameter(torch.ones(t_max, out_features))

        if use_fwht:
            self.h_in = HadamardTransform(in_features)
            self.h_out = HadamardTransform(out_features)
        else:
            self.h_in = None
            self.h_out = None

        # Low-rank residual bridge B_t(A_t x), with B_t initialized to 0
        if self.bridge_rank > 0:
            self.bridge_a = nn.Parameter(torch.empty(t_max, self.bridge_rank, in_features))
            self.bridge_b = nn.Parameter(torch.zeros(t_max, out_features, self.bridge_rank))
            nn.init.normal_(self.bridge_a, mean=0.0, std=1.0 / math.sqrt(in_features))
        else:
            self.register_parameter("bridge_a", None)
            self.register_parameter("bridge_b", None)

    def forward(
        self,
        x: torch.Tensor,
        tick: int,
        shared_a_act: torch.Tensor | None = None,
    ) -> torch.Tensor:
        t = tick % self.t_max
        h = x * self.d1[t]
        if self.h_in is not None:
            h = self.h_in(h)
        h = F.linear(h, self.weight)
        if self.h_out is not None:
            h = self.h_out(h)
        y = h * self.d2[t]

        if shared_a_act is not None and self.bridge_b is not None:
            y = y + F.linear(shared_a_act, self.bridge_b[t])
        elif self.bridge_a is not None and self.bridge_b is not None:
            # Associative B_t(A_t x): never materializes a d x d matrix
            z = F.linear(x, self.bridge_a[t])
            y = y + F.linear(z, self.bridge_b[t])
        return y


class CyclicQKVProjection(nn.Module):
    """Q, K, V CyclicLinear projections sharing A_t across Q/K/V per tick.

    Sharing A_t across Q, K, V (with separate B_{q,t}, B_{k,t}, B_{v,t} and
    separate D_{1,t}, D_{2,t}) hits the exact 1.40M Stage Transform budget in SPEC.md
    while giving Q, K, and V full-matrix Hadamard rotation + rank-16 specialization.
    """

    def __init__(
        self,
        d_model: int,
        t_max: int = 8,
        bridge_rank: int = 16,
        use_fwht: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.t_max = t_max
        self.bridge_rank = bridge_rank

        self.q_proj = CyclicLinear(
            d_model, d_model, t_max=t_max, bridge_rank=0, use_bridge=False, use_fwht=use_fwht
        )
        self.k_proj = CyclicLinear(
            d_model, d_model, t_max=t_max, bridge_rank=0, use_bridge=False, use_fwht=use_fwht
        )
        self.v_proj = CyclicLinear(
            d_model, d_model, t_max=t_max, bridge_rank=0, use_bridge=False, use_fwht=use_fwht
        )

        if bridge_rank > 0:
            self.shared_a = nn.Parameter(torch.empty(t_max, bridge_rank, d_model))
            nn.init.normal_(self.shared_a, mean=0.0, std=1.0 / math.sqrt(d_model))
            self.q_proj.bridge_b = nn.Parameter(torch.zeros(t_max, d_model, bridge_rank))
            self.k_proj.bridge_b = nn.Parameter(torch.zeros(t_max, d_model, bridge_rank))
            self.v_proj.bridge_b = nn.Parameter(torch.zeros(t_max, d_model, bridge_rank))
        else:
            self.register_parameter("shared_a", None)

    def forward(self, x: torch.Tensor, tick: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t = tick % self.t_max
        a_act = F.linear(x, self.shared_a[t]) if self.shared_a is not None else None
        q = self.q_proj(x, t, shared_a_act=a_act)
        k = self.k_proj(x, t, shared_a_act=a_act)
        v = self.v_proj(x, t, shared_a_act=a_act)
        return q, k, v
