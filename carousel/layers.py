"""Core Transformer layers for Carousel-25M and Dense baselines.

Includes:
- RMSNorm & Rotary Positional Embeddings (RoPE)
- SwiGLU MLP (standard and CyclicLinear variants)
- Sliding-window causal attention (Prelude W=64, Core local W=32 + O(1) memory bank)
- PreludeBlock, CyclicCoreBlock, CodaBlock, and DenseTransformerBlock
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from carousel.fwht import CyclicLinear, CyclicQKVProjection


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        norm = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * norm).to(x.dtype) * self.weight


class RotaryEmbedding(nn.Module):
    """Cached Rotary Positional Embedding (RoPE)."""

    def __init__(self, head_dim: int, max_seq_len: int = 8192, theta: float = 10000.0) -> None:
        super().__init__()
        self.head_dim = head_dim
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.cos_cached.shape[0]:
            self._build_cache(seq_len)
        cos = self.cos_cached[:seq_len].to(device=device, dtype=dtype)
        sin = self.sin_cached[:seq_len].to(device=device, dtype=dtype)
        return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to tensor x of shape [B, H, N, d_h]."""
    # cos, sin: [N, d_h] -> [1, 1, N, d_h]
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    x1, x2 = x.chunk(2, dim=-1)
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos + rotated * sin


_MASK_CACHE: dict[tuple[int, int, int, str], torch.Tensor] = {}


def _make_sliding_causal_mask(
    seq_len: int,
    window: int,
    bank_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Cached boolean mask [1, 1, N, bank_len + N] where True means 'attend'.

    Every token can attend to all `bank_len` memory slots (L1 + L2 + scratchpad)
    plus the causal local sliding window of width `window`.
    """
    key = (seq_len, window, bank_len, str(device))
    cached = _MASK_CACHE.get(key)
    if cached is not None:
        return cached
    pos = torch.arange(seq_len, device=device)
    diff = pos.unsqueeze(1) - pos.unsqueeze(0)  # [N, N]
    local_mask = (diff >= 0) & (diff < window)
    if bank_len > 0:
        bank_mask = torch.ones(seq_len, bank_len, dtype=torch.bool, device=device)
        full_mask = torch.cat([bank_mask, local_mask], dim=1)
    else:
        full_mask = local_mask
    mask = full_mask.unsqueeze(0).unsqueeze(0)
    if len(_MASK_CACHE) < 64:
        _MASK_CACHE[key] = mask
    return mask


class SwiGLU(nn.Module):
    """Standard SwiGLU feed-forward block."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class CyclicSwiGLU(nn.Module):
    """Cyclic-weight SwiGLU using Hadamard-rotated diagonal modulation per tick."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        t_max: int = 8,
        use_fwht: bool = True,
    ) -> None:
        super().__init__()
        self.gate_proj = CyclicLinear(
            d_model, d_ff, t_max=t_max, bridge_rank=0, use_bridge=False, use_fwht=use_fwht
        )
        self.up_proj = CyclicLinear(
            d_model, d_ff, t_max=t_max, bridge_rank=0, use_bridge=False, use_fwht=use_fwht
        )
        self.down_proj = CyclicLinear(
            d_ff, d_model, t_max=t_max, bridge_rank=0, use_bridge=False, use_fwht=use_fwht
        )

    def forward(self, x: torch.Tensor, tick: int) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x, tick)) * self.up_proj(x, tick), tick)


class PreludeBlock(nn.Module):
    """Prelude block: local syntax parsing with sliding window W=64 and SwiGLU d_ff=1920."""

    def __init__(
        self,
        d_model: int = 512,
        n_heads: int = 8,
        d_ff: int = 1920,
        window: int = 64,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.window = window

        self.norm1 = RMSNorm(d_model, eps=rms_norm_eps)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model, eps=rms_norm_eps)
        self.mlp = SwiGLU(d_model, d_ff)

    def forward(self, x: torch.Tensor, rope: RotaryEmbedding) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        cos, sin = rope(seq_len, x.device, x.dtype)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if seq_len <= self.window:
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            mask = _make_sliding_causal_mask(seq_len, self.window, bank_len=0, device=x.device)
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        x = x + self.o_proj(attn_out)
        x = x + self.mlp(self.norm2(x))
        return x


def _attend_bank_and_local(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    local_window: int,
    bank_k: torch.Tensor | None = None,
    bank_v: torch.Tensor | None = None,
    bank_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unified O(N * (M + W)) attention over content-addressable O(1) memory bank + RoPE local window.

    Uses unrotated q_raw against bank_k (position-invariant content addressing so
    RoPE phase rotation never corrupts L1/L2/Scratchpad lookups as N grows) and
    RoPE-rotated q_rot, k_rot over an unfolded causal local window of width W
    (never materializing an O(N^2) attention matrix!).
    """
    bsz, n_heads, seq_len, d_head = q_raw.shape
    q_rot = apply_rope(q_raw, cos, sin)
    k_rot = apply_rope(k_raw, cos, sin)

    if bank_k is None or bank_v is None or bank_k.shape[1] == 0:
        if seq_len <= local_window:
            return F.scaled_dot_product_attention(q_rot, k_rot, v, is_causal=True)
        mask = _make_sliding_causal_mask(seq_len, local_window, bank_len=0, device=q_raw.device)
        return F.scaled_dot_product_attention(q_rot, k_rot, v, attn_mask=mask)

    bank_len = bank_k.shape[1]
    bk = bank_k.view(bsz, bank_len, n_heads, d_head).transpose(1, 2)  # [B, H, M, d_h]
    bv = bank_v.view(bsz, bank_len, n_heads, d_head).transpose(1, 2)  # [B, H, M, d_h]

    scale = 1.0 / math.sqrt(d_head)
    # 1. Content-addressable logits to O(1) memory bank: [B, H, N, M]
    bank_logits = torch.matmul(q_raw, bk.transpose(-2, -1)) * scale
    if bank_mask is not None:
        bank_logits = bank_logits.masked_fill(~bank_mask, float("-inf"))

    # 2. O(N * W) causal local sliding-window logits via zero-copy unfold (no [N, N] matrix!)
    w = min(local_window, seq_len)
    k_pad = F.pad(k_rot, (0, 0, w - 1, 0))  # [B, H, N + w - 1, d_h]
    v_pad = F.pad(v, (0, 0, w - 1, 0))      # [B, H, N + w - 1, d_h]
    # unfold -> [B, H, N, d_h, w] -> transpose to [B, H, N, w, d_h]
    k_win = k_pad.unfold(2, w, 1).transpose(-2, -1)
    v_win = v_pad.unfold(2, w, 1).transpose(-2, -1)

    local_logits = torch.einsum("bhnd,bhnwd->bhnw", q_rot, k_win) * scale  # [B, H, N, w]

    # Mask out left-padded positions for the first (w - 1) tokens
    if w > 1:
        pos = torch.arange(seq_len, device=q_raw.device).unsqueeze(1)  # [N, 1]
        win_idx = torch.arange(w, device=q_raw.device).unsqueeze(0)    # [1, w]
        # Offset in padded tensor is (pos + win_idx); valid iff >= (w - 1)
        valid_win = (pos + win_idx) >= (w - 1)  # [N, w]
        local_logits = local_logits.masked_fill(~valid_win.view(1, 1, seq_len, w), float("-inf"))

    # 3. Unified softmax over [M bank slots ; w local tokens] -> [B, H, N, M + w]
    all_logits = torch.cat([bank_logits, local_logits], dim=-1)
    all_w = F.softmax(all_logits.float(), dim=-1).to(v.dtype)

    w_bank = all_w[..., :bank_len]  # [B, H, N, M]
    w_local = all_w[..., bank_len:] # [B, H, N, w]

    out_bank = torch.matmul(w_bank, bv)  # [B, H, N, d_h]
    out_local = torch.einsum("bhnw,bhnwd->bhnd", w_local, v_win)  # [B, H, N, d_h]
    return out_bank + out_local


class CyclicCoreBlock(nn.Module):
    """Single block inside the 3-block Cyclic Core.

    Attends over the concatenated O(1) memory bank [L1; L2; Scratchpad] plus
    a local causal sliding window of W=32 tokens. Every projection is wrapped
    in the tick-conditioned FWHT + diagonal + rank-16 bridge transform.
    """

    def __init__(
        self,
        d_model: int = 512,
        n_heads: int = 8,
        d_ff: int = 1920,
        local_window: int = 32,
        t_max: int = 8,
        bridge_rank: int = 16,
        use_fwht: bool = True,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.local_window = local_window

        self.norm1 = RMSNorm(d_model, eps=rms_norm_eps)
        self.qkv = CyclicQKVProjection(
            d_model=d_model, t_max=t_max, bridge_rank=bridge_rank, use_fwht=use_fwht
        )
        self.o_proj = CyclicLinear(
            d_model,
            d_model,
            t_max=t_max,
            bridge_rank=bridge_rank,
            use_bridge=(bridge_rank > 0),
            use_fwht=use_fwht,
        )
        self.norm2 = RMSNorm(d_model, eps=rms_norm_eps)
        self.mlp = CyclicSwiGLU(d_model, d_ff, t_max=t_max, use_fwht=use_fwht)

    def forward(
        self,
        x: torch.Tensor,
        tick: int,
        rope: RotaryEmbedding,
        bank_k: torch.Tensor | None = None,
        bank_v: torch.Tensor | None = None,
        bank_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h, tick)
        q = q.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        cos, sin = rope(seq_len, x.device, x.dtype)
        attn_out = _attend_bank_and_local(
            q_raw=q,
            k_raw=k,
            v=v,
            cos=cos,
            sin=sin,
            local_window=self.local_window,
            bank_k=bank_k,
            bank_v=bank_v,
            bank_mask=bank_mask,
        )

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        x = x + self.o_proj(attn_out, tick)
        x = x + self.mlp(self.norm2(x), tick)
        return x


class CodaBlock(nn.Module):
    """Coda readout block (d=512, 8 heads, SwiGLU d_ff=1024).

    Reads from the final recurrent state + scratchpad + L1/L2 memory bank before
    projecting to output logits via the tied LM head.
    """

    def __init__(
        self,
        d_model: int = 512,
        n_heads: int = 8,
        d_ff: int = 1024,
        local_window: int = 32,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.local_window = local_window

        self.norm1 = RMSNorm(d_model, eps=rms_norm_eps)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model, eps=rms_norm_eps)
        self.mlp = SwiGLU(d_model, d_ff)
        self.final_norm = RMSNorm(d_model, eps=rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        bank_k: torch.Tensor | None = None,
        bank_v: torch.Tensor | None = None,
        bank_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        cos, sin = rope(seq_len, x.device, x.dtype)
        attn_out = _attend_bank_and_local(
            q_raw=q,
            k_raw=k,
            v=v,
            cos=cos,
            sin=sin,
            local_window=self.local_window,
            bank_k=bank_k,
            bank_v=bank_v,
            bank_mask=bank_mask,
        )

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        x = x + self.o_proj(attn_out)
        x = x + self.mlp(self.norm2(x))
        return self.final_norm(x)


class DenseTransformerBlock(nn.Module):
    """Standard pre-norm causal Transformer block for Phase 0 & Phase 1 baselines."""

    def __init__(
        self,
        d_model: int = 512,
        n_heads: int = 8,
        d_ff: int = 1536,
        local_window: int | None = None,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.local_window = local_window

        self.norm1 = RMSNorm(d_model, eps=rms_norm_eps)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model, eps=rms_norm_eps)
        self.mlp = SwiGLU(d_model, d_ff)

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        bank_k: torch.Tensor | None = None,
        bank_v: torch.Tensor | None = None,
        bank_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        cos, sin = rope(seq_len, x.device, x.dtype)
        if bank_k is not None and bank_v is not None and bank_k.shape[1] > 0:
            attn_out = _attend_bank_and_local(
                q_raw=q,
                k_raw=k,
                v=v,
                cos=cos,
                sin=sin,
                local_window=self.local_window or 32,
                bank_k=bank_k,
                bank_v=bank_v,
                bank_mask=bank_mask,
            )
        else:
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        x = x + self.o_proj(attn_out)
        x = x + self.mlp(self.norm2(x))
        return x
