"""Configuration dataclasses for Carousel-25M and phased ablation baselines."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CarouselConfig:
    """Architecture configuration matching SPEC.md (~25.21M parameters)."""

    # Vocabulary & embedding
    vocab_size: int = 8192
    d_model: int = 512  # 2^9 for native zero-padding FWHT
    n_heads: int = 8    # d_head = 64

    # Prelude (1 block)
    prelude_d_ff: int = 1920
    prelude_window: int = 64

    # Cyclic Core (3 blocks)
    n_core_blocks: int = 3
    core_d_ff: int = 1920
    core_local_window: int = 32
    t_max: int = 8
    t_train_min: int = 2
    t_train_max: int = 6
    tbptt_steps: int = 4  # Truncated BPTT max backprop cycles for 4 GB VRAM

    # Stage Transform & Conditioner
    bridge_rank: int = 16
    use_fwht: bool = True
    anchor_init: float = 0.5

    # Two-Tier Constant Memory & Scratchpad
    l1_slots: int = 128   # K = 128
    l2_slots: int = 16    # M = 16
    scratchpad_slots: int = 16
    write_chunk_size: int = 32  # Chunked L1 writes during training (SPEC: 16-32)
    merge_threshold: float = 0.5
    evict_beta: float = 1.0
    eviction_policy: str = "learned"  # "learned" (STE), "fifo", or "lru"
    use_slot_memory: bool = True

    # Coda (1 readout block)
    coda_d_ff: int = 1024

    # RoPE & regularization
    rope_theta: float = 10000.0
    max_seq_len: int = 8192
    rms_norm_eps: float = 1e-6
    dropout: float = 0.0

    # Active RAG & halting
    enable_rag_bus: bool = True
    halt_entropy_threshold: float = 0.15  # Inference early-exit guard

    @property
    def d_head(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads

    @property
    def total_memory_slots(self) -> int:
        return self.l1_slots + self.l2_slots + self.scratchpad_slots


@dataclass
class DenseBaselineConfig:
    """Phase 0 / Phase 1 / iso-FLOP dense Transformer baseline configuration."""

    vocab_size: int = 8192
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 6        # 6 layers @ d=512, d_ff=1920 -> ~28M (or d_ff=1536 -> ~25.2M)
    d_ff: int = 1536         # Tuned so 6-layer dense baseline is ~25.2M params
    rope_theta: float = 10000.0
    max_seq_len: int = 8192
    rms_norm_eps: float = 1e-6
    dropout: float = 0.0

    # Optional Phase 1 ablation: attach Two-Tier Slot Memory to the dense baseline
    use_slot_memory: bool = False
    l1_slots: int = 128
    l2_slots: int = 16
    scratchpad_slots: int = 0
    local_window: int = 32
    write_chunk_size: int = 16
    eviction_policy: str = "learned"  # "learned", "fifo", or "lru"

    @property
    def d_head(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads
