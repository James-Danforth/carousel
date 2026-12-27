"""Carousel-25M architecture and Phase 0/1 Dense Transformer baselines."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from carousel.config import CarouselConfig, DenseBaselineConfig
from carousel.layers import (
    CodaBlock,
    CyclicCoreBlock,
    DenseTransformerBlock,
    PreludeBlock,
    RMSNorm,
    RotaryEmbedding,
)
from carousel.memory import HaltingRAGBus, MemoryState, TwoTierSlotMemory, WriteStats


@dataclass
class CarouselOutput:
    """Structured output from a Carousel-25M forward pass."""

    logits: torch.Tensor                               # [B, N, V] final tick logits
    tick_logits: list[torch.Tensor] = field(default_factory=list)  # intermediate logits for self-distill
    action_logits: list[torch.Tensor] = field(default_factory=list)  # [B, 3] per tick
    rag_queries: list[torch.Tensor] = field(default_factory=list)    # [B, d] per tick
    memory_state: MemoryState | None = None
    write_stats: WriteStats | None = None
    ticks_executed: int = 0


class CyclicCore(nn.Module):
    """3-block Cyclic Core with Input Anchor Injection and Scratchpad/RAG Bus."""

    def __init__(self, config: CarouselConfig) -> None:
        super().__init__()
        self.config = config
        self.blocks = nn.ModuleList(
            [
                CyclicCoreBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    d_ff=config.core_d_ff,
                    local_window=config.core_local_window,
                    t_max=config.t_max,
                    bridge_rank=config.bridge_rank,
                    use_fwht=config.use_fwht,
                    rms_norm_eps=config.rms_norm_eps,
                )
                for _ in range(config.n_core_blocks)
            ]
        )
        # Input Anchor Injection (SPEC Section 2.B): alpha_t initialized to 0.5
        self.anchor_alpha = nn.Parameter(
            torch.full((config.t_max, config.d_model), config.anchor_init)
        )
        self.anchor_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)

    def step(
        self,
        s: torch.Tensor,
        h_in: torch.Tensor,
        tick: int,
        rope: RotaryEmbedding,
        memory: TwoTierSlotMemory | None = None,
        mem_state: MemoryState | None = None,
        rag_bus: HaltingRAGBus | None = None,
        bank_mask: torch.Tensor | None = None,
        scratchpad_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, MemoryState | None, torch.Tensor | None, torch.Tensor | None]:
        """Execute one carousel tick t across the 3 shared core blocks."""
        t = tick % self.config.t_max
        # Input Anchor Injection (Anti-Drift)
        s = self.anchor_norm(s + self.anchor_alpha[t] * h_in)

        bank_k, bank_v = (
            memory.read_bank(mem_state)
            if (memory is not None and mem_state is not None)
            else (mem_state.concat_bank() if mem_state is not None else (None, None))
        )

        for block in self.blocks:
            s = block(s, tick=t, rope=rope, bank_k=bank_k, bank_v=bank_v, bank_mask=bank_mask)

        # Update private latent scratchpad
        if memory is not None and mem_state is not None and memory.scratchpad_slots > 0:
            new_sp = memory.update_scratchpad(mem_state.scratchpad, s, key_mask=scratchpad_mask)
            mem_state = MemoryState(
                l1_k=mem_state.l1_k,
                l1_v=mem_state.l1_v,
                l1_u=mem_state.l1_u,
                l1_age=mem_state.l1_age,
                l2_k=mem_state.l2_k,
                l2_v=mem_state.l2_v,
                scratchpad=new_sp,
                write_ptr=mem_state.write_ptr,
            )

        action_logits, rag_query = (None, None)
        if rag_bus is not None and mem_state is not None and mem_state.scratchpad.shape[1] > 0:
            action_logits, rag_query = rag_bus(mem_state.scratchpad)
        elif rag_bus is not None:
            action_logits, rag_query = rag_bus(s)

        return s, mem_state, action_logits, rag_query


class Carousel25M(nn.Module):
    """Carousel-25M: Prelude -> Cyclic Core (T ticks) -> Coda with O(1) Slot Memory."""

    def __init__(self, config: CarouselConfig) -> None:
        super().__init__()
        self.config = config

        # Tied Embeddings + LM Head (V=8192, d=512 -> 4.19M)
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        self.rope = RotaryEmbedding(
            head_dim=config.d_head,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )

        # Prelude (1 block, 4.00M)
        self.prelude = PreludeBlock(
            d_model=config.d_model,
            n_heads=config.n_heads,
            d_ff=config.prelude_d_ff,
            window=config.prelude_window,
            rms_norm_eps=config.rms_norm_eps,
        )

        # Two-Tier Constant Memory & Scratchpad + Halting/RAG Bus (~1.00M)
        if config.use_slot_memory:
            self.memory = TwoTierSlotMemory(
                d_model=config.d_model,
                l1_slots=config.l1_slots,
                l2_slots=config.l2_slots,
                scratchpad_slots=config.scratchpad_slots,
                write_chunk_size=config.write_chunk_size,
                merge_threshold=config.merge_threshold,
                evict_beta=config.evict_beta,
                eviction_policy=config.eviction_policy,
            )
        else:
            self.memory = None

        self.rag_bus = HaltingRAGBus(config.d_model) if config.enable_rag_bus else None

        # Cyclic Core (3 blocks, 12.00M base + ~1.46M stage transforms)
        self.core = CyclicCore(config)

        # Coda (1 readout block, 2.62M)
        self.coda = CodaBlock(
            d_model=config.d_model,
            n_heads=config.n_heads,
            d_ff=config.coda_d_ff,
            local_window=config.core_local_window,
            rms_norm_eps=config.rms_norm_eps,
        )

        self._init_weights()

    def _init_weights(self) -> None:
        """Apply clean Transformer init while preserving SPEC initialization guardrails."""
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None and "write_gate" not in name and "delta_gate" not in name and "sp_gate" not in name:
                    nn.init.zeros_(module.bias)
        # Re-enforce CyclicLinear base weight scale
        for module in self.modules():
            if hasattr(module, "d1") and hasattr(module, "d2") and hasattr(module, "weight"):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def encode_prelude(
        self,
        input_ids: torch.Tensor,
        mem_state: MemoryState | None = None,
        memory_write_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, MemoryState | None, WriteStats | None]:
        """Run Prelude and ingest non-pad token representations into L1/L2 memory."""
        x = self.tok_emb(input_ids)
        h_in = self.prelude(x, self.rope)
        write_stats = None
        if self.memory is not None:
            valid_mask = input_ids != 0  # PAD_ID == 0 never overwrites L1 slots
            if memory_write_mask is not None:
                valid_mask = valid_mask & memory_write_mask
            mem_state, write_stats = self.memory.ingest_sequence(h_in, state=mem_state, valid_mask=valid_mask)
        return h_in, mem_state, write_stats

    def ingest_rag_tokens(
        self,
        rag_input_ids: torch.Tensor,
        mem_state: MemoryState,
    ) -> tuple[MemoryState, WriteStats]:
        """Ingest retrieved RAG chunks through Prelude into existing L1/L2 slots."""
        assert self.memory is not None, "Slot memory must be enabled for RAG ingestion"
        x = self.tok_emb(rag_input_ids)
        h_rag = self.prelude(x, self.rope)
        valid_mask = rag_input_ids != 0
        return self.memory.ingest_sequence(h_rag, state=mem_state, valid_mask=valid_mask)

    def readout(
        self,
        s: torch.Tensor,
        mem_state: MemoryState | None = None,
        bank_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run Coda readout block and project via tied LM head."""
        bank_k, bank_v = (
            self.memory.read_bank(mem_state)
            if (self.memory is not None and mem_state is not None)
            else (mem_state.concat_bank() if mem_state is not None else (None, None))
        )
        h_out = self.coda(s, self.rope, bank_k=bank_k, bank_v=bank_v, bank_mask=bank_mask)
        return F.linear(h_out, self.tok_emb.weight)

    def forward(
        self,
        input_ids: torch.Tensor,
        num_ticks: int = 4,
        mem_state: MemoryState | None = None,
        return_intermediate_logits: bool = False,
        use_tbptt: bool = True,
        memory_write_mask: torch.Tensor | None = None,
        causal_bank: bool = True,
        grad_checkpoint: bool = False,
    ) -> CarouselOutput:
        """Full forward pass: Prelude -> T core ticks -> Coda readout.

        Strict Causality:
        - When `memory_write_mask` [B, N] (e.g. prompt-only mask) is provided, only
          prompt tokens write to L1/L2 and update the scratchpad—zero future leakage.
        - When `causal_bank=True`, every token i can only read L1 slots committed
          strictly at or before position i (`l1_age <= i`).
        """
        h_in, mem_state, write_stats = self.encode_prelude(
            input_ids, mem_state=mem_state, memory_write_mask=memory_write_mask
        )
        s = h_in

        bank_mask = None
        if self.memory is not None and mem_state is not None and causal_bank:
            has_prompt_mask = memory_write_mask is not None
            bank_mask = self.memory.build_causal_bank_mask(
                mem_state,
                seq_len=input_ids.shape[1],
                allow_l2=has_prompt_mask,
                allow_scratchpad=has_prompt_mask,
            )

        tick_logits: list[torch.Tensor] = []
        action_logits_list: list[torch.Tensor] = []
        rag_queries_list: list[torch.Tensor] = []

        detach_at = num_ticks - self.config.tbptt_steps if (self.training and use_tbptt) else -1

        for t in range(num_ticks):
            if detach_at > 0 and t == detach_at:
                s = s.detach()
                if mem_state is not None:
                    mem_state = mem_state.detach()

            if grad_checkpoint and self.training and torch.is_grad_enabled():
                # Checkpoint the 3 core blocks per tick to cut activation VRAM ~3x on long seq_len
                bank_k, bank_v = (
                    self.memory.read_bank(mem_state)
                    if (self.memory is not None and mem_state is not None)
                    else (mem_state.concat_bank() if mem_state is not None else (None, None))
                )
                tick_idx = t % self.config.t_max

                def _run_core_blocks(s_in, h_anchor, bk, bv, _tick=tick_idx):
                    s_cur = self.core.anchor_norm(s_in + self.core.anchor_alpha[_tick] * h_anchor)
                    for blk in self.core.blocks:
                        s_cur = blk(s_cur, tick=_tick, rope=self.rope, bank_k=bk, bank_v=bv, bank_mask=bank_mask)
                    return s_cur

                s = torch.utils.checkpoint.checkpoint(_run_core_blocks, s, h_in, bank_k, bank_v, use_reentrant=False)
                if self.memory is not None and mem_state is not None and self.memory.scratchpad_slots > 0:
                    new_sp = self.memory.update_scratchpad(mem_state.scratchpad, s, key_mask=memory_write_mask)
                    mem_state = MemoryState(
                        l1_k=mem_state.l1_k, l1_v=mem_state.l1_v, l1_u=mem_state.l1_u, l1_age=mem_state.l1_age,
                        l2_k=mem_state.l2_k, l2_v=mem_state.l2_v, scratchpad=new_sp, write_ptr=mem_state.write_ptr,
                    )
                a_logits, r_query = (None, None)
                if self.rag_bus is not None and mem_state is not None and mem_state.scratchpad.shape[1] > 0:
                    a_logits, r_query = self.rag_bus(mem_state.scratchpad)
                elif self.rag_bus is not None:
                    a_logits, r_query = self.rag_bus(s)
            else:
                s, mem_state, a_logits, r_query = self.core.step(
                    s=s,
                    h_in=h_in,
                    tick=t,
                    rope=self.rope,
                    memory=self.memory,
                    mem_state=mem_state,
                    rag_bus=self.rag_bus,
                    bank_mask=bank_mask,
                    scratchpad_mask=memory_write_mask,
                )
            if a_logits is not None:
                action_logits_list.append(a_logits)
            if r_query is not None:
                rag_queries_list.append(r_query)

            if return_intermediate_logits and t < num_ticks - 1:
                if detach_at <= 0 or t >= detach_at:
                    tick_logits.append(F.linear(self.coda.final_norm(s), self.tok_emb.weight))

        final_logits = self.readout(s, mem_state, bank_mask=bank_mask)
        return CarouselOutput(
            logits=final_logits,
            tick_logits=tick_logits,
            action_logits=action_logits_list,
            rag_queries=rag_queries_list,
            memory_state=mem_state,
            write_stats=write_stats,
            ticks_executed=num_ticks,
        )

    def parameter_breakdown(self) -> dict[str, int]:
        """Exact stored parameter count per subsystem (matches SPEC Section 1 table)."""
        emb = sum(p.numel() for p in self.tok_emb.parameters())
        prelude = sum(p.numel() for p in self.prelude.parameters())
        coda = sum(p.numel() for p in self.coda.parameters())

        core_base = 0
        stage_transform = 0
        for name, p in self.core.named_parameters():
            if any(k in name for k in ("d1", "d2", "bridge_a", "bridge_b", "shared_a", "anchor_alpha", "anchor_norm")):
                stage_transform += p.numel()
            else:
                core_base += p.numel()

        slot_mem = sum(p.numel() for p in self.memory.parameters()) if self.memory is not None else 0
        rag_bus = sum(p.numel() for p in self.rag_bus.parameters()) if self.rag_bus is not None else 0

        total = sum(p.numel() for p in self.parameters())
        return {
            "embeddings_tied": emb,
            "prelude": prelude,
            "cyclic_core_base": core_base,
            "stage_transform_conditioner": stage_transform,
            "slot_memory_and_rag_bus": slot_mem + rag_bus,
            "coda": coda,
            "total": total,
        }


class DenseTransformerBaseline(nn.Module):
    """Phase 0 (plain 6-layer 25M dense) & Phase 1 (+ Two-Tier Slot Memory) baseline."""

    def __init__(self, config: DenseBaselineConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        self.rope = RotaryEmbedding(
            head_dim=config.d_head,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )

        if config.use_slot_memory:
            self.memory = TwoTierSlotMemory(
                d_model=config.d_model,
                l1_slots=config.l1_slots,
                l2_slots=config.l2_slots,
                scratchpad_slots=config.scratchpad_slots,
                write_chunk_size=config.write_chunk_size,
                eviction_policy=config.eviction_policy,
            )
            local_win = config.local_window
        else:
            self.memory = None
            local_win = None

        self.blocks = nn.ModuleList(
            [
                DenseTransformerBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    d_ff=config.d_ff,
                    local_window=local_win,
                    rms_norm_eps=config.rms_norm_eps,
                )
                for _ in range(config.n_layers)
            ]
        )
        self.final_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self._init_weights()

    def _init_weights(self) -> None:
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None and "write_gate" not in name and "delta_gate" not in name:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        mem_state: MemoryState | None = None,
    ) -> CarouselOutput:
        x = self.tok_emb(input_ids)
        write_stats = None
        bank_k, bank_v = None, None

        if self.memory is not None:
            # First block acts as local encoder before L1 ingestion
            x = self.blocks[0](x, self.rope)
            valid_mask = input_ids != 0
            mem_state, write_stats = self.memory.ingest_sequence(x, state=mem_state, valid_mask=valid_mask)
            bank_k, bank_v = self.memory.read_bank(mem_state)
            bank_mask = self.memory.build_causal_bank_mask(
                mem_state, seq_len=input_ids.shape[1], allow_l2=True, allow_scratchpad=False
            )
            for block in self.blocks[1:]:
                x = block(x, self.rope, bank_k=bank_k, bank_v=bank_v, bank_mask=bank_mask)
        else:
            for block in self.blocks:
                x = block(x, self.rope)

        logits = F.linear(self.final_norm(x), self.tok_emb.weight)
        return CarouselOutput(
            logits=logits,
            memory_state=mem_state,
            write_stats=write_stats,
            ticks_executed=1,
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
