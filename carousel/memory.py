"""Two-Tier Constant Memory (L1 STE + L2 Spillover + Scratchpad) & RAG/Halting Bus.

Implements Sections 2.C and 2.D of SPEC.md:
- L1 Addressable Slot Table: M_K, M_V in R^{K x d} (K=128) + salience/TTL u in R^K
- L2 Spillover Summary: S_K, S_V in R^{M x d} (M=16) via gated delta update on evict
- Latent Scratchpad: P in R^{16 x d} private workspace for Core ticks
- Chunked parallel L1 writes for fast training (chunks of 16-32 tokens)
- FIFO and LRU eviction modes for Phase 1 ablation benchmarks
- Active Multi-Hop RAG & Halting Bus: 3-way action (CONTINUE, FETCH_RAG, HALT_EMIT)
  and 512-d L2-normalized retrieval query vector q_rag.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

ACTION_CONTINUE = 0
ACTION_FETCH_RAG = 1
ACTION_HALT_EMIT = 2


@dataclass
class MemoryState:
    """Fixed-size O(1) working memory state per batch (independent of seq_len N)."""

    l1_k: torch.Tensor       # [B, K, d]
    l1_v: torch.Tensor       # [B, K, d]
    l1_u: torch.Tensor       # [B, K] salience / TTL
    l1_age: torch.Tensor     # [B, K] write/access timestamp for FIFO/LRU
    l2_k: torch.Tensor       # [B, M, d]
    l2_v: torch.Tensor       # [B, M, d]
    scratchpad: torch.Tensor # [B, S, d]
    write_ptr: int = 0       # Ring-buffer pointer for FIFO mode

    def detach(self) -> MemoryState:
        return MemoryState(
            l1_k=self.l1_k.detach(),
            l1_v=self.l1_v.detach(),
            l1_u=self.l1_u.detach(),
            l1_age=self.l1_age.detach(),
            l2_k=self.l2_k.detach(),
            l2_v=self.l2_v.detach(),
            scratchpad=self.scratchpad.detach(),
            write_ptr=self.write_ptr,
        )

    def concat_bank(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return concatenated fixed bank [M_K; S_K; P] and [M_V; S_V; P]."""
        if self.scratchpad.shape[1] > 0:
            bank_k = torch.cat([self.l1_k, self.l2_k, self.scratchpad], dim=1)
            bank_v = torch.cat([self.l1_v, self.l2_v, self.scratchpad], dim=1)
        else:
            bank_k = torch.cat([self.l1_k, self.l2_k], dim=1)
            bank_v = torch.cat([self.l1_v, self.l2_v], dim=1)
        return bank_k, bank_v


@dataclass
class WriteStats:
    """Diagnostics collected during L1/L2 memory ingestion for training losses."""

    gammas: torch.Tensor          # Mean/stacked write gates for L1 sparsity loss
    slot_probs: torch.Tensor      # Average slot selection distribution for entropy loss
    evict_rate: torch.Tensor      # Fraction of writes triggering L2 spillover


class TwoTierSlotMemory(nn.Module):
    """Constant-memory L1 + L2 Spillover + Latent Scratchpad subsystem."""

    def __init__(
        self,
        d_model: int = 512,
        l1_slots: int = 128,
        l2_slots: int = 16,
        scratchpad_slots: int = 16,
        write_chunk_size: int = 16,
        merge_threshold: float = 0.5,
        evict_beta: float = 1.0,
        eviction_policy: str = "learned",
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.l1_slots = l1_slots
        self.l2_slots = l2_slots
        self.scratchpad_slots = scratchpad_slots
        self.write_chunk_size = write_chunk_size
        self.merge_threshold = merge_threshold
        self.eviction_policy = eviction_policy

        # Write key/value projections (512 -> 512 each = 0.52M) + RMSNorm for bounded slot norms
        self.write_k = nn.Linear(d_model, d_model, bias=False)
        self.write_v = nn.Linear(d_model, d_model, bias=False)
        self.write_k_norm = nn.RMSNorm(d_model)
        self.write_v_norm = nn.RMSNorm(d_model)

        # Write gate gamma = sigmoid(w_g^T x) + salience predictor
        self.write_gate = nn.Linear(d_model, 1, bias=True)
        nn.init.constant_(self.write_gate.bias, 0.5)  # Encourage early writes before L1 warmup
        self.salience_proj = nn.Linear(d_model, 1, bias=True)

        # Learned eviction balance beta and L2 delta rate
        self.evict_beta = nn.Parameter(torch.tensor(float(evict_beta)))
        self.l2_delta_gate = nn.Linear(d_model, 1, bias=True)
        nn.init.constant_(self.l2_delta_gate.bias, -1.0)
        self.l2_router = nn.Linear(d_model, l2_slots, bias=False)

        # Learned initial L1 & L2 keys (prevents zero-tie slot collision on chunk 0)
        # + learned L1 slot-order embeddings so the Core can step slot k -> k+1 for verbatim copy
        self.l1_init_k = nn.Parameter(torch.randn(1, l1_slots, d_model) * (1.0 / math.sqrt(d_model)))
        self.l1_pos_emb = nn.Parameter(torch.randn(1, l1_slots, d_model) * 0.02)
        self.l2_init_k = nn.Parameter(torch.randn(1, l2_slots, d_model) * (1.0 / math.sqrt(d_model)))

        # Latent scratchpad initial state & lightweight cross-update
        if scratchpad_slots > 0:
            self.scratchpad_init = nn.Parameter(
                torch.randn(1, scratchpad_slots, d_model) * (1.0 / math.sqrt(d_model))
            )
            # Bottleneck cross-update (~0.13M params)
            self.sp_q = nn.Linear(d_model, 128, bias=False)
            self.sp_k = nn.Linear(d_model, 128, bias=False)
            self.sp_v = nn.Linear(d_model, 128, bias=False)
            self.sp_o = nn.Linear(128, d_model, bias=False)
            self.sp_gate = nn.Linear(d_model, 1, bias=True)
            nn.init.constant_(self.sp_gate.bias, -1.0)
        else:
            self.register_parameter("scratchpad_init", None)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> MemoryState:
        """Allocate O(1) memory banks for a batch with distinct initial L1/L2 keys."""
        l1_k = self.l1_init_k.to(device=device, dtype=dtype).expand(batch_size, -1, -1).clone()
        l1_v = torch.zeros(batch_size, self.l1_slots, self.d_model, device=device, dtype=dtype)
        l1_u = torch.zeros(batch_size, self.l1_slots, device=device, dtype=dtype)
        l1_age = torch.zeros(batch_size, self.l1_slots, device=device, dtype=dtype)
        l2_k = self.l2_init_k.to(device=device, dtype=dtype).expand(batch_size, -1, -1).clone()
        l2_v = torch.zeros(batch_size, self.l2_slots, self.d_model, device=device, dtype=dtype)
        if self.scratchpad_slots > 0:
            sp = self.scratchpad_init.to(device=device, dtype=dtype).expand(batch_size, -1, -1).clone()
        else:
            sp = torch.zeros(batch_size, 0, self.d_model, device=device, dtype=dtype)
        return MemoryState(
            l1_k=l1_k,
            l1_v=l1_v,
            l1_u=l1_u,
            l1_age=l1_age,
            l2_k=l2_k,
            l2_v=l2_v,
            scratchpad=sp,
            write_ptr=0,
        )

    def _fold_into_l2(
        self,
        l2_k: torch.Tensor,
        l2_v: torch.Tensor,
        evicted_k: torch.Tensor,
        evicted_v: torch.Tensor,
        evict_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fold evicted L1 entries [B, S_e, d] into L2 [B, M, d] via gated delta update."""
        # Routing weights [B, S_e, M]
        route_logits = self.l2_router(evicted_k)
        route_w = F.softmax(route_logits, dim=-1)  # [B, S_e, M]
        delta_gate = torch.sigmoid(self.l2_delta_gate(evicted_k))  # [B, S_e, 1]
        eff_w = route_w * (delta_gate * evict_weight.unsqueeze(-1))  # [B, S_e, M]

        # Aggregate weighted sum per L2 slot: [B, M, d]
        w_sum = eff_w.sum(dim=1, keepdim=False).clamp(max=1.0).unsqueeze(-1)  # [B, M, 1]
        denom = eff_w.sum(dim=1).unsqueeze(-1).clamp(min=1e-6)  # [B, M, 1]
        agg_k = torch.bmm(eff_w.transpose(1, 2), evicted_k) / denom
        agg_v = torch.bmm(eff_w.transpose(1, 2), evicted_v) / denom

        new_l2_k = l2_k + w_sum * (agg_k - l2_k)
        new_l2_v = l2_v + w_sum * (agg_v - l2_v)
        return new_l2_k, new_l2_v

    def read_bank(self, state: MemoryState) -> tuple[torch.Tensor, torch.Tensor]:
        """Return concatenated fixed bank [M_K + pos; S_K; P] and [M_V; S_V; P]."""
        l1_k_pos = state.l1_k + self.l1_pos_emb.to(device=state.l1_k.device, dtype=state.l1_k.dtype)
        if state.scratchpad.shape[1] > 0:
            bank_k = torch.cat([l1_k_pos, state.l2_k, state.scratchpad], dim=1)
            bank_v = torch.cat([state.l1_v, state.l2_v, state.scratchpad], dim=1)
        else:
            bank_k = torch.cat([l1_k_pos, state.l2_k], dim=1)
            bank_v = torch.cat([state.l1_v, state.l2_v], dim=1)
        return bank_k, bank_v

    def ingest_chunk(
        self,
        x_chunk: torch.Tensor,
        state: MemoryState,
        step_offset: int = 0,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[MemoryState, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Ingest a chunk of C tokens [B, C, d] into L1/L2 in parallel.

        Returns:
            updated MemoryState, gamma [B, C], mean_slot_probs [B, K], evict_rate scalar
        """
        bsz, clen, d = x_chunk.shape
        scale = 1.0 / math.sqrt(d)

        k_in = self.write_k_norm(self.write_k(x_chunk))  # [B, C, d]
        v_in = self.write_v_norm(self.write_v(x_chunk))  # [B, C, d]

        if self.eviction_policy == "fifo":
            # Deterministic ring-buffer write, no learned gating
            gamma = torch.ones(bsz, clen, 1, device=x_chunk.device, dtype=x_chunk.dtype)
            slot_idx = (torch.arange(clen, device=x_chunk.device) + state.write_ptr) % self.l1_slots
            hard = F.one_hot(slot_idx, num_classes=self.l1_slots).to(dtype=x_chunk.dtype)
            hard = hard.unsqueeze(0).expand(bsz, -1, -1)  # [B, C, K]
            sel = hard
            soft = hard
            c_sim = torch.bmm(k_in, state.l1_k.transpose(1, 2)) * scale
            salience_in = torch.ones(bsz, clen, device=x_chunk.device, dtype=x_chunk.dtype)
            new_ptr = (state.write_ptr + clen) % self.l1_slots
        elif self.eviction_policy == "lru":
            # Evict the C least-recently-used slots
            gamma = torch.ones(bsz, clen, 1, device=x_chunk.device, dtype=x_chunk.dtype)
            k_pick = min(clen, self.l1_slots)
            _, lru_idx = torch.topk(-state.l1_age, k=k_pick, dim=-1)  # [B, k_pick]
            if k_pick < clen:
                pad_idx = lru_idx[:, : clen - k_pick]
                lru_idx = torch.cat([lru_idx, pad_idx], dim=-1)
            hard = F.one_hot(lru_idx, num_classes=self.l1_slots).to(dtype=x_chunk.dtype)
            sel = hard
            soft = hard
            c_sim = torch.bmm(k_in, state.l1_k.transpose(1, 2)) * scale
            salience_in = torch.ones(bsz, clen, device=x_chunk.device, dtype=x_chunk.dtype)
            new_ptr = state.write_ptr
        else:
            # Learned STE eviction (SPEC Section 2.C)
            gamma = torch.sigmoid(self.write_gate(x_chunk))  # [B, C, 1]
            salience_in = F.softplus(self.salience_proj(x_chunk).squeeze(-1))  # [B, C]

            # Bounded cosine content-match score c_i in [-4, 4] (prevents norm-driven slot collapse)
            k_in_unit = F.normalize(k_in.float(), p=2, dim=-1)
            l1_k_unit = F.normalize(state.l1_k.float(), p=2, dim=-1)
            c_sim = (torch.bmm(k_in_unit, l1_k_unit.transpose(1, 2)) * 4.0).to(dtype=x_chunk.dtype)  # [B, C, K]
            # Eviction score e_i = -u_i (bounded via tanh so salience never overwhelms routing)
            e_score = -torch.tanh(state.l1_u).unsqueeze(1)  # [B, 1, K]
            scores = c_sim + self.evict_beta * e_score  # [B, C, K]

            # Spread tokens in the same chunk across distinct empty slots when free slots exist
            # so consecutive tokens don't collide and blur into a single slot.
            empty_mask = (state.l1_u <= 1e-4)  # [B, K]
            pos_slots = (torch.arange(clen, device=x_chunk.device) + step_offset) % self.l1_slots
            pos_onehot = F.one_hot(pos_slots, num_classes=self.l1_slots).to(dtype=x_chunk.dtype)  # [C, K]
            scores = scores + 6.0 * pos_onehot.unsqueeze(0) * empty_mask.unsqueeze(1).to(dtype=x_chunk.dtype)

            soft = F.softmax(scores, dim=-1)  # [B, C, K]
            top_idx = scores.argmax(dim=-1)   # [B, C]
            hard = F.one_hot(top_idx, num_classes=self.l1_slots).to(dtype=x_chunk.dtype)
            # Straight-Through Estimator: hard forward, soft backward
            sel = hard - soft.detach() + soft  # [B, C, K]
            new_ptr = state.write_ptr

        # Zero out write gate on padding tokens so PAD never overwrites real L1 slots
        if valid_mask is not None:
            vm = valid_mask.to(dtype=x_chunk.dtype).unsqueeze(-1)  # [B, C, 1]
            gamma = gamma * vm
            hard = hard * vm

        # Weight each token's write by its write gate gamma: [B, C, K]
        w_ck = sel * gamma  # [B, C, K]
        # Total write mass hitting each slot k: [B, K]
        slot_mass = w_ck.sum(dim=1)  # [B, K]
        # Hard mask of slots touched in this chunk (untouched slots stay mathematically unchanged)
        touched = (hard.sum(dim=1) > 0).to(dtype=x_chunk.dtype)  # [B, K]
        eff_gate = slot_mass.clamp(max=1.0) * touched  # [B, K]

        # Normalize per-slot incoming k, v across tokens that selected the same slot
        denom = slot_mass.unsqueeze(-1).clamp(min=1e-6)  # [B, K, 1]
        write_k_slot = torch.bmm(w_ck.transpose(1, 2), k_in) / denom  # [B, K, d]
        write_v_slot = torch.bmm(w_ck.transpose(1, 2), v_in) / denom  # [B, K, d]

        # Spillover on Evict: check if selected slot is occupied and c_{j*} < tau_merge
        c_max_slot = (c_sim * hard).sum(dim=1) / hard.sum(dim=1).clamp(min=1.0)  # [B, K]
        occupied = (state.l1_u > 1e-4).to(dtype=x_chunk.dtype)
        evict_mask = touched * occupied * (c_max_slot < self.merge_threshold).to(dtype=x_chunk.dtype)
        evict_weight = evict_mask * eff_gate  # [B, K]

        # Always compute L2 delta unconditionally (no data-dependent Python branch -> zero torch.compile graph breaks)
        if self.l2_slots > 0:
            new_l2_k, new_l2_v = self._fold_into_l2(
                state.l2_k, state.l2_v, state.l1_k, state.l1_v, evict_weight
            )
        else:
            new_l2_k, new_l2_v = state.l2_k, state.l2_v

        # Commit writes to L1:
        # - Untouched slots (touched == 0) remain mathematically untouched (zero blurring).
        # - Empty slots (occupied == 0) take clean write_k_slot directly without mixing l1_init_k noise.
        # - Occupied slots blend/overwrite by eff_gate.
        g_v = eff_gate.unsqueeze(-1)  # [B, K, 1]
        empty_write = touched * (1.0 - occupied)  # [B, K]
        g_k = (empty_write + occupied * eff_gate).clamp(max=1.0).unsqueeze(-1)  # [B, K, 1]
        new_l1_k = state.l1_k * (1.0 - g_k) + write_k_slot * g_k
        new_l1_v = state.l1_v * (1.0 - g_v) + write_v_slot * g_v

        # Update salience u_i (slight decay on untouched, add salience on written)
        write_sal = (w_ck * salience_in.unsqueeze(-1)).sum(dim=1)  # [B, K]
        new_l1_u = state.l1_u * (1.0 - 0.01 * (1.0 - touched)) + write_sal

        # Update age timestamp for LRU/FIFO
        chunk_time = float(step_offset + clen)
        new_l1_age = state.l1_age * (1.0 - touched) + chunk_time * touched

        new_state = MemoryState(
            l1_k=new_l1_k,
            l1_v=new_l1_v,
            l1_u=new_l1_u,
            l1_age=new_l1_age,
            l2_k=new_l2_k,
            l2_v=new_l2_v,
            scratchpad=state.scratchpad,
            write_ptr=new_ptr,
        )
        mean_slot_probs = soft.mean(dim=1)  # [B, K]
        evict_rate = evict_mask.mean()
        return new_state, gamma.squeeze(-1), mean_slot_probs, evict_rate

    def ingest_sequence(
        self,
        h: torch.Tensor,
        state: MemoryState | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[MemoryState, WriteStats]:
        """Ingest a full sequence [B, N, d] in parallel chunks of write_chunk_size."""
        bsz, seq_len, _ = h.shape
        if state is None:
            state = self.init_state(bsz, h.device, h.dtype)

        gammas = []
        slot_probs_list = []
        evict_rates = []
        cs = self.write_chunk_size
        for start in range(0, seq_len, cs):
            chunk = h[:, start : start + cs, :]
            cmask = valid_mask[:, start : start + cs] if valid_mask is not None else None
            state, g, sp, er = self.ingest_chunk(chunk, state, step_offset=start, valid_mask=cmask)
            gammas.append(g)
            slot_probs_list.append(sp)
            evict_rates.append(er)

        stats = WriteStats(
            gammas=torch.cat(gammas, dim=1),  # [B, N]
            slot_probs=torch.stack(slot_probs_list, dim=1).mean(dim=1),  # [B, K]
            evict_rate=torch.stack(evict_rates).mean(),
        )
        return state, stats

    def build_causal_bank_mask(
        self,
        state: MemoryState,
        seq_len: int,
        allow_l2: bool = True,
        allow_scratchpad: bool = True,
    ) -> torch.Tensor:
        """Return bool mask [B, 1, N, bank_len] enforcing strict causality on L1 slots.

        Token at position i may only read L1 slot k if slot k was written by a chunk
        that ended at or before position i (`l1_age <= i`) and is occupied.
        """
        bsz = state.l1_age.shape[0]
        device = state.l1_age.device
        pos = torch.arange(seq_len, device=device, dtype=state.l1_age.dtype).view(1, seq_len, 1)  # [1, N, 1]
        occupied = (state.l1_u > 1e-4).unsqueeze(1)  # [B, 1, K]
        l1_ok = occupied & (state.l1_age.unsqueeze(1) <= pos)  # [B, N, K]

        l2_ok = torch.full((bsz, seq_len, self.l2_slots), allow_l2, dtype=torch.bool, device=device)
        if self.scratchpad_slots > 0:
            sp_ok = torch.full((bsz, seq_len, self.scratchpad_slots), allow_scratchpad, dtype=torch.bool, device=device)
            mask = torch.cat([l1_ok, l2_ok, sp_ok], dim=-1)
        else:
            mask = torch.cat([l1_ok, l2_ok], dim=-1)
        return mask.unsqueeze(1)  # [B, 1, N, bank_len]

    def update_scratchpad(
        self,
        scratchpad: torch.Tensor,
        core_state: torch.Tensor,
        key_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Update the 16-slot private scratchpad P from core hidden state [B, N, d].

        If `key_mask` [B, N] (bool) is provided, only True positions (e.g. prompt tokens)
        contribute to the scratchpad so future answer tokens can never leak.
        """
        if self.scratchpad_slots == 0:
            return scratchpad
        q = self.sp_q(scratchpad)   # [B, S, 128]
        k = self.sp_k(core_state)   # [B, N, 128]
        v = self.sp_v(core_state)   # [B, N, 128]
        if key_mask is not None:
            # Ensure every batch row has at least one valid position to avoid all-inf softmax
            safe_mask = key_mask.clone()
            empty_rows = ~safe_mask.any(dim=1)
            if empty_rows.any():
                safe_mask[empty_rows, 0] = True
            attn_mask = safe_mask.unsqueeze(1).expand(-1, self.scratchpad_slots, -1)  # [B, S, N]
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        else:
            attn = F.scaled_dot_product_attention(q, k, v)  # [B, S, 128]
        delta = self.sp_o(attn)     # [B, S, d]
        gate = torch.sigmoid(self.sp_gate(scratchpad))
        return scratchpad + gate * delta


class HaltingRAGBus(nn.Module):
    """Active Multi-Hop RAG & Halting controller (SPEC Section 2.D).

    Reads the pooled scratchpad state at the end of every cycle tick t and emits:
    - action_logits: [B, 3] over (CONTINUE, FETCH_RAG, HALT_EMIT)
    - rag_query: [B, 512] L2-normalized retrieval vector q_rag
    """

    def __init__(self, d_model: int = 512) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(d_model)
        self.action_head = nn.Linear(d_model, 3, bias=True)
        self.rag_query_head = nn.Linear(d_model, d_model, bias=False)

    def forward(self, scratchpad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pooled = self.norm(scratchpad.mean(dim=1))  # [B, d]
        action_logits = self.action_head(pooled)    # [B, 3]
        rag_query = F.normalize(self.rag_query_head(pooled), p=2, dim=-1)  # [B, d]
        return action_logits, rag_query
