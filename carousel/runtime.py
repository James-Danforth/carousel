"""Global Cyclic Carousel Runtime (SPEC Section 3).

Preserves 100% shared-weight GEMM batching across concurrent requests by cycling
a global clock t = 0 -> 1 -> ... -> T_max - 1 -> 0. Requests at stage t share
the exact same (D_{1,t}, D_{2,t}, A_t, B_t) stage transform in a single batched
forward step, then partition into HALT_EMIT, FETCH_RAG, or CONTINUE.

Includes entropy-drop early-exit guard against overthinking at high T.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import torch
import torch.nn.functional as F

from carousel.memory import ACTION_CONTINUE, ACTION_FETCH_RAG, ACTION_HALT_EMIT, MemoryState
from carousel.model import Carousel25M


@dataclass
class CarouselRequest:
    """Per-request state riding the global cyclic carousel."""

    request_id: int
    input_ids: torch.Tensor              # [1, N]
    state: torch.Tensor                  # [1, N, d]
    h_in: torch.Tensor                   # [1, N, d]
    memory: MemoryState | None
    ticks_done: int = 0
    rag_hops: int = 0
    max_ticks: int = 8
    max_rag_hops: int = 2
    output_logits: torch.Tensor | None = None
    last_entropy: float | None = None
    retrieved_docs: list[str] = field(default_factory=list)


class CarouselRuntime:
    """Global clock runtime executing batched stage-t GEMMs across requests."""

    def __init__(
        self,
        model: Carousel25M,
        rag_lookup_fn: Callable[[torch.Tensor], list[tuple[str, torch.Tensor]]] | None = None,
        entropy_early_exit: float | None = None,
    ) -> None:
        self.model = model
        self.t_max = model.config.t_max
        self.rag_lookup_fn = rag_lookup_fn
        self.entropy_early_exit = (
            entropy_early_exit
            if entropy_early_exit is not None
            else model.config.halt_entropy_threshold
        )
        self.active_queues: list[list[CarouselRequest]] = [[] for _ in range(self.t_max)]
        self.completed: dict[int, CarouselRequest] = {}
        self.global_clock: int = 0

    @torch.no_grad()
    def enqueue(
        self,
        request_id: int,
        input_ids: torch.Tensor,
        max_ticks: int | None = None,
        max_rag_hops: int = 2,
    ) -> None:
        """Run Prelude + initial L1 ingestion and board the request at tick 0."""
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        h_in, mem_state, _ = self.model.encode_prelude(input_ids)
        req = CarouselRequest(
            request_id=request_id,
            input_ids=input_ids,
            state=h_in,
            h_in=h_in,
            memory=mem_state,
            ticks_done=0,
            max_ticks=max_ticks or self.t_max,
            max_rag_hops=max_rag_hops,
        )
        self.active_queues[0].append(req)

    def has_pending(self) -> bool:
        return any(len(q) > 0 for q in self.active_queues)

    def _collate_requests(self, reqs: list[CarouselRequest]) -> tuple[torch.Tensor, torch.Tensor, MemoryState | None]:
        """Pad states to max sequence length in the stage-t batch for a single GEMM."""
        max_n = max(r.state.shape[1] for r in reqs)
        d = reqs[0].state.shape[2]
        device = reqs[0].state.device
        dtype = reqs[0].state.dtype
        bsz = len(reqs)

        s_batch = torch.zeros(bsz, max_n, d, device=device, dtype=dtype)
        h_batch = torch.zeros(bsz, max_n, d, device=device, dtype=dtype)
        for i, r in enumerate(reqs):
            n = r.state.shape[1]
            s_batch[i, :n] = r.state[0]
            h_batch[i, :n] = r.h_in[0]

        if reqs[0].memory is None:
            return s_batch, h_batch, None

        mem_batch = MemoryState(
            l1_k=torch.cat([r.memory.l1_k for r in reqs], dim=0),
            l1_v=torch.cat([r.memory.l1_v for r in reqs], dim=0),
            l1_u=torch.cat([r.memory.l1_u for r in reqs], dim=0),
            l1_age=torch.cat([r.memory.l1_age for r in reqs], dim=0),
            l2_k=torch.cat([r.memory.l2_k for r in reqs], dim=0),
            l2_v=torch.cat([r.memory.l2_v for r in reqs], dim=0),
            scratchpad=torch.cat([r.memory.scratchpad for r in reqs], dim=0),
        )
        return s_batch, h_batch, mem_batch

    @staticmethod
    def _slice_memory(mem: MemoryState | None, idx: int) -> MemoryState | None:
        if mem is None:
            return None
        return MemoryState(
            l1_k=mem.l1_k[idx : idx + 1],
            l1_v=mem.l1_v[idx : idx + 1],
            l1_u=mem.l1_u[idx : idx + 1],
            l1_age=mem.l1_age[idx : idx + 1],
            l2_k=mem.l2_k[idx : idx + 1],
            l2_v=mem.l2_v[idx : idx + 1],
            scratchpad=mem.scratchpad[idx : idx + 1],
        )

    @torch.no_grad()
    def carousel_tick(self, t: int | None = None) -> int:
        """Execute one global clock tick t across all requests currently at stage t."""
        if t is None:
            t = self.global_clock % self.t_max
        reqs = self.active_queues[t]
        self.active_queues[t] = []
        if not reqs:
            self.global_clock += 1
            return 0

        s_batch, h_batch, mem_batch = self._collate_requests(reqs)

        # Single batched GEMM across all users at stage t
        s_next, mem_next, action_logits, rag_queries = self.model.core.step(
            s=s_batch,
            h_in=h_batch,
            tick=t,
            rope=self.model.rope,
            memory=self.model.memory,
            mem_state=mem_batch,
            rag_bus=self.model.rag_bus,
        )

        # Partition each request by action + entropy early-exit guard
        for i, req in enumerate(reqs):
            n = req.state.shape[1]
            req.state = s_next[i : i + 1, :n]
            req.memory = self._slice_memory(mem_next, i)
            req.ticks_done += 1

            # Decide action
            if req.ticks_done >= req.max_ticks:
                act = ACTION_HALT_EMIT
            elif action_logits is not None:
                act = int(action_logits[i].argmax().item())
                if act == ACTION_FETCH_RAG and (self.rag_lookup_fn is None or req.rag_hops >= req.max_rag_hops):
                    act = ACTION_CONTINUE
            else:
                act = ACTION_CONTINUE

            # Entropy-drop early exit guard (SPEC Known Risks: Overthinking at High T)
            if act == ACTION_CONTINUE and req.ticks_done >= 2 and self.entropy_early_exit > 0:
                logits_i = self.model.readout(req.state, req.memory)
                probs = F.softmax(logits_i[:, -1, :].float(), dim=-1)
                ent = float(-(probs * probs.clamp(min=1e-9).log()).sum().item())
                req.last_entropy = ent
                if ent < self.entropy_early_exit:
                    req.output_logits = logits_i
                    act = ACTION_HALT_EMIT

            if act == ACTION_HALT_EMIT:
                if req.output_logits is None:
                    req.output_logits = self.model.readout(req.state, req.memory)
                self.completed[req.request_id] = req
            elif act == ACTION_FETCH_RAG and self.rag_lookup_fn is not None and rag_queries is not None:
                # Dispatch RAG lookup, ingest returned chunks into L1, re-board at t=0
                docs = self.rag_lookup_fn(rag_queries[i])
                for doc_text, doc_tokens in docs:
                    req.retrieved_docs.append(doc_text)
                    if req.memory is not None and doc_tokens.numel() > 0:
                        if doc_tokens.dim() == 1:
                            doc_tokens = doc_tokens.unsqueeze(0)
                        doc_tokens = doc_tokens.to(req.input_ids.device)
                        req.memory, _ = self.model.ingest_rag_tokens(doc_tokens, req.memory)
                req.rag_hops += 1
                self.active_queues[0].append(req)
            else:
                self.active_queues[(t + 1) % self.t_max].append(req)

        self.global_clock += 1
        return len(reqs)

    @torch.no_grad()
    def run_until_empty(self, max_global_ticks: int = 256) -> dict[int, CarouselRequest]:
        """Step the global carousel clock until all enqueued requests halt."""
        steps = 0
        while self.has_pending() and steps < max_global_ticks:
            self.carousel_tick()
            steps += 1
        return self.completed
