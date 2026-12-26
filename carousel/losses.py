"""Training loss functions for Carousel-25M (SPEC Section 4).

Implements:
    L = L_CE^(T)
      + lambda_distill * sum_{t=1}^{T-1} KL(stopgrad(p^(T)) || p^(t))
      + lambda_bal * L_slot_entropy
      + lambda_sparse * ||gamma||_1   (enabled only after warmup steps)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from carousel.model import CarouselOutput


@dataclass
class LossBreakdown:
    total: torch.Tensor
    ce: float
    distill: float
    slot_entropy: float
    sparsity: float
    rag_aux: float = 0.0


def compute_carousel_loss(
    output: CarouselOutput,
    targets: torch.Tensor,
    step: int,
    ignore_index: int = -100,
    lambda_distill: float = 0.1,
    lambda_bal: float = 0.05,
    lambda_sparse: float = 0.01,
    sparsity_warmup_steps: int = 2000,
    rag_target_actions: torch.Tensor | None = None,
    rag_target_embeds: torch.Tensor | None = None,
    lambda_rag: float = 0.5,
) -> LossBreakdown:
    """Compute full Carousel-25M composite training objective."""
    bsz, seq_len, vocab = output.logits.shape
    valid_mask = (targets != ignore_index).reshape(-1)
    if valid_mask.any():
        ce_loss = F.cross_entropy(
            output.logits.reshape(-1, vocab),
            targets.reshape(-1),
            ignore_index=ignore_index,
        )
    else:
        ce_loss = output.logits.sum() * 0.0
    total = ce_loss

    # 1. Self-distillation / shortcut-consistency loss
    distill_val = 0.0
    if lambda_distill > 0.0 and output.tick_logits:
        # Mask to valid target positions so padding doesn't dominate KL
        if valid_mask.any():
            p_final = F.softmax(output.logits.detach().float().reshape(-1, vocab)[valid_mask], dim=-1)
            distill_loss = torch.zeros((), device=output.logits.device, dtype=torch.float32)
            for t_logits in output.tick_logits:
                log_p_t = F.log_softmax(t_logits.float().reshape(-1, vocab)[valid_mask], dim=-1)
                # KL(stopgrad(p^(T)) || p^(t))
                kl = F.kl_div(log_p_t, p_final, reduction="batchmean")
                distill_loss = distill_loss + kl
            distill_loss = distill_loss / len(output.tick_logits)
            total = total + lambda_distill * distill_loss
            distill_val = float(distill_loss.detach().item())

    # 2. Slot entropy balance loss (penalizes slot collapse into Slot 0)
    slot_ent_val = 0.0
    sparse_val = 0.0
    if output.write_stats is not None:
        # Mean slot usage distribution across batch: [K]
        p_slot = output.write_stats.slot_probs.float().mean(dim=0).clamp(min=1e-8)
        k_slots = p_slot.shape[0]
        entropy = -(p_slot * p_slot.log()).sum()
        max_entropy = math.log(k_slots)
        # Normalized deficit from uniform utilization in [0, 1]
        ent_loss = (max_entropy - entropy) / max(max_entropy, 1e-6)
        if lambda_bal > 0.0:
            total = total + lambda_bal * ent_loss
        slot_ent_val = float(ent_loss.detach().item())

        # 3. L1 write-gate sparsity (turned on ONLY after warmup steps)
        l1_gamma = output.write_stats.gammas.float().abs().mean()
        if lambda_sparse > 0.0 and step >= sparsity_warmup_steps:
            total = total + lambda_sparse * l1_gamma
        sparse_val = float(l1_gamma.detach().item())

    # 4. Optional Phase 3 RAG bus supervision (action + cosine alignment for q_rag)
    rag_aux_val = 0.0
    if lambda_rag > 0.0 and output.action_logits:
        rag_loss = torch.zeros((), device=output.logits.device, dtype=torch.float32)
        if rag_target_actions is not None:
            # Supervise action head at the final tick (always inside TBPTT window)
            a_logits = output.action_logits[-1].float()
            rag_loss = rag_loss + F.cross_entropy(a_logits, rag_target_actions)
        if rag_target_embeds is not None and output.rag_queries:
            q_rag = output.rag_queries[-1].float()
            target_e = F.normalize(rag_target_embeds.float(), p=2, dim=-1)
            cos_loss = (1.0 - (q_rag * target_e).sum(dim=-1)).mean()
            rag_loss = rag_loss + cos_loss
        if rag_target_actions is not None or rag_target_embeds is not None:
            total = total + lambda_rag * rag_loss
            rag_aux_val = float(rag_loss.detach().item())

    return LossBreakdown(
        total=total,
        ce=float(ce_loss.detach().item()),
        distill=distill_val,
        slot_entropy=slot_ent_val,
        sparsity=sparse_val,
        rag_aux=rag_aux_val,
    )
