"""Unified training and evaluation engine for Carousel-25M & Dense baselines.

Designed for 4 GB consumer GPUs (BF16 autocast, gradient accumulation, TBPTT,
Hybrid Muon + AdamW, elastic depth sampling T ~ Uniform(2, 6), peak VRAM tracking).
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from carousel.data import IGNORE_INDEX
from carousel.losses import compute_carousel_loss
from carousel.model import Carousel25M, DenseTransformerBaseline
from carousel.optim import build_hybrid_optimizer


@dataclass
class TrainConfig:
    steps: int = 300
    batch_size: int = 8
    grad_accum: int = 2
    lr_muon: float = 0.003
    lr_adamw: float = 5e-4
    weight_decay: float = 0.01
    warmup_steps: int = 30
    grad_clip: float = 1.0
    use_bf16: bool = True
    t_train_min: int = 2
    t_train_max: int = 6
    eval_ticks: int = 4
    lambda_distill: float = 0.1
    lambda_bal: float = 0.05
    lambda_sparse: float = 0.01
    sparsity_warmup_steps: int = 2000
    eval_every: int = 100
    eval_batches: int = 20
    log_every: int = 50
    seed: int = 42
    checkpoint_path: str | None = None


@dataclass
class TrainMetrics:
    final_train_loss: float = 0.0
    final_val_loss: float = 0.0
    final_val_token_acc: float = 0.0
    final_val_exact_acc: float = 0.0
    peak_vram_mb: float = 0.0
    wall_time_s: float = 0.0
    tokens_per_sec: float = 0.0
    history: list[dict] = field(default_factory=list)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _cosine_lr_scale(step: int, warmup: int, total: int, min_scale: float = 0.1) -> float:
    if step < warmup:
        return float(step + 1) / float(max(1, warmup))
    progress = float(step - warmup) / float(max(1, total - warmup))
    progress = min(max(progress, 0.0), 1.0)
    return min_scale + 0.5 * (1.0 - min_scale) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    use_bf16: bool = True,
    eval_ticks: int = 4,
    max_batches: int = 25,
) -> dict[str, float]:
    """Evaluate CE loss, masked token accuracy, and exact-sequence answer accuracy."""
    model.eval()
    amp_dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    use_amp = device.type == "cuda" and amp_dtype != torch.float32

    total_loss = 0.0
    total_tokens = 0
    correct_tokens = 0
    total_seqs = 0
    exact_seqs = 0

    for b_idx, batch in enumerate(val_loader):
        if b_idx >= max_batches:
            break
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        targets = batch["targets"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            if isinstance(model, Carousel25M):
                # Prompt-only memory mask when targets mask out the prompt (QA / RAG / MQAR)
                has_masked_prompt = bool((targets == IGNORE_INDEX).any().item())
                prompt_mask = (targets == IGNORE_INDEX) & (input_ids != 0) if has_masked_prompt else None
                out = model(
                    input_ids,
                    num_ticks=eval_ticks,
                    return_intermediate_logits=False,
                    use_tbptt=False,
                    memory_write_mask=prompt_mask,
                    causal_bank=True,
                )
            else:
                out = model(input_ids)
            logits = out.logits
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                ignore_index=IGNORE_INDEX,
                reduction="sum",
            )

        valid = targets != IGNORE_INDEX
        preds = logits.argmax(dim=-1)
        n_valid = int(valid.sum().item())
        if n_valid > 0:
            total_loss += float(loss.item())
            total_tokens += n_valid
            correct_tokens += int(((preds == targets) & valid).sum().item())

        # Exact match per sequence over all valid target tokens
        for i in range(targets.shape[0]):
            v_i = valid[i]
            if v_i.any():
                total_seqs += 1
                if bool((preds[i][v_i] == targets[i][v_i]).all().item()):
                    exact_seqs += 1

    model.train()
    return {
        "val_loss": total_loss / max(total_tokens, 1),
        "val_token_acc": correct_tokens / max(total_tokens, 1),
        "val_exact_acc": exact_seqs / max(total_seqs, 1),
    }


def train_model(
    model: nn.Module,
    train_dataset: Dataset,
    val_dataset: Dataset,
    cfg: TrainConfig,
    device: torch.device | None = None,
    label: str = "model",
) -> TrainMetrics:
    """Train Carousel25M or DenseTransformerBaseline with Hybrid Muon + AdamW."""
    device = device or get_device()
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)

    model = model.to(device)
    model.train()

    optimizer = build_hybrid_optimizer(
        model,
        lr_muon=cfg.lr_muon,
        lr_adamw=cfg.lr_adamw,
        weight_decay=cfg.weight_decay,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        drop_last=False,
    )

    amp_dtype = torch.bfloat16 if (cfg.use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    use_amp = device.type == "cuda" and amp_dtype != torch.float32

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    data_iter = iter(train_loader)
    metrics = TrainMetrics()
    total_tokens_seen = 0
    running_ce = 0.0

    for step in range(1, cfg.steps + 1):
        lr_scale = _cosine_lr_scale(step - 1, cfg.warmup_steps, cfg.steps)
        optimizer.set_lr_scale(lr_scale)
        optimizer.zero_grad(set_to_none=True)

        step_ce = 0.0
        step_distill = 0.0
        step_ent = 0.0

        for _ in range(cfg.grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)

            input_ids = batch["input_ids"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            total_tokens_seen += int(input_ids.numel())

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                if isinstance(model, Carousel25M):
                    # Elastic depth sampling T ~ Uniform(t_train_min, t_train_max)
                    t_sample = rng.randint(cfg.t_train_min, cfg.t_train_max)
                    # Prevent future answer tokens from leaking into L1/L2/Scratchpad during QA/RAG/MQAR
                    has_masked_prompt = bool((targets == IGNORE_INDEX).any().item())
                    prompt_mask = (targets == IGNORE_INDEX) & (input_ids != 0) if has_masked_prompt else None
                    out = model(
                        input_ids,
                        num_ticks=t_sample,
                        return_intermediate_logits=(cfg.lambda_distill > 0.0),
                        use_tbptt=True,
                        memory_write_mask=prompt_mask,
                        causal_bank=True,
                    )
                else:
                    out = model(input_ids)

                rag_actions = batch.get("rag_action")
                if rag_actions is not None:
                    rag_actions = rag_actions.to(device, non_blocking=True)
                rag_embeds = batch.get("rag_target_embed")
                if rag_embeds is not None:
                    rag_embeds = rag_embeds.to(device, non_blocking=True)

                loss_bd = compute_carousel_loss(
                    output=out,
                    targets=targets,
                    step=step,
                    ignore_index=IGNORE_INDEX,
                    lambda_distill=cfg.lambda_distill if isinstance(model, Carousel25M) else 0.0,
                    lambda_bal=cfg.lambda_bal,
                    lambda_sparse=cfg.lambda_sparse,
                    sparsity_warmup_steps=cfg.sparsity_warmup_steps,
                    rag_target_actions=rag_actions,
                    rag_target_embeds=rag_embeds,
                )
                scaled_loss = loss_bd.total / cfg.grad_accum

            if not torch.isfinite(scaled_loss):
                optimizer.zero_grad(set_to_none=True)
                continue
            scaled_loss.backward()
            step_ce += loss_bd.ce / cfg.grad_accum
            step_distill += loss_bd.distill / cfg.grad_accum
            step_ent += loss_bd.slot_entropy / cfg.grad_accum

        if cfg.grad_clip > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            if not torch.isfinite(grad_norm):
                optimizer.zero_grad(set_to_none=True)
                continue
        optimizer.step()

        running_ce = step_ce
        if step % cfg.log_every == 0 or step == 1 or step == cfg.steps:
            elapsed = time.perf_counter() - t0
            vram = (torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
            print(
                f"[{label}] step {step:4d}/{cfg.steps} | ce={step_ce:.4f} | "
                f"distill={step_distill:.4f} | slot_ent={step_ent:.4f} | "
                f"vram={vram:.0f}MB | {elapsed:.1f}s",
                flush=True,
            )

        if step % cfg.eval_every == 0 or step == cfg.steps:
            val_res = evaluate_model(
                model,
                val_loader,
                device=device,
                use_bf16=cfg.use_bf16,
                eval_ticks=cfg.eval_ticks,
                max_batches=cfg.eval_batches,
            )
            entry = {"step": step, "train_ce": step_ce, **val_res}
            metrics.history.append(entry)
            print(
                f"[{label}] EVAL @ {step}: val_loss={val_res['val_loss']:.4f} | "
                f"tok_acc={val_res['val_token_acc']*100:.1f}% | "
                f"exact_acc={val_res['val_exact_acc']*100:.1f}%",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        metrics.peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024**2)

    metrics.wall_time_s = time.perf_counter() - t0
    metrics.tokens_per_sec = total_tokens_seen / max(metrics.wall_time_s, 1e-6)
    metrics.final_train_loss = running_ce
    if metrics.history:
        last = metrics.history[-1]
        metrics.final_val_loss = last["val_loss"]
        metrics.final_val_token_acc = last["val_token_acc"]
        metrics.final_val_exact_acc = last["val_exact_acc"]

    if cfg.checkpoint_path:
        ckpt = Path(cfg.checkpoint_path)
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "config": model.config,
                "metrics": metrics,
            },
            ckpt,
        )

    return metrics
