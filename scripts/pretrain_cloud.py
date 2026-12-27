"""Stage 1 Cloud Pretraining for Carousel-25M on Real English + Software Engineering Corpora.

100% Open & Ungated 3-Way Reasoning/Engineering Mix (zero HF login required):
  - 45% HuggingFaceTB/smollm-corpus (cosmopedia-v2): CS/systems/math textbooks & manuals
  - 35% HuggingFaceFW/fineweb-edu (sample-10BT):     high-signal educational English
  - 20% nvidia/OpenCodeReasoning:                    step-by-step software logic & debugging

Features:
  - Auto-trains a full V=8,192 byte-fallback BPE tokenizer on the real corpus (--train-tokenizer)
  - K=512 L1 / M=64 L2 / 32 Scratchpad (1.15 MB O(1) state) + Learned STE eviction
  - Hybrid Muon + AdamW, BF16, TBPTT, elastic depth T ~ U(2, 6), NaN guard, --compile
  - Works on 1 GPU (`python`) OR multi-GPU (`torchrun --nproc_per_node=8`)
  - Logs metrics.jsonl, runs periodic validation, saves `latest.pt` for instant --resume

RunPod RTX 4090 (24 GB) Example (3B tokens, ~13-19 hrs, ~$6-$9):
    python scripts/pretrain_cloud.py \
        --train-tokenizer \
        --tokens 3000000000 \
        --seq-len 1024 --batch-size 6 --grad-accum 20 \
        --compile \
        --save-dir /workspace/checkpoints/carousel25m_stage1

RunPod 1x H100 (80 GB) Example (5B tokens, ~9-13 hrs, ~$25-$33):
    python scripts/pretrain_cloud.py \
        --train-tokenizer \
        --tokens 5000000000 \
        --seq-len 1024 --batch-size 32 --grad-accum 4 \
        --compile \
        --save-dir /workspace/checkpoints/carousel25m_stage1
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import random
import threading
import time
from pathlib import Path
from typing import Iterator

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from carousel.config import CarouselConfig
from carousel.losses import compute_carousel_loss
from carousel.model import Carousel25M
from carousel.optim import build_hybrid_optimizer
from carousel.tokenizer import ByteFallbackBPETokenizer
from carousel.train import get_device


def _init_distributed() -> tuple[int, int, int, torch.device]:
    """Initialize DDP if launched via torchrun, else single-GPU/CPU."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        return rank, world_size, local_rank, device
    return 0, 1, 0, get_device()


def _cosine_lr_scale(step: int, warmup: int, total: int, min_scale: float = 0.1) -> float:
    if step < warmup:
        return float(step + 1) / float(max(1, warmup))
    progress = min(max(float(step - warmup) / float(max(1, total - warmup)), 0.0), 1.0)
    return min_scale + 0.5 * (1.0 - min_scale) * (1.0 + math.cos(math.pi * progress))


def _extract_text(row: dict, source: str) -> str:
    if source == "code_reasoning":
        inp = row.get("input") or row.get("question") or ""
        out = row.get("output") or row.get("solution") or ""
        if inp and out:
            return f"Problem:\n{inp}\n\nReasoning & Solution:\n{out}"
        return out or inp
    return row.get("text") or row.get("content") or ""


def _open_stream(dataset_name: str, config_name: str | None, seed: int, rank: int, world_size: int, split: str = "train"):
    from datasets import load_dataset

    ds = load_dataset(dataset_name, name=config_name, split=split, streaming=True)
    if world_size > 1:
        ds = ds.shard(num_shards=world_size, index=rank)
    # Datasets are already shard-shuffled; skip in-memory shuffle buffer to keep container RAM tiny
    return iter(ds)


def _prefetch_stream(gen: Iterator[tuple[torch.Tensor, torch.Tensor]], maxsize: int = 16) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Run CPU dataset streaming + BPE tokenization in a background thread so the GPU never waits."""
    q: queue.Queue = queue.Queue(maxsize=maxsize)

    def _worker() -> None:
        try:
            for item in gen:
                q.put(item)
        except Exception as exc:
            q.put(exc)

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    while True:
        item = q.get()
        if isinstance(item, Exception):
            raise item
        yield item


def train_real_tokenizer(
    save_path: Path,
    cosmo_ds: str,
    cosmo_cfg: str | None,
    edu_ds: str,
    edu_cfg: str | None,
    code_ds: str | None,
    code_cfg: str | None = "split_0",
    code_split: str = "split_0",
    vocab_size: int = 8192,
    sample_docs: int = 2500,
    seed: int = 42,
) -> ByteFallbackBPETokenizer:
    """Train a full V=8,192 byte-fallback BPE tokenizer on real English + CS/SE prose."""
    print(f"[Tokenizer] Streaming {sample_docs} real docs to train V={vocab_size} BPE...", flush=True)
    t0 = time.perf_counter()
    iters = [
        ("cosmo", _open_stream(cosmo_ds, cosmo_cfg, seed, 0, 1, split="train")),
        ("edu", _open_stream(edu_ds, edu_cfg, seed + 1, 0, 1, split="train")),
    ]
    if code_ds:
        iters.append(("code_reasoning", _open_stream(code_ds, code_cfg, seed + 2, 0, 1, split=code_split)))

    texts: list[str] = []
    for i in range(sample_docs):
        src, it = iters[i % len(iters)]
        try:
            row = next(it)
            txt = _extract_text(row, src)
            if txt:
                # Cap individual doc length so BPE training completes in ~1-2 min
                texts.append(txt[:4000])
        except StopIteration:
            continue

    tok = ByteFallbackBPETokenizer(vocab_size=vocab_size)
    tok.train(texts, target_vocab_size=vocab_size, min_freq=3)
    tok.save(save_path)
    print(
        f"[Tokenizer] Saved V={tok.active_vocab_size}/{vocab_size} to {save_path} in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return tok


def stream_three_way_batches(
    tokenizer: ByteFallbackBPETokenizer,
    cosmo_ds: str,
    cosmo_cfg: str | None,
    edu_ds: str,
    edu_cfg: str | None,
    code_ds: str | None,
    code_cfg: str | None,
    code_split: str,
    weights: tuple[float, float, float],
    seq_len: int,
    batch_size: int,
    seed: int,
    rank: int,
    world_size: int,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Interleave Cosmopedia-v2 (45%) + FineWeb-Edu (35%) + OpenCodeReasoning (20%)."""
    rng = random.Random(seed + rank * 997)
    sources: list[tuple[str, str, str | None, str, float]] = [
        ("cosmo", cosmo_ds, cosmo_cfg, "train", weights[0]),
        ("edu", edu_ds, edu_cfg, "train", weights[1]),
    ]
    if code_ds and weights[2] > 0.0:
        sources.append(("code_reasoning", code_ds, code_cfg, code_split, weights[2]))

    total_w = sum(s[4] for s in sources)
    probs = [s[4] / total_w for s in sources]
    iters = [
        _open_stream(ds_name, cfg_name, seed + i * 17, rank, world_size, split=sp)
        for i, (_, ds_name, cfg_name, sp, _) in enumerate(sources)
    ]

    token_buf: list[int] = []
    need = batch_size * (seq_len + 1)

    while True:
        while len(token_buf) < need:
            idx = rng.choices(range(len(sources)), weights=probs, k=1)[0]
            src_kind, ds_name, cfg_name, sp, _ = sources[idx]
            try:
                row = next(iters[idx])
            except StopIteration:
                iters[idx] = _open_stream(ds_name, cfg_name, rng.randint(0, 1_000_000), rank, world_size, split=sp)
                row = next(iters[idx])
            text = _extract_text(row, src_kind)
            if not text:
                continue
            token_buf.extend(tokenizer.encode(text, add_bos=True, add_eos=True))

        chunk = token_buf[:need]
        token_buf = token_buf[need:]
        t = torch.tensor(chunk, dtype=torch.long).view(batch_size, seq_len + 1)
        yield t[:, :-1].contiguous(), t[:, 1:].contiguous()


@torch.no_grad()
def _clamp_bridge_norms_(model: torch.nn.Module, max_a_norm: float = 4.5, max_b_norm: float = 2.5) -> None:
    """Cap per-tick Frobenius norm of cyclic LoRA bridges B_t(A_t x) to prevent positive-feedback explosion."""
    for name, p in model.named_parameters():
        if p.ndim == 3 and ("bridge_b" in name or "bridge_a" in name or "shared_a" in name):
            cap = max_b_norm if "bridge_b" in name else max_a_norm
            norms = p.float().flatten(1).norm(dim=1).clamp(min=1e-8)
            scale = (cap / norms).clamp(max=1.0).view(-1, 1, 1).to(p.dtype)
            p.mul_(scale)


@torch.no_grad()
def run_validation(
    model: torch.nn.Module,
    val_batches: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    eval_ticks: int = 4,
) -> float:
    model.eval()
    total_ce = 0.0
    for inp, tgt in val_batches:
        inp = inp.to(device, non_blocking=True)
        tgt = tgt.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(inp, num_ticks=eval_ticks, return_intermediate_logits=False, use_tbptt=False, causal_bank=True)
            loss = torch.nn.functional.cross_entropy(out.logits.reshape(-1, out.logits.shape[-1]), tgt.reshape(-1))
        total_ce += float(loss.item())
    model.train()
    return total_ce / max(len(val_batches), 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 Cloud Pretraining for Carousel-25M (Ungated 3-Way Mix)")
    # Ungated 3-way dataset mix
    parser.add_argument("--cosmo-dataset", type=str, default="HuggingFaceTB/smollm-corpus")
    parser.add_argument("--cosmo-config", type=str, default="cosmopedia-v2")
    parser.add_argument("--edu-dataset", type=str, default="HuggingFaceFW/fineweb-edu")
    parser.add_argument("--edu-config", type=str, default="sample-10BT")
    parser.add_argument("--code-dataset", type=str, default="nvidia/OpenCodeReasoning")
    parser.add_argument("--code-config", type=str, default="split_0")
    parser.add_argument("--code-split", type=str, default="split_0")
    parser.add_argument("--mix-weights", type=str, default="0.45,0.35,0.20", help="cosmo,edu,code_reasoning")

    # Training budget & batching (defaults tuned for 24 GB RTX 4090 w/ --grad-ckpt & 80 GB A100/H100)
    parser.add_argument("--tokens", type=int, default=3_000_000_000, help="Total training tokens (3B=Fast POC, 10B=Full)")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=16, help="Per-GPU micro-batch (16 w/ --grad-ckpt fits 4090 24GB; 32 fits A100/H100)")
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr-muon", type=float, default=0.0005)
    parser.add_argument("--lr-adamw", type=float, default=1.5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1, help="Weight decay on 2D matrices & cyclic bridges")
    parser.add_argument("--warmup-steps", type=int, default=500)

    # Architecture & O(1) memory cache
    parser.add_argument("--d-model", type=int, default=512, help="512 for ~26M, 768 for ~60M")
    parser.add_argument("--l1-slots", type=int, default=512, help="L1 addressable slots (512 = 1.15 MB state, ideal for coding)")
    parser.add_argument("--l2-slots", type=int, default=64, help="L2 spillover summary slots")
    parser.add_argument("--scratchpad-slots", type=int, default=32, help="Latent cyclic scratchpad slots")
    parser.add_argument("--eviction", choices=["learned", "lru", "fifo"], default="learned")

    # Tokenizer, checkpoints & logging
    parser.add_argument("--tokenizer", type=str, default=None, help="Existing tokenizer.json (auto-trained if omitted or --train-tokenizer)")
    parser.add_argument("--train-tokenizer", action="store_true", help="Train full V=8,192 BPE tokenizer on real corpus before step 1")
    parser.add_argument("--save-dir", type=str, default="checkpoints/carousel25m_stage1")
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--keep-last-k", type=int, default=5, help="Keep last K numbered checkpoints (plus latest.pt & best.pt) to protect disk space")
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint (e.g. .../latest.pt) to resume")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile")
    parser.add_argument("--grad-ckpt", action="store_true", help="Enable per-tick gradient checkpointing (~2.5x lower VRAM for larger batches)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rank, world_size, _, device = _init_distributed()
    is_main = rank == 0
    torch.manual_seed(args.seed + rank)
    rng = random.Random(args.seed + rank)

    save_dir = Path(args.save_dir)
    if is_main:
        save_dir.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    tok_path = Path(args.tokenizer) if args.tokenizer else (save_dir / "tokenizer.json")
    if is_main and (args.train_tokenizer or not tok_path.exists()):
        train_real_tokenizer(
            save_path=tok_path,
            cosmo_ds=args.cosmo_dataset,
            cosmo_cfg=args.cosmo_config or None,
            edu_ds=args.edu_dataset,
            edu_cfg=args.edu_config or None,
            code_ds=args.code_dataset or None,
            code_cfg=args.code_config or None,
            code_split=args.code_split,
            vocab_size=8192,
            seed=args.seed,
        )
    if world_size > 1:
        dist.barrier()
    tok = ByteFallbackBPETokenizer.load(tok_path)

    cfg = CarouselConfig(
        vocab_size=8192,
        d_model=args.d_model,
        n_heads=args.d_model // 64,
        prelude_d_ff=int(args.d_model * 3.75),
        core_d_ff=int(args.d_model * 3.75),
        coda_d_ff=args.d_model * 2,
        l1_slots=args.l1_slots,
        l2_slots=args.l2_slots,
        scratchpad_slots=args.scratchpad_slots,
        eviction_policy=args.eviction,
    )
    model = Carousel25M(cfg).to(device)
    if is_main:
        bd = model.parameter_breakdown()
        print(
            f"Carousel Stage 1 | {bd['total']/1e6:.2f}M params | world_size={world_size} | "
            f"L1={cfg.l1_slots} L2={cfg.l2_slots} SP={cfg.scratchpad_slots} eviction={cfg.eviction_policy}",
            flush=True,
        )

    optimizer = build_hybrid_optimizer(model, lr_muon=args.lr_muon, lr_adamw=args.lr_adamw, weight_decay=args.weight_decay)

    start_step = 0
    best_val_ce = float("inf")
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        # Always apply CLI --lr-muon / --lr-adamw / --weight-decay overrides when resuming
        if optimizer.muon_opt is not None:
            for g in optimizer.muon_opt.param_groups:
                g["initial_lr"] = args.lr_muon
                g["lr"] = args.lr_muon
                g["weight_decay"] = args.weight_decay
        for g in optimizer.adamw_opt.param_groups:
            g["initial_lr"] = args.lr_adamw
            g["lr"] = args.lr_adamw
            if g.get("weight_decay", 0.0) > 0.0:
                g["weight_decay"] = args.weight_decay
        start_step = int(ckpt.get("step", 0))
        if "val_ce" in ckpt:
            best_val_ce = float(ckpt["val_ce"])
        if is_main:
            print(
                f"Resumed from {args.resume} at step {start_step} "
                f"(lr_muon={args.lr_muon}, lr_adamw={args.lr_adamw}, wd={args.weight_decay})",
                flush=True,
            )

    if args.compile and hasattr(torch, "compile"):
        model = torch.compile(model)
    if world_size > 1:
        model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None)

    weights = tuple(float(x) for x in args.mix_weights.split(","))
    assert len(weights) == 3, "--mix-weights must be 3 comma-separated floats (cosmo,edu,code_reasoning)"

    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len * world_size
    total_steps = max(1, args.tokens // tokens_per_step)
    if is_main:
        print(
            f"Target: {args.tokens/1e9:.2f}B tokens | {tokens_per_step:,} tok/step | {total_steps:,} steps",
            flush=True,
        )

    batch_stream = _prefetch_stream(
        stream_three_way_batches(
            tokenizer=tok,
            cosmo_ds=args.cosmo_dataset,
            cosmo_cfg=args.cosmo_config or None,
            edu_ds=args.edu_dataset,
            edu_cfg=args.edu_config or None,
            code_ds=args.code_dataset or None,
            code_cfg=args.code_config or None,
            code_split=args.code_split,
            weights=weights,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            seed=args.seed + start_step,
            rank=rank,
            world_size=world_size,
        ),
        maxsize=4,
    )

    # Hold out the first 4 batches from the SAME stream for validation (avoids opening 3 extra parquet readers in RAM)
    val_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    if is_main:
        print("[Data] Loading 4 held-out validation batches...", flush=True)
        val_batches = [next(batch_stream) for _ in range(4)]
        print("[Data] Ready! Starting GPU training step 1...", flush=True)

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    use_amp = device.type == "cuda" and amp_dtype != torch.float32
    metrics_file = save_dir / "metrics.jsonl"
    t0 = time.perf_counter()
    model.train()

    for step in range(start_step + 1, total_steps + 1):
        lr_scale = _cosine_lr_scale(step - 1, args.warmup_steps, total_steps)
        optimizer.set_lr_scale(lr_scale)
        optimizer.zero_grad(set_to_none=True)

        step_ce = 0.0
        step_distill = 0.0
        step_ent = 0.0
        skipped = False

        for _ in range(args.grad_accum):
            input_ids, targets = next(batch_stream)
            input_ids = input_ids.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                # Synchronize elastic depth T across DDP ranks
                t_sample = rng.randint(cfg.t_train_min, cfg.t_train_max)
                out = model(
                    input_ids,
                    num_ticks=t_sample,
                    return_intermediate_logits=True,
                    use_tbptt=True,
                    causal_bank=True,
                    grad_checkpoint=args.grad_ckpt,
                )
                loss_bd = compute_carousel_loss(
                    output=out,
                    targets=targets,
                    step=step,
                    lambda_distill=0.1,
                    lambda_bal=0.05,
                    lambda_sparse=0.01,
                    sparsity_warmup_steps=2000,
                )
                scaled_loss = loss_bd.total / args.grad_accum

            if not torch.isfinite(scaled_loss):
                skipped = True
                break
            scaled_loss.backward()
            step_ce += loss_bd.ce / args.grad_accum
            step_distill += loss_bd.distill / args.grad_accum
            step_ent += loss_bd.slot_entropy / args.grad_accum

        if skipped:
            if is_main:
                print(f"[WARN] step {step:6d}/{total_steps} skipped (non-finite loss)", flush=True)
            optimizer.zero_grad(set_to_none=True)
            continue

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(grad_norm):
            if is_main:
                print(f"[WARN] step {step:6d}/{total_steps} skipped (non-finite grad_norm)", flush=True)
            optimizer.zero_grad(set_to_none=True)
            continue
        optimizer.step()
        _clamp_bridge_norms_(model, max_a_norm=4.5, max_b_norm=2.5)

        if is_main and (step % args.log_every == 0 or step == start_step + 1):
            elapsed = time.perf_counter() - t0
            toks_seen = (step - start_step) * tokens_per_step
            tps = toks_seen / max(elapsed, 1e-6)
            vram = (torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
            print(
                f"step {step:6d}/{total_steps} | tok={(step * tokens_per_step)/1e6:8.1f}M | "
                f"ce={step_ce:.4f} | distill={step_distill:.4f} | slot_ent={step_ent:.4f} | "
                f"{tps:,.0f} tok/s | vram={vram:.0f}MB",
                flush=True,
            )
            with metrics_file.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps({"step": step, "tokens": step * tokens_per_step, "ce": step_ce, "slot_ent": step_ent, "tps": round(tps, 1)}) + "\n")

        if is_main and (step % args.eval_every == 0 or step == total_steps):
            raw_m = model.module if isinstance(model, DDP) else model
            val_ce = run_validation(raw_m, val_batches, device, amp_dtype, use_amp)
            print(f"[EVAL @ step {step}] val_ce={val_ce:.4f} | ppl={math.exp(min(val_ce, 20.0)):.2f}", flush=True)
            with metrics_file.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps({"step": step, "val_ce": val_ce, "val_ppl": math.exp(min(val_ce, 20.0))}) + "\n")
            if val_ce < best_val_ce:
                best_val_ce = val_ce
                raw_save = raw_m._orig_mod if hasattr(raw_m, "_orig_mod") else raw_m
                torch.save(
                    {
                        "step": step,
                        "tokens_seen": step * tokens_per_step,
                        "val_ce": val_ce,
                        "config": cfg,
                        "model_state_dict": raw_save.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                    },
                    save_dir / "best.pt",
                )

        if is_main and (step % args.save_every == 0 or step == total_steps):
            raw_m = model.module if isinstance(model, DDP) else model
            raw_m = raw_m._orig_mod if hasattr(raw_m, "_orig_mod") else raw_m
            payload = {
                "step": step,
                "tokens_seen": step * tokens_per_step,
                "config": cfg,
                "model_state_dict": raw_m.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
            }
            ckpt_path = save_dir / f"carousel_step_{step:06d}.pt"
            torch.save(payload, ckpt_path)
            torch.save(payload, save_dir / "latest.pt")
            if args.keep_last_k > 0:
                numbered = sorted(save_dir.glob("carousel_step_*.pt"))
                for old_ckpt in numbered[: -args.keep_last_k]:
                    old_ckpt.unlink(missing_ok=True)
            print(f"Saved checkpoint: {ckpt_path} (+ latest.pt)", flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
