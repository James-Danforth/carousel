"""Stage 2 Cloud SFT: Grounded Multi-Hop RAG, Unanswerable FETCH_RAG, Chat & Doc-to-Code.

Takes a Stage 1 pretrained Carousel-25M checkpoint and fine-tunes it on:
  - 35% hotpotqa/hotpot_qa (distractor): 2-hop multi-document QA grounded in <rag_start>...<rag_end>
  - 25% rajpurkar/squad_v2:              grounded QA + unanswerable questions -> teaches FETCH_RAG
  - 20% HuggingFaceH4/ultrachat_200k:    natural English conversation ("Hi!", explanations, formatting)
  - 20% Procedural unseen doc-to-code:   reading unseen API docs from RAG and synthesizing exact code

Enforces strict prompt-only L1/L2/Scratchpad writes (`memory_write_mask`) so future answer tokens
never leak, and supervises `HaltingRAGBus` (`ACTION_FETCH_RAG` vs `ACTION_HALT_EMIT`).

RunPod Example (~1-2 hrs on RTX 4090 / ~30 min on H100):
    python scripts/sft_rag_cloud.py \
        --init-from /workspace/checkpoints/carousel25m_stage1/latest.pt \
        --tokenizer /workspace/checkpoints/carousel25m_stage1/tokenizer.json \
        --steps 4000 --batch-size 8 --grad-accum 4 \
        --save-dir /workspace/checkpoints/carousel25m_stage2_sft
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Iterator

import torch

from carousel.data import IGNORE_INDEX, _encode_qa_pair
from carousel.losses import compute_carousel_loss
from carousel.memory import ACTION_FETCH_RAG, ACTION_HALT_EMIT
from carousel.model import Carousel25M
from carousel.optim import build_hybrid_optimizer
from carousel.tokenizer import ByteFallbackBPETokenizer
from carousel.train import get_device


def _random_doc_to_code_example(rng: random.Random) -> tuple[str, str, int]:
    """Generate an unseen 2-hop API/doc-to-code synthesis sample (or missing-context FETCH_RAG)."""
    alpha = "abcdefghijklmnopqrstuvwxyz"
    root = "".join(rng.choice(alpha) for _ in range(rng.randint(4, 7)))
    ver = rng.choice(["v1", "v2", "v3"])
    method = rng.choice(["GET", "POST", "PUT", "DELETE"])
    prof = f"prof_{rng.randint(10, 999)}"
    scope = f"sc_{rng.randint(10, 99)}"
    header = f"X-{root.capitalize()}-Key"

    q = f"Q: Write a function call for service svc_{root} using its documented method, path, header, and scope."
    ans = f"call_{root}(method='{method}', path='/{ver}/{root}', header='{header}', scope='{scope}')"

    if rng.random() < 0.25:
        return f"{q} <ans> ", "", ACTION_FETCH_RAG

    doc1 = f"Service svc_{root} uses {method} /{ver}/{root} via call_{root} with auth={prof}."
    doc2 = f"Auth profile {prof} requires header {header} and scope={scope}."
    ctx = f"{doc1} {doc2}" if rng.random() < 0.5 else f"{doc2} {doc1}"
    return f"<rag_start> {ctx} <rag_end> {q} <ans> ", ans, ACTION_HALT_EMIT


def stream_sft_examples(
    tokenizer: ByteFallbackBPETokenizer,
    seq_len: int,
    seed: int = 42,
) -> Iterator[dict[str, torch.Tensor]]:
    """Yield formatted, strictly masked SFT examples from 4 open ungated sources."""
    from datasets import load_dataset

    rng = random.Random(seed)
    hotpot_it = iter(load_dataset("hotpotqa/hotpot_qa", "distractor", split="train", streaming=True))
    squad_it = iter(load_dataset("rajpurkar/squad_v2", split="train", streaming=True))
    chat_it = iter(load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True))

    while True:
        choice = rng.choices(["hotpot", "squad", "chat", "doc2code"], weights=[0.35, 0.25, 0.20, 0.20], k=1)[0]

        if choice == "hotpot":
            try:
                row = next(hotpot_it)
            except StopIteration:
                hotpot_it = iter(load_dataset("hotpotqa/hotpot_qa", "distractor", split="train", streaming=True))
                row = next(hotpot_it)
            titles = row["context"]["title"]
            sents = row["context"]["sentences"]
            # Take up to 3 relevant/distractor paragraphs to fit seq_len cleanly
            paras = [f"{t}: {' '.join(s[:3])}" for t, s in zip(titles[:3], sents[:3])]
            ctx = " ".join(paras)[:1800]
            q = row["question"]
            ans = row["answer"]
            prompt = f"<rag_start> {ctx} <rag_end> Q: {q} <ans> "
            action = ACTION_HALT_EMIT

        elif choice == "squad":
            try:
                row = next(squad_it)
            except StopIteration:
                squad_it = iter(load_dataset("rajpurkar/squad_v2", split="train", streaming=True))
                row = next(squad_it)
            ctx = row["context"][:1600]
            q = row["question"]
            ans_list = row["answers"]["text"]
            if not ans_list:
                # Unanswerable from provided context -> teach FETCH_RAG!
                prompt = f"<rag_start> {ctx} <rag_end> Q: {q} <ans> "
                ans = ""
                action = ACTION_FETCH_RAG
            else:
                prompt = f"<rag_start> {ctx} <rag_end> Q: {q} <ans> "
                ans = ans_list[0]
                action = ACTION_HALT_EMIT

        elif choice == "chat":
            try:
                row = next(chat_it)
            except StopIteration:
                chat_it = iter(load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True))
                row = next(chat_it)
            msgs = row.get("messages") or []
            if len(msgs) < 2:
                continue
            user_msg = msgs[0].get("content", "")[:1000]
            asst_msg = msgs[1].get("content", "")[:1200]
            if not user_msg or not asst_msg:
                continue
            prompt = f"Q: {user_msg} <ans> "
            ans = asst_msg
            action = ACTION_HALT_EMIT

        else:
            prompt, ans, action = _random_doc_to_code_example(rng)

        item = _encode_qa_pair(tokenizer, prompt, ans, seq_len)
        if action == ACTION_FETCH_RAG:
            item["targets"].fill_(IGNORE_INDEX)
        item["rag_action"] = torch.tensor(action, dtype=torch.long)
        yield item


@torch.no_grad()
def _clamp_bridge_norms_(model: torch.nn.Module, max_a_norm: float = 4.5, max_b_norm: float = 2.5) -> None:
    """Cap per-tick Frobenius norm of cyclic LoRA bridges B_t(A_t x) to prevent explosion."""
    for name, p in model.named_parameters():
        if p.ndim == 3 and ("bridge_b" in name or "bridge_a" in name or "shared_a" in name):
            cap = max_b_norm if "bridge_b" in name else max_a_norm
            norms = p.float().flatten(1).norm(dim=1).clamp(min=1e-8)
            scale = (cap / norms).clamp(max=1.0).view(-1, 1, 1).to(p.dtype)
            p.mul_(scale)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 Cloud SFT for Carousel-25M (RAG + Chat + Doc-to-Code)")
    parser.add_argument("--init-from", type=str, required=True, help="Stage 1 pretrained checkpoint (.pt)")
    parser.add_argument("--tokenizer", type=str, required=True, help="Stage 1 tokenizer.json")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr-muon", type=float, default=3e-4)
    parser.add_argument("--lr-adamw", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--save-dir", type=str, default="checkpoints/carousel25m_stage2_sft")
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = get_device()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    tok = ByteFallbackBPETokenizer.load(args.tokenizer)
    ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = Carousel25M(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"Loaded Stage 1 checkpoint {args.init_from} ({model.parameter_breakdown()['total']/1e6:.2f}M params)", flush=True)

    optimizer = build_hybrid_optimizer(model, lr_muon=args.lr_muon, lr_adamw=args.lr_adamw, weight_decay=args.weight_decay)
    stream = stream_sft_examples(tok, seq_len=args.seq_len, seed=args.seed)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    tok.save(save_dir / "tokenizer.json")

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    use_amp = device.type == "cuda" and amp_dtype != torch.float32
    t0 = time.perf_counter()
    model.train()

    for step in range(1, args.steps + 1):
        # Cosine decay with 100-step warmup
        if step <= 100:
            scale = step / 100.0
        else:
            prog = (step - 100) / max(args.steps - 100, 1)
            scale = 0.1 + 0.45 * (1.0 + math.cos(math.pi * prog))
        optimizer.set_lr_scale(scale)
        optimizer.zero_grad(set_to_none=True)

        step_ce = 0.0
        step_rag = 0.0
        skipped = False

        for _ in range(args.grad_accum):
            batch_items = [next(stream) for _ in range(args.batch_size)]
            input_ids = torch.stack([b["input_ids"] for b in batch_items]).to(device, non_blocking=True)
            targets = torch.stack([b["targets"] for b in batch_items]).to(device, non_blocking=True)
            rag_actions = torch.stack([b["rag_action"] for b in batch_items]).to(device, non_blocking=True)

            # Prompt-only write mask: zero future answer leakage into L1/L2/Scratchpad
            prompt_mask = (targets == IGNORE_INDEX) & (input_ids != 0)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                t_sample = rng.randint(cfg.t_train_min, cfg.t_train_max)
                out = model(
                    input_ids,
                    num_ticks=t_sample,
                    return_intermediate_logits=True,
                    use_tbptt=True,
                    memory_write_mask=prompt_mask,
                    causal_bank=True,
                    grad_checkpoint=True,
                )
                loss_bd = compute_carousel_loss(
                    output=out,
                    targets=targets,
                    step=step + 5000,  # Sparsity already warmed up from Stage 1
                    ignore_index=IGNORE_INDEX,
                    lambda_distill=0.1,
                    lambda_bal=0.05,
                    lambda_sparse=0.01,
                    sparsity_warmup_steps=0,
                    rag_target_actions=rag_actions,
                    lambda_rag=0.5,
                )
                scaled_loss = loss_bd.total / args.grad_accum

            if not torch.isfinite(scaled_loss):
                skipped = True
                break
            scaled_loss.backward()
            step_ce += loss_bd.ce / args.grad_accum
            step_rag += loss_bd.rag_aux / args.grad_accum

        if skipped:
            print(f"[WARN] [Stage2-SFT] step {step:5d}/{args.steps} skipped (non-finite loss)", flush=True)
            optimizer.zero_grad(set_to_none=True)
            continue
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(grad_norm):
            print(f"[WARN] [Stage2-SFT] step {step:5d}/{args.steps} skipped (non-finite grad_norm)", flush=True)
            optimizer.zero_grad(set_to_none=True)
            continue
        optimizer.step()
        _clamp_bridge_norms_(model, max_a_norm=4.5, max_b_norm=2.5)

        if step % args.log_every == 0 or step == 1:
            elapsed = time.perf_counter() - t0
            vram = (torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
            print(
                f"[Stage2-SFT] step {step:5d}/{args.steps} | ce={step_ce:.4f} | rag_aux={step_rag:.4f} | "
                f"vram={vram:.0f}MB | {elapsed:.1f}s",
                flush=True,
            )

        if step % args.save_every == 0 or step == args.steps:
            payload = {
                "step": step,
                "config": cfg,
                "model_state_dict": model.state_dict(),
            }
            ckpt_path = save_dir / f"carousel_sft_{step:05d}.pt"
            torch.save(payload, ckpt_path)
            torch.save(payload, save_dir / "latest.pt")
            print(f"Saved Stage 2 checkpoint: {ckpt_path} (+ latest.pt)", flush=True)


if __name__ == "__main__":
    main()
