"""Stage 3 Coding + RAG-Grounded SFT for Carousel-25M (RunPod RTX 4090 or local GPU).

Continues from Stage 2 SFT (`carousel25m_stage2_sft.pt`) and trains on 100% open,
ungated coding instruction datasets + RAG-grounded code synthesis & abstention:
  - 35% iamtarun/python_code_instructions_18k_alpaca (clean Python Q&A)
  - 25% sahil2801/CodeAlpaca-20k (multi-language: Python, Bash, SQL, etc.)
  - 25% nickrosh/Evol-Instruct-Code-80k-v1 (diverse coding tasks)
  - 15% RAG-grounded doc-to-code + irrelevant-doc abstention (matching `chat.py` format)

Usage on RunPod RTX 4090 (~3,000 steps, ~1.5h, ~$1.35):
  python scripts/sft_code_cloud.py \
      --init-from /workspace/carousel25m_stage2_sft.pt \
      --tokenizer /workspace/tokenizer_8k.json \
      --steps 3000 --batch-size 8 --grad-accum 4 --seq-len 1024 \
      --save-dir /workspace/checkpoints/carousel25m_stage3_code_sft
"""

from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path
from typing import Iterator

import torch

from carousel.losses import compute_carousel_loss
from carousel.model import Carousel25M
from carousel.optim import build_hybrid_optimizer
from carousel.tokenizer import EOS_ID, PAD_ID, ByteFallbackBPETokenizer
from carousel.train import get_device

IGNORE_INDEX = -100


@torch.no_grad()
def _clamp_bridge_norms_(model: torch.nn.Module, max_a_norm: float = 4.5, max_b_norm: float = 2.5) -> None:
    """Cap per-tick Frobenius norm of cyclic LoRA bridges B_t(A_t x) to prevent explosion."""
    for name, p in model.named_parameters():
        if p.ndim == 3 and ("bridge_b" in name or "bridge_a" in name or "shared_a" in name):
            cap = max_b_norm if "bridge_b" in name else max_a_norm
            norms = p.float().flatten(1).norm(dim=1).clamp(min=1e-8)
            scale = (cap / norms).clamp(max=1.0).view(-1, 1, 1).to(p.dtype)
            p.mul_(scale)


def _encode_qa_pair(
    tokenizer: ByteFallbackBPETokenizer,
    prompt: str,
    answer: str,
    seq_len: int,
) -> dict[str, torch.Tensor]:
    p_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
    a_ids = tokenizer.encode(answer, add_bos=False, add_eos=True) if answer else [EOS_ID]

    max_p = max(16, seq_len - len(a_ids))
    if len(p_ids) > max_p:
        p_ids = p_ids[-max_p:]

    full = (p_ids + a_ids)[: seq_len + 1]
    if len(full) < seq_len + 1:
        full = full + [PAD_ID] * (seq_len + 1 - len(full))

    x = torch.tensor(full[:-1], dtype=torch.long)
    y = torch.tensor(full[1:], dtype=torch.long)

    # Mask prompt & padding tokens so loss is computed ONLY on assistant code/answer tokens
    prompt_len = min(len(p_ids), seq_len)
    y[: max(prompt_len - 1, 0)] = IGNORE_INDEX
    y[y == PAD_ID] = IGNORE_INDEX
    return {"input_ids": x, "targets": y}


_RAG_SNIPPETS: list[tuple[str, str, str]] = [
    (
        "sqlite:foreignkeys: Foreign key constraints are disabled by default in SQLite. To enable them, run: PRAGMA foreign_keys = ON;",
        "How do I enable foreign keys in SQLite?",
        "Run the following SQLite pragma statement after opening your connection:\n\n```sql\nPRAGMA foreign_keys = ON;\n```",
    ),
    (
        "bash:string: To reverse a string variable in bash, pipe it to rev: echo \"$str\" | rev",
        "Write a line of bash to reverse a string variable",
        "```bash\necho \"$str\" | rev\n```",
    ),
    (
        "python:str: Python strings support slicing with step -1 to reverse a string: s[::-1]",
        "Write a Python function to reverse a string",
        "```python\ndef reverse_string(s: str) -> str:\n    return s[::-1]\n```",
    ),
    (
        "terraform:lifecycle: The prevent_destroy meta-argument in a lifecycle block causes Terraform to reject any plan that would destroy the resource.",
        "How do I stop Terraform from deleting a resource?",
        "Add a `lifecycle` block with `prevent_destroy = true` inside the resource:\n\n```hcl\nresource \"aws_db_instance\" \"main\" {\n  lifecycle {\n    prevent_destroy = true\n  }\n}\n```",
    ),
    (
        "docker:builder: Multi-stage builds use COPY --from=<stage> <src> <dest> to copy artifacts from an earlier build stage.",
        "How do I copy files from a previous stage in a Dockerfile?",
        "Use `COPY --from=<stage_name>` in your second stage:\n\n```dockerfile\nCOPY --from=builder /app/dist /app/dist\n```",
    ),
    (
        "jq:filters: Use jq '.items[] | .name' to extract the name field from every element in the items array.",
        "How do I extract the name field from each item in a JSON array using jq?",
        "```bash\njq '.items[] | .name' data.json\n```",
    ),
]


def _random_rag_code_example(rng: random.Random) -> tuple[str, str]:
    """Generate either a grounded doc-to-code pair OR an irrelevant-doc abstention pair."""
    if rng.random() < 0.25:
        # Teach abstention when retrieved doc is unrelated to the question
        doc_a, _, _ = rng.choice(_RAG_SNIPPETS)
        _, q_b, _ = rng.choice(_RAG_SNIPPETS)
        while q_b.lower().split()[0] == doc_a.lower().split(":")[0]:
            _, q_b, _ = rng.choice(_RAG_SNIPPETS)
        prompt = f"Q: Using the following documentation:\n{doc_a}\n\nAnswer this question: {q_b} <ans> "
        ans = "The provided documentation does not contain the answer to that question."
        return prompt, ans

    if rng.random() < 0.5:
        doc, q, ans = rng.choice(_RAG_SNIPPETS)
        prompt = f"Q: Using the following documentation:\n{doc}\n\nAnswer this question: {q} <ans> "
        return prompt, ans

    # Dynamic 2-hop unseen API doc-to-code in chat.py format
    root = rng.choice(["atlas", "nova", "pulse", "orbit", "beacon", "prism", "flux", "nexus", "ridge", "cedar"])
    ver = rng.choice(["v1", "v2", "v3"])
    method = rng.choice(["GET", "POST", "PUT", "DELETE"])
    prof = f"prof_{rng.randint(10, 999)}"
    scope = f"sc_{rng.randint(10, 99)}"
    header = f"X-{root.capitalize()}-Token"
    doc = (
        f"Service svc_{root} uses {method} /{ver}/{root} via call_{root} with auth={prof}.\n"
        f"Auth profile {prof} requires header {header} and scope={scope}."
    )
    q = f"Write a Python call for service svc_{root} using its documented method, path, header, and scope."
    ans = f"```python\ncall_{root}(method='{method}', path='/{ver}/{root}', header='{header}', scope='{scope}')\n```"
    prompt = f"Q: Using the following documentation:\n{doc}\n\nAnswer this question: {q} <ans> "
    return prompt, ans


def stream_code_sft_examples(
    tokenizer: ByteFallbackBPETokenizer,
    seq_len: int,
    seed: int = 42,
) -> Iterator[dict[str, torch.Tensor]]:
    """Stream formatted, strictly masked coding SFT examples from 3 ungated HF datasets + RAG."""
    from datasets import load_dataset

    rng = random.Random(seed)
    py_it = iter(load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True))
    alp_it = iter(load_dataset("sahil2801/CodeAlpaca-20k", split="train", streaming=True))
    evol_it = iter(load_dataset("nickrosh/Evol-Instruct-Code-80k-v1", split="train", streaming=True))

    while True:
        choice = rng.choices(["py18k", "codealpaca", "evol80k", "rag_code"], weights=[0.35, 0.25, 0.25, 0.15], k=1)[0]

        if choice == "py18k":
            try:
                row = next(py_it)
            except StopIteration:
                py_it = iter(load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True))
                row = next(py_it)
            inst = (row.get("instruction") or "").strip()
            inp = (row.get("input") or "").strip()
            out = (row.get("output") or "").strip()
            if not inst or not out:
                continue
            q = f"{inst}\nInput: {inp}" if inp else inst
            prompt = f"Q: {q[:1200]} <ans> "
            ans = out[:1800]

        elif choice == "codealpaca":
            try:
                row = next(alp_it)
            except StopIteration:
                alp_it = iter(load_dataset("sahil2801/CodeAlpaca-20k", split="train", streaming=True))
                row = next(alp_it)
            inst = (row.get("instruction") or "").strip()
            inp = (row.get("input") or "").strip()
            out = (row.get("output") or "").strip()
            if not inst or not out:
                continue
            q = f"{inst}\nInput: {inp}" if inp else inst
            prompt = f"Q: {q[:1200]} <ans> "
            ans = out[:1800]

        elif choice == "evol80k":
            try:
                row = next(evol_it)
            except StopIteration:
                evol_it = iter(load_dataset("nickrosh/Evol-Instruct-Code-80k-v1", split="train", streaming=True))
                row = next(evol_it)
            inst = (row.get("instruction") or "").strip()
            out = (row.get("output") or "").strip()
            if not inst or not out:
                continue
            prompt = f"Q: {inst[:1200]} <ans> "
            ans = out[:1800]

        else:
            prompt, ans = _random_rag_code_example(rng)

        yield _encode_qa_pair(tokenizer, prompt, ans, seq_len)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 Coding + RAG SFT for Carousel-25M")
    parser.add_argument("--init-from", type=str, required=True, help="Stage 2 (or Stage 1) checkpoint (.pt)")
    parser.add_argument("--tokenizer", type=str, required=True, help="Path to tokenizer_8k.json")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr-muon", type=float, default=2e-4)
    parser.add_argument("--lr-adamw", type=float, default=8e-5)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--save-dir", type=str, default="checkpoints/carousel25m_stage3_code_sft")
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    device = get_device()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    tok = ByteFallbackBPETokenizer.load(args.tokenizer)
    ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = Carousel25M(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"Loaded {args.init_from} ({model.parameter_breakdown()['total']/1e6:.2f}M params) on {device}", flush=True)

    optimizer = build_hybrid_optimizer(model, lr_muon=args.lr_muon, lr_adamw=args.lr_adamw, weight_decay=args.weight_decay)
    stream = stream_code_sft_examples(tok, seq_len=args.seq_len, seed=args.seed)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    tok.save(save_dir / "tokenizer.json")

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    use_amp = device.type == "cuda" and amp_dtype != torch.float32
    t0 = time.perf_counter()
    model.train()

    for step in range(1, args.steps + 1):
        if step <= 100:
            scale = step / 100.0
        else:
            prog = (step - 100) / max(args.steps - 100, 1)
            scale = 0.1 + 0.45 * (1.0 + math.cos(math.pi * prog))
        optimizer.set_lr_scale(scale)
        optimizer.zero_grad(set_to_none=True)

        step_ce = 0.0
        skipped = False

        for _ in range(args.grad_accum):
            batch_items = [next(stream) for _ in range(args.batch_size)]
            input_ids = torch.stack([b["input_ids"] for b in batch_items]).to(device, non_blocking=True)
            targets = torch.stack([b["targets"] for b in batch_items]).to(device, non_blocking=True)
            prompt_mask = (targets == IGNORE_INDEX) & (input_ids != PAD_ID)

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
                    step=step + 5000,
                    ignore_index=IGNORE_INDEX,
                    lambda_distill=0.1,
                    lambda_bal=0.05,
                    lambda_sparse=0.01,
                    sparsity_warmup_steps=0,
                    lambda_rag=0.0,
                )
                scaled_loss = loss_bd.total / args.grad_accum

            if not torch.isfinite(scaled_loss):
                skipped = True
                break
            scaled_loss.backward()
            step_ce += loss_bd.ce / args.grad_accum

        if skipped:
            print(f"[WARN] [Stage3-CodeSFT] step {step:5d}/{args.steps} skipped (non-finite loss)", flush=True)
            optimizer.zero_grad(set_to_none=True)
            continue
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(grad_norm):
            print(f"[WARN] [Stage3-CodeSFT] step {step:5d}/{args.steps} skipped (non-finite grad_norm)", flush=True)
            optimizer.zero_grad(set_to_none=True)
            continue
        optimizer.step()
        _clamp_bridge_norms_(model, max_a_norm=4.5, max_b_norm=2.5)

        if step % args.log_every == 0 or step == 1:
            elapsed = time.perf_counter() - t0
            vram = (torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
            print(
                f"[Stage3-CodeSFT] step {step:5d}/{args.steps} | ce={step_ce:.4f} | vram={vram:.0f}MB | {elapsed:.1f}s",
                flush=True,
            )

        if step % args.save_every == 0 or step == args.steps:
            payload = {
                "step": step,
                "config": cfg,
                "model_state_dict": model.state_dict(),
            }
            ckpt_path = save_dir / f"carousel_code_sft_{step:05d}.pt"
            torch.save(payload, ckpt_path)
            torch.save(payload, save_dir / "latest.pt")
            print(f"Saved Stage 3 checkpoint: {ckpt_path} (+ latest.pt)", flush=True)


if __name__ == "__main__":
    main()
