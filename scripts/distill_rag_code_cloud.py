"""Multi-Language RAG-Adaptation Distillation + SFT for Carousel-25M (RunPod RTX 4090).

Phase 1 (~20-25 min on RTX 4090):
  - Samples real DevDocs chunks evenly across ALL 8 stack domains:
    bash (Bash + Git), python, terraform, yaml_iac (Ansible + CloudFormation + CI),
    docker, sql (SQLite + PostgreSQL), rust, json (jq).
  - Runs `Qwen/Qwen2.5-Coder-7B-Instruct` in BF16 (batched) to generate clean
    `(real_doc_chunk, realistic_adaptation_question, working_adapted_code)` pairs
    where the question requires ADAPTING the doc (new resource/var names, flags)
    rather than word-for-word copying.
  - Saves pairs to `--out-jsonl` so the distilled dataset is reusable.

Phase 2 (~35-45 min on the same RTX 4090):
  - Frees Qwen from VRAM and fine-tunes Carousel-25M on:
      80% RAG-grounded multi-language doc-to-code adaptation (exact `chat.py` format)
      12% Direct coding Q&A (no doc wrapper, keeps standalone coding sharp)
       8% True cross-domain abstentions (only when doc is genuinely unrelated)
  - Saves final checkpoint to `--save-dir/latest.pt`.

Usage on RunPod RTX 4090 (~1.2 hrs total, ~$1.10):
  python scripts/distill_rag_code_cloud.py \
      --rag-db /workspace/coding_rag.db \
      --init-from /workspace/carousel25m_stage3_code_sft.pt \
      --tokenizer /workspace/tokenizer_8k.json \
      --num-pairs 4000 --steps 2500 \
      --save-dir /workspace/checkpoints/carousel25m_stage4_distill_rag
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import sqlite3
import time
from pathlib import Path

import torch

from carousel.losses import compute_carousel_loss
from carousel.model import Carousel25M
from carousel.optim import build_hybrid_optimizer
from carousel.tokenizer import EOS_ID, PAD_ID, ByteFallbackBPETokenizer
from carousel.train import get_device

IGNORE_INDEX = -100

# Built-in CloudFormation & GitHub Actions YAML reference patterns (supplements DevDocs `yaml_iac`)
EXTRA_YAML_DOCS: list[tuple[str, str, str]] = [
    (
        "yaml_iac",
        "cloudformation:s3-bucket",
        "AWS::S3::Bucket CloudFormation YAML: Properties include BucketName, VersioningConfiguration (Status: Enabled), BucketEncryption (ServerSideEncryptionConfiguration with SSEAlgorithm: AES256), and PublicAccessBlockConfiguration (BlockPublicAcls: true, BlockPublicPolicy: true, IgnorePublicAcls: true, RestrictPublicBuckets: true).",
    ),
    (
        "yaml_iac",
        "cloudformation:iam-role",
        "AWS::IAM::Role CloudFormation YAML: Requires AssumeRolePolicyDocument (Version: '2012-10-17', Statement with Effect: Allow, Principal: {Service: [lambda.amazonaws.com]}, Action: ['sts:AssumeRole']), ManagedPolicyArns, and inline Policies.",
    ),
    (
        "yaml_iac",
        "cloudformation:lambda-function",
        "AWS::Lambda::Function CloudFormation YAML: Properties include FunctionName, Runtime (python3.12), Handler (index.handler), Role (!GetAtt MyRole.Arn), Timeout, MemorySize, Environment (Variables map), and Code (ZipFile or S3Bucket/S3Key).",
    ),
    (
        "yaml_iac",
        "github-actions:ci-workflow",
        "GitHub Actions YAML (.github/workflows/ci.yml): Top-level keys `name`, `on` (push/pull_request with branches), and `jobs`. Each job specifies `runs-on: ubuntu-latest` and `steps` using `uses: actions/checkout@v4`, `uses: actions/setup-python@v5`, and `run:` shell blocks.",
    ),
    (
        "yaml_iac",
        "github-actions:matrix-cache",
        "GitHub Actions matrix & caching YAML: Use `strategy: matrix: python-version: ['3.11', '3.12']` and `uses: actions/cache@v4` with `path:` and `key: ${{ runner.os }}-pip-${{ hashFiles('**/requirements.txt') }}`.",
    ),
    (
        "yaml_iac",
        "gitlab-ci:pipeline",
        "GitLab CI YAML (.gitlab-ci.yml): Define `stages: [lint, test, deploy]`, per-job `stage:`, `image: python:3.12-slim`, `before_script:`, `script:`, `artifacts: paths:`, and `rules: - if: '$CI_COMMIT_BRANCH == \"main\"'`.",
    ),
]


@torch.no_grad()
def _clamp_bridge_norms_(model: torch.nn.Module, max_a_norm: float = 4.5, max_b_norm: float = 2.5) -> None:
    """Cap per-tick Frobenius norm of cyclic LoRA bridges B_t(A_t x)."""
    for name, p in model.named_parameters():
        if p.ndim == 3 and ("bridge_b" in name or "bridge_a" in name or "shared_a" in name):
            cap = max_b_norm if "bridge_b" in name else max_a_norm
            norms = p.float().flatten(1).norm(dim=1).clamp(min=1e-8)
            scale = (cap / norms).clamp(max=1.0).view(-1, 1, 1).to(p.dtype)
            p.mul_(scale)


def sample_balanced_docs(rag_db: str, num_samples: int, seed: int = 42) -> list[tuple[str, str, str]]:
    """Sample (domain, title, content) evenly across every language domain in SQLite."""
    rng = random.Random(seed)
    conn = sqlite3.connect(rag_db)
    rows = conn.execute(
        "SELECT domain, title, content FROM documents WHERE domain != 'cookbook' AND length(content) >= 180"
    ).fetchall()
    conn.close()

    by_domain: dict[str, list[tuple[str, str, str]]] = {}
    for dom, title, content in rows:
        by_domain.setdefault(dom, []).append((dom, title, content[:600].strip()))

    # Add CloudFormation & CI pipeline YAML reference docs into yaml_iac
    for dom, title, content in EXTRA_YAML_DOCS:
        by_domain.setdefault(dom, []).extend([(dom, title, content)] * 25)

    domains = sorted(by_domain.keys())
    if not domains:
        raise RuntimeError(f"No reference docs found in {rag_db}")

    for d in domains:
        rng.shuffle(by_domain[d])

    sampled: list[tuple[str, str, str]] = []
    ptrs = {d: 0 for d in domains}
    while len(sampled) < num_samples:
        for d in domains:
            pool = by_domain[d]
            sampled.append(pool[ptrs[d] % len(pool)])
            ptrs[d] += 1
            if len(sampled) >= num_samples:
                break
    rng.shuffle(sampled)
    return sampled


def _parse_teacher_output(text: str) -> tuple[str, str] | None:
    """Parse `QUESTION: ... ANSWER: ...` from Qwen2.5-Coder-7B output."""
    m = re.search(r"QUESTION:\s*(.+?)\s*ANSWER:\s*(.+)", text, flags=re.DOTALL | re.IGNORECASE)
    if not m:
        return None
    q = m.group(1).strip()
    a = m.group(2).strip()
    if len(q) < 12 or len(a) < 12:
        return None
    return q[:300], a[:1400]


@torch.no_grad()
def generate_distilled_dataset(
    rag_db: str,
    out_jsonl: Path,
    teacher_id: str,
    num_pairs: int,
    gen_batch_size: int,
    seed: int,
    device: torch.device,
) -> list[dict[str, str]]:
    """Phase 1: Generate clean multi-language RAG-adaptation pairs with Qwen2.5-Coder-7B-Instruct."""
    if out_jsonl.exists():
        existing = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(existing) >= num_pairs:
            print(f"[Phase 1] Reusing {len(existing):,} existing distilled pairs from {out_jsonl}", flush=True)
            return existing

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[Phase 1] Sampling {num_pairs:,} balanced multi-language docs from {rag_db}...", flush=True)
    docs = sample_balanced_docs(rag_db, num_pairs, seed=seed)

    print(f"[Phase 1] Loading teacher {teacher_id} in BF16 on {device}...", flush=True)
    t_tok = AutoTokenizer.from_pretrained(teacher_id, padding_side="left")
    if t_tok.pad_token_id is None:
        t_tok.pad_token = t_tok.eos_token
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    t_model = AutoModelForCausalLM.from_pretrained(teacher_id, dtype=dtype).to(device).eval()

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    pairs: list[dict[str, str]] = []
    t0 = time.perf_counter()

    sys_msg = (
        "You create high-quality, concise coding training pairs grounded in reference documentation. "
        "Given a documentation excerpt, write ONE realistic developer question that requires ADAPTING "
        "the documented syntax/concept to specific custom names or parameters (never copy verbatim), "
        "followed by a concise, working code answer grounded in the excerpt.\n"
        "Output EXACTLY in this format:\n"
        "QUESTION: <realistic developer question>\n"
        "ANSWER: <short explanation + working fenced code block>"
    )

    for start in range(0, len(docs), gen_batch_size):
        batch = docs[start : start + gen_batch_size]
        prompts = []
        for dom, title, content in batch:
            user_msg = f"Domain: {dom}\nTitle: {title}\nDocumentation:\n{content}"
            msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
            prompts.append(t_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

        enc = t_tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        gen = t_model.generate(
            **enc,
            max_new_tokens=260,
            do_sample=True,
            temperature=0.4,
            top_p=0.9,
            pad_token_id=t_tok.pad_token_id,
        )
        prompt_len = enc["input_ids"].shape[1]
        decoded = t_tok.batch_decode(gen[:, prompt_len:], skip_special_tokens=True)

        with out_jsonl.open("a", encoding="utf-8") as f:
            for (dom, title, content), raw in zip(batch, decoded):
                parsed = _parse_teacher_output(raw)
                if parsed is None:
                    continue
                q, a = parsed
                rec = {"domain": dom, "title": title, "doc": content, "question": q, "answer": a}
                pairs.append(rec)
                f.write(json.dumps(rec) + "\n")

        if (start + gen_batch_size) % (gen_batch_size * 10) == 0 or start + gen_batch_size >= len(docs):
            elapsed = time.perf_counter() - t0
            rate = len(pairs) / max(elapsed, 1e-6)
            print(
                f"[Phase 1] Generated {len(pairs):,}/{len(docs):,} valid pairs ({rate:.1f} pairs/s, {elapsed:.0f}s)",
                flush=True,
            )

    del t_model, t_tok
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[Phase 1] Done! Saved {len(pairs):,} distilled pairs -> {out_jsonl}", flush=True)
    return pairs


def _encode_qa(tokenizer: ByteFallbackBPETokenizer, prompt: str, answer: str, seq_len: int) -> dict[str, torch.Tensor]:
    p_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
    a_ids = tokenizer.encode(answer, add_bos=False, add_eos=True)
    max_p = max(16, seq_len - len(a_ids))
    if len(p_ids) > max_p:
        p_ids = p_ids[-max_p:]
    full = (p_ids + a_ids)[: seq_len + 1]
    if len(full) < seq_len + 1:
        full = full + [PAD_ID] * (seq_len + 1 - len(full))
    x = torch.tensor(full[:-1], dtype=torch.long)
    y = torch.tensor(full[1:], dtype=torch.long)
    prompt_len = min(len(p_ids), seq_len)
    y[: max(prompt_len - 1, 0)] = IGNORE_INDEX
    y[y == PAD_ID] = IGNORE_INDEX
    return {"input_ids": x, "targets": y}


_GREETING_PAIRS: list[tuple[str, str]] = [
    ("hi", "Hello! How can I help you with your code or infrastructure today?"),
    ("hello", "Hi there! What are you working on today?"),
    ("hey", "Hey! Let me know what coding or DevOps task you need help with."),
    ("how are you?", "I'm doing great and ready to help! What can I assist you with?"),
    ("who are you?", "I'm Carousel-25M, a compact cyclic-memory coding assistant backed by local documentation RAG."),
    ("what can you do?", "I can help with Python, Bash, Terraform, Ansible/CloudFormation/CI YAML, Docker, SQL, Rust, and jq using your local documentation."),
    ("thanks", "You're welcome! Let me know if you need anything else."),
    ("thank you", "Happy to help! Feel free to ask another question anytime."),
]


def _load_english_chat_replay(limit: int = 1000) -> list[tuple[str, str]]:
    """Stream clean plain-English conversational pairs from UltraChat to prevent catastrophic forgetting."""
    from datasets import load_dataset

    out: list[tuple[str, str]] = list(_GREETING_PAIRS) * 8
    try:
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
        for row in ds:
            msgs = row.get("messages") or []
            if len(msgs) < 2:
                continue
            u = (msgs[0].get("content") or "").strip()[:500]
            a = (msgs[1].get("content") or "").strip()[:900]
            if u and a:
                out.append((u, a))
            if len(out) >= limit:
                break
    except Exception as exc:
        print(f"[WARN] Could not load UltraChat replay ({exc}); using built-in greetings only.", flush=True)
    return out


def train_student_sft(
    pairs: list[dict[str, str]],
    init_from: str,
    tokenizer_path: str,
    save_dir: Path,
    steps: int,
    seq_len: int,
    batch_size: int,
    grad_accum: int,
    lr_muon: float,
    lr_adamw: float,
    weight_decay: float,
    save_every: int,
    log_every: int,
    seed: int,
    device: torch.device,
) -> None:
    """Phase 2: Fine-tune Carousel-25M on multi-language RAG-adaptation pairs."""
    rng = random.Random(seed)
    torch.manual_seed(seed)

    tok = ByteFallbackBPETokenizer.load(tokenizer_path)
    ckpt = torch.load(init_from, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = Carousel25M(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"[Phase 2] Loaded {init_from} ({model.parameter_breakdown()['total']/1e6:.2f}M params) on {device}", flush=True)

    optimizer = build_hybrid_optimizer(model, lr_muon=lr_muon, lr_adamw=lr_adamw, weight_decay=weight_decay)
    save_dir.mkdir(parents=True, exist_ok=True)
    tok.save(save_dir / "tokenizer.json")

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    use_amp = device.type == "cuda" and amp_dtype != torch.float32
    chat_replay = _load_english_chat_replay(limit=1000)
    print(f"[Phase 2] Loaded {len(chat_replay):,} plain-English & greeting replay pairs", flush=True)
    t0 = time.perf_counter()
    model.train()

    def sample_item() -> dict[str, torch.Tensor]:
        r = rng.random()
        rec = rng.choice(pairs)
        if r < 0.65:
            # Grounded multi-language doc-to-code adaptation (exact chat.py prompt format)
            ctx = f"{rec['title']}: {rec['doc'][:450]}"
            prompt = f"Q: Using the following documentation:\n{ctx}\n\nAnswer this question: {rec['question']} <ans> "
            ans = rec["answer"]
        elif r < 0.80:
            # Plain English conversation & greetings replay (prevents catastrophic forgetting like "hi" -> "a = [1, 2, 3]")
            u_msg, a_msg = rng.choice(chat_replay)
            prompt = f"Q: {u_msg} <ans> "
            ans = a_msg
        elif r < 0.92:
            # Direct standalone coding Q&A
            prompt = f"Q: {rec['question']} <ans> "
            ans = rec["answer"]
        else:
            # True cross-domain abstention (8% only, prevents over-abstaining on real hits!)
            other = rng.choice(pairs)
            tries = 0
            while other["domain"] == rec["domain"] and tries < 8:
                other = rng.choice(pairs)
                tries += 1
            ctx = f"{other['title']}: {other['doc'][:450]}"
            prompt = f"Q: Using the following documentation:\n{ctx}\n\nAnswer this question: {rec['question']} <ans> "
            ans = "The provided documentation does not contain the answer to that question."
        return _encode_qa(tok, prompt, ans, seq_len)

    for step in range(1, steps + 1):
        if step <= 100:
            scale = step / 100.0
        else:
            prog = (step - 100) / max(steps - 100, 1)
            scale = 0.1 + 0.45 * (1.0 + math.cos(math.pi * prog))
        optimizer.set_lr_scale(scale)
        optimizer.zero_grad(set_to_none=True)

        step_ce = 0.0
        skipped = False
        for _ in range(grad_accum):
            batch_items = [sample_item() for _ in range(batch_size)]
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
                scaled_loss = loss_bd.total / grad_accum

            if not torch.isfinite(scaled_loss):
                skipped = True
                break
            scaled_loss.backward()
            step_ce += loss_bd.ce / grad_accum

        if skipped:
            print(f"[WARN] [Stage4-DistillRAG] step {step:5d}/{steps} skipped (non-finite loss)", flush=True)
            optimizer.zero_grad(set_to_none=True)
            continue
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(grad_norm):
            print(f"[WARN] [Stage4-DistillRAG] step {step:5d}/{steps} skipped (non-finite grad_norm)", flush=True)
            optimizer.zero_grad(set_to_none=True)
            continue
        optimizer.step()
        _clamp_bridge_norms_(model, max_a_norm=4.5, max_b_norm=2.5)

        if step % log_every == 0 or step == 1:
            elapsed = time.perf_counter() - t0
            vram = (torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
            print(
                f"[Stage4-DistillRAG] step {step:5d}/{steps} | ce={step_ce:.4f} | vram={vram:.0f}MB | {elapsed:.1f}s",
                flush=True,
            )

        if step % save_every == 0 or step == steps:
            payload = {"step": step, "config": cfg, "model_state_dict": model.state_dict()}
            ckpt_path = save_dir / f"carousel_distill_rag_{step:05d}.pt"
            torch.save(payload, ckpt_path)
            torch.save(payload, save_dir / "latest.pt")
            print(f"Saved Stage 4 checkpoint: {ckpt_path} (+ latest.pt)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Language Qwen2.5-Coder-7B RAG Distillation + SFT")
    parser.add_argument("--rag-db", type=str, required=True, help="Path to coding_rag.db (pure DevDocs)")
    parser.add_argument("--init-from", type=str, required=True, help="Carousel-25M checkpoint to fine-tune")
    parser.add_argument("--tokenizer", type=str, required=True, help="Path to tokenizer_8k.json")
    parser.add_argument("--teacher", type=str, default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--num-pairs", type=int, default=4000, help="Distilled multi-language pairs to generate")
    parser.add_argument("--gen-batch-size", type=int, default=16, help="Teacher generation batch size (16 fits 24GB 4090)")
    parser.add_argument("--out-jsonl", type=str, default="/workspace/distilled_rag_code.jsonl")
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr-muon", type=float, default=2e-4)
    parser.add_argument("--lr-adamw", type=float, default=8e-5)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--save-dir", type=str, default="/workspace/checkpoints/carousel25m_stage4_distill_rag")
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=777)
    args = parser.parse_args()

    device = get_device()
    pairs = generate_distilled_dataset(
        rag_db=args.rag_db,
        out_jsonl=Path(args.out_jsonl),
        teacher_id=args.teacher,
        num_pairs=args.num_pairs,
        gen_batch_size=args.gen_batch_size,
        seed=args.seed,
        device=device,
    )
    train_student_sft(
        pairs=pairs,
        init_from=args.init_from,
        tokenizer_path=args.tokenizer,
        save_dir=Path(args.save_dir),
        steps=args.steps,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr_muon=args.lr_muon,
        lr_adamw=args.lr_adamw,
        weight_decay=args.weight_decay,
        save_every=args.save_every,
        log_every=args.log_every,
        seed=args.seed,
        device=device,
    )
    print("=== STAGE 4 DISTILLATION + RAG-ADAPTATION SFT COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
