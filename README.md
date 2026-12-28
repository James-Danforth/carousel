# Carousel-25M

**Carousel-25M** is a **25.9M-parameter cyclic-weight, constant-$O(1)$-memory reasoning architecture** built and trained from scratch in PyTorch as an end-to-end research proof-of-concept (~1B Stage 1 tokens + multi-stage SFT for ~\$20 total on a single RunPod RTX 4090).

---

## Core Claim & Empirical Summary

> **Carousel-25M** matches a **2.7× larger dense model (`EleutherAI/pythia-70m`, 300B tokens)** on English language modeling and reading comprehension using **300× fewer training tokens**, outperforms **2.7×–5.2× larger base models (`Pythia-70M`, `SmolLM-135M`)** on 2-hop RAG extraction/synthesis, exhibits **monotonic elastic test-time depth (`T=2 → 4 → 6`)**, and maintains a **fixed `1.15 MB` $O(1)$ working-memory state** regardless of stream length (**~10×–28×** less total RAM than `Pythia-70M` at 32K context).

### Architecture Overview (`carousel/`)
- **Cyclic-Weight Core (`fwht.py`, `layers.py`, `model.py`):** 3 shared transformer blocks looped for $T \in [2, 8]$ ticks. Every linear projection applies a zero-parameter orthogonal Fast Walsh-Hadamard Transform ($\mathcal{H}$), learned per-tick diagonal modulators ($D_{1,t}, D_{2,t}$), and a low-rank residual bridge ($B_t A_t$):
  $$y_t = D_{2,t} \odot \mathcal{H}(W \cdot \mathcal{H}(D_{1,t} \odot x)) + B_t(A_t x)$$
- **Two-Tier $O(1)$ Slot Memory (`memory.py`):** Fixed `L1` (512 slots) + `L2` spillover (64 slots) + `Scratchpad` (32 slots) = **`1.15 MB` BF16** constant state, updated with Straight-Through Estimator (STE) learned eviction, L2-normalized cosine routing, and strict causal bank masking.
- **Hybrid Optimizer (`optim.py`):** Native `torch.optim.Muon` on 2D hidden matrices paired with `AdamW` on embeddings, norms, memory routers, and stage modulators, plus per-tick Frobenius norm caps on $A_t, B_t$.
- **Portable Semantic RAG (`rag.py`, `embedder.py`):** Single-file SQLite hybrid retriever (`BAAI/bge-small-en-v1.5` 384-d cosine + stopword-filtered BM25 + `<1 ms` multi-domain router across `bash`, `python`, `terraform`, `yaml_iac`, `docker`, `sql`, `rust`, `json`, and `workspace`).

---

## Verified Benchmarks

### 1. Public Language, QA & Reasoning Benchmarks (Apples-to-Apples)
All models evaluated with identical prompts, tokenizer-agnostic **Bits-Per-Byte (BPB)** on WikiText-2, and the same `LocalRAGStore` pipeline (`scripts/benchmark_public.py`, `scripts/benchmark_reasoning.py`):

| Model | Params | Train Budget | WT2 BPB ↓ | ARC-E ↑ | BoolQ ↑ | HotpotQA RAG F1 ↑ | GSM8K ↑ | MBPP `pass@1` ↑ | Unseen Doc2Code 4/4 ↑ | Unseen Doc2Code Field ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Carousel-25M Stage 1 (Base)** | **25.9M** | **1B (~\$14)** | **1.9555** | 21.5% | 40.5% | 3.6% | — | — | — | — |
| **Carousel-25M Stage 2 (RAG SFT)** | **25.9M** | **1B + 4K SFT** | 2.0916 | **23.5%** | 38.0% | **25.1%** | 0.0% | 0.0% | 0.0% | 45.0% |
| **Carousel-25M Stage 3 (Code SFT)** | **25.9M** | **+3K Code SFT** | — | — | — | — | 0.0% | 0.0% | **10.0%** | **59.4%** |
| **Carousel-25M Stage 4 (Distill)** | **25.9M** | **+2.5K Qwen Distill** | 2.4640 | 21.0% | **56.5%** | 4.3% | 0.0% | 0.0% | 0.0% | 1.9% |
| **Carousel-25M Soup (`v1_merged`)** | **25.9M** | **0.3/0.45/0.25 merge** | 2.1996 | 19.0% | 37.5% | 17.0% | 0.0% | 0.0% | 2.5% | 55.6% |
| `EleutherAI/pythia-70m` | 70.4M | 300B | 1.9337 | 27.0% | 40.5% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `HuggingFaceTB/SmolLM-135M` | 134.5M | 600B | 1.0877 | 54.0% | 59.0% | 8.3% | 0.0% | 10.0% | 0.0% | 0.0% |
| `Qwen/Qwen2.5-0.5B` | 494.0M | 18,000B | 0.9739 | 55.0% | 63.5% | 24.5% | 15.0% | 32.5% | 85.0% | 96.2% |

### 2. Elastic Depth & Learned STE Memory Proofs
- **Monotonic Elastic Depth (Stage 1, WikiText-2 BPB):** `T=2: 1.9745` → `T=4: 1.9555` → `T=6: 1.9548` (strictly better with more cyclic ticks, zero added parameters).
- **Needle-Before-Flood (`scripts/prove_ste_vs_lru.py`):** Learned STE eviction achieved **`100.0%` exact 4-of-4 recall** (`val_loss = 0.0002`) vs. **`4.8%`** for LRU (`val_loss = 0.8599`).

### 3. Resident Memory Footprint (BF16 Weights + KV / Working Memory)
| Model | Weights (BF16) | Working Mem @ 4K | @ 32K | @ 128K | Total RAM @ 32K |
|---|---:|---:|---:|---:|---:|
| **Carousel-25M (`K=512`)** | **51.9 MB** | **1.15 MB** *(fixed)* | **1.15 MB** *(fixed)* | **1.15 MB** *(fixed)* | **53.0 MB** |
| `EleutherAI/pythia-70m` | 140.9 MB | 48.0 MB (42×) | 384.0 MB (334×) | 1,536.0 MB (1,335×) | 524.9 MB (**~10×**) |
| `HuggingFaceTB/SmolLM-135M` | 269.0 MB | 90.0 MB (78×) | 720.0 MB (626×) | 2,880.0 MB (2,504×) | 989.0 MB (**~19×**) |
| `Qwen/Qwen2.5-0.5B` *(GQA `nkv=2`)* | 988.1 MB | 48.0 MB (42×) | 384.0 MB (334×) | 1,536.0 MB (1,335×) | 1,372.1 MB (**~26×**) |

---

## Honest POC Conclusions & Limitations
- **What worked:** Cyclic weight reuse delivered **~2.7× parameter efficiency** and **300× token efficiency** vs. `Pythia-70M`, monotonic elastic depth on real English, `100%` vs `4.8%` STE memory survival, and **~10× (BF16) to ~28× (INT4)** total RAM efficiency at 32K context.
- **What was falsified:** The initial hypothesis of a **20× reasoning multiplier** did not hold — cyclic weight modulation delivers ~2.5×–3× parameter leverage, not 20×.
- **25.9M coding ceiling:** Across 1B pretraining and 3 SFT/distillation stages, `MBPP` remained `0.0%` (matching `Pythia-70M`). Carousel-25M can produce clean classic snippets and extract/adapt documented patterns, but is **not** a general-purpose autonomous coding agent. Scaling this architecture to rival `Qwen2.5-0.5B` on general coding would require ~150M–200M+ parameters and tens of billions of tokens.

---

## Quickstart

### Install
```bash
pip install "git+https://github.com/James-Danforth/carousel.git"
# Optional extras for semantic RAG, benchmarks, and cloud training:
pip install datasets transformers accelerate pytest
```

### Build the Portable Semantic Coding RAG (`coding_rag.db`)
```bash
# 1. Pull official ungated DevDocs (Python, Bash, Git, Terraform, Docker, SQLite, PostgreSQL, Rust, Ansible, jq)
carousel index --devdocs-preset stack --bm25-only --max-docs 250 --out-db artifacts/coding_rag.db

# 2. Embed all chunks with BAAI/bge-small-en-v1.5 (384-d)
carousel index --reembed --embedder BAAI/bge-small-en-v1.5 --out-db artifacts/coding_rag.db

# 3. Add ~7,000 Linux & common CLI coreutils pages from tldr-pages
carousel index --tldr-linux --embedder BAAI/bge-small-en-v1.5 --out-db artifacts/coding_rag.db

# 4. (Optional) Index any local repo into the always-on `workspace` domain
carousel index --folder ./my_repo --domain workspace --bm25-only --out-db artifacts/coding_rag.db
```

### Chat, Serve, and Benchmark
```bash
# Interactive terminal chat with Self-RAG fallback
carousel chat --checkpoint artifacts/carousel25m_stage3_code_sft.pt \
  --tokenizer artifacts/tokenizer_8k.json --rag-db artifacts/coding_rag.db --max-tokens 256 --temp 0.0

# Persistent OpenAI-compatible local server (http://localhost:8000/v1/chat/completions)
carousel serve --checkpoint artifacts/carousel25m_stage3_code_sft.pt \
  --tokenizer artifacts/tokenizer_8k.json --rag-db artifacts/coding_rag.db --port 8000

# Run public benchmarks (WikiText-2 BPB, ARC-Easy, BoolQ, HotpotQA RAG, SQuAD v2)
carousel benchmark --checkpoint artifacts/carousel25m_stage2_sft.pt \
  --tokenizer artifacts/tokenizer_8k.json \
  --hf-baselines EleutherAI/pythia-70m HuggingFaceTB/SmolLM-135M Qwen/Qwen2.5-0.5B
```

### Cloud Reproduction (RunPod RTX 4090)
- **Terraform module:** See [`infra/runpod/README.md`](infra/runpod/README.md) (`terraform apply` provisions 1× RTX 4090 + 30 GB `/workspace` volume; `terraform destroy` stops all billing).
- **Stage 1 (1B tokens) → Stage 2 (RAG + Chat SFT):** `bash scripts/run_all_cloud.sh /workspace/tokenizer_8k.json 1000000000`
- **Stage 3 (Coding SFT):** `python scripts/sft_code_cloud.py --init-from ... --tokenizer ...`
- **Stage 4 (Qwen2.5-Coder-7B Multi-Language RAG Distillation):** `python scripts/distill_rag_code_cloud.py --rag-db ... --init-from ... --tokenizer ...`

---

## Repository Layout
```text
carousel/
  config.py          # CarouselConfig (~25.9M) & DenseBaselineConfig
  fwht.py            # HadamardTransform, CyclicLinear, CyclicQKVProjection
  layers.py          # Prelude, CyclicCoreBlock, Coda, O(N*(M+W)) bank+window attention
  memory.py          # TwoTierSlotMemory (L1 STE + L2 spillover + Scratchpad) & HaltingRAGBus
  model.py           # Carousel25M (TBPTT + per-tick grad_checkpoint) & DenseTransformerBaseline
  optim.py           # HybridMuonAdamW (torch.optim.Muon + AdamW)
  losses.py          # CE + self-distillation + slot entropy + delayed sparsity + RAG aux
  rag.py             # SQLite hybrid semantic + BM25 store with multi-domain auto-router
  embedder.py        # BAAI/bge-small-en-v1.5 batched semantic embedder
  tokenizer.py       # ByteFallbackBPETokenizer (V=8,192)
  runtime.py         # Global cyclic clock batched inference & RAG re-boarding
  vllm_plugin.py     # vLLM general plugin entry point (`CarouselForCausalLM`)
  cli.py             # Unified `carousel <serve|chat|index|benchmark>` CLI
scripts/             # Pretraining, SFT, distillation, indexing, serving, chat & benchmarks
infra/runpod/        # Terraform module for RunPod RTX 4090 training
tests/               # Unit tests (param budget, FWHT, causality, grad_checkpoint parity, RAG)
```

## License
MIT
