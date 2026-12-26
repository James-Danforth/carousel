"""Phased Validation & Benchmark Runner for Carousel-25M (SPEC Section 5).

Runs all four phases sequentially on a 4 GB consumer GPU:
  Phase 0: Baseline (25M dense 6-layer Transformer) on MQAR + TinyStories
  Phase 1: Slot Memory (Learned STE vs FIFO vs LRU on MQAR + VRAM scaling across N=256..4096)
  Phase 2: Cyclic Core (Carousel-25M T=4 & T=6 vs Dense baseline on Multi-Hop Graph, Logic Grid, JSON Spec)
  Phase 3: RAG Bus (Carousel-25M + LocalRAGStore + CarouselRuntime multi-doc QA & spec-to-code)

Saves structured JSON results and prints a Go/No-Go summary table.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

from carousel.config import CarouselConfig, DenseBaselineConfig
from carousel.data import (
    JSONSpecExtractionDataset,
    LogicGridDataset,
    MQARDataset,
    MultiDocRAGDataset,
    MultiHopGraphDataset,
    TinyStoriesSyntheticDataset,
)
from carousel.model import Carousel25M, DenseTransformerBaseline
from carousel.rag import LocalRAGStore
from carousel.runtime import CarouselRuntime
from carousel.tokenizer import ByteFallbackBPETokenizer
from carousel.train import TrainConfig, evaluate_model, get_device, train_model
from torch.utils.data import DataLoader


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _measure_inference_vram(model: torch.nn.Module, seq_lens: list[int], device: torch.device) -> dict[int, float]:
    """Measure peak inference VRAM (MB) as context length N grows."""
    model = model.to(device).eval()
    results: dict[int, float] = {}
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    for n in seq_lens:
        _cleanup_cuda()
        x = torch.randint(10, 500, (1, n), device=device)
        try:
            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                if isinstance(model, Carousel25M):
                    _ = model(x, num_ticks=4)
                else:
                    _ = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                results[n] = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
            else:
                results[n] = 0.0
        except torch.cuda.OutOfMemoryError:
            results[n] = -1.0
            _cleanup_cuda()
    return results


def run_phase0(tok: ByteFallbackBPETokenizer, device: torch.device, steps: int) -> dict:
    print("\n" + "=" * 72)
    print("PHASE 0: BASELINE (25M Dense 6-Layer Transformer — MQAR + TinyStories)")
    print("=" * 72)
    out = {}

    # 0A. MQAR
    _cleanup_cuda()
    dense_cfg = DenseBaselineConfig(use_slot_memory=False)
    model = DenseTransformerBaseline(dense_cfg)
    mqar_train = MQARDataset(num_samples=2000, seq_len=192, num_kv_pairs=16, num_queries=8, seed=42)
    mqar_val = MQARDataset(num_samples=300, seq_len=192, num_kv_pairs=16, num_queries=8, seed=999)
    tcfg = TrainConfig(steps=steps, batch_size=8, grad_accum=2, eval_every=max(steps // 2, 1), log_every=max(steps // 4, 1))
    m_mqar = train_model(model, mqar_train, mqar_val, tcfg, device=device, label="P0-Dense-MQAR")
    out["mqar"] = {
        "params_m": round(model.count_parameters() / 1e6, 2),
        "val_loss": round(m_mqar.final_val_loss, 4),
        "val_tok_acc": round(m_mqar.final_val_token_acc, 4),
        "peak_vram_mb": round(m_mqar.peak_vram_mb, 1),
        "wall_time_s": round(m_mqar.wall_time_s, 1),
    }

    # 0B. TinyStories
    _cleanup_cuda()
    model_ts = DenseTransformerBaseline(dense_cfg)
    ts_train = TinyStoriesSyntheticDataset(tok, num_samples=2000, seq_len=128, seed=42)
    ts_val = TinyStoriesSyntheticDataset(tok, num_samples=300, seq_len=128, seed=999)
    m_ts = train_model(model_ts, ts_train, ts_val, tcfg, device=device, label="P0-Dense-TinyStories")
    out["tinystories"] = {
        "val_loss": round(m_ts.final_val_loss, 4),
        "val_tok_acc": round(m_ts.final_val_token_acc, 4),
        "peak_vram_mb": round(m_ts.peak_vram_mb, 1),
        "wall_time_s": round(m_ts.wall_time_s, 1),
    }
    return out


def run_phase1(device: torch.device, steps: int) -> dict:
    print("\n" + "=" * 72)
    print("PHASE 1: TWO-TIER SLOT MEMORY (Learned STE vs FIFO vs LRU + VRAM Scaling)")
    print("=" * 72)
    out: dict = {}

    # Train & compare Learned STE vs FIFO vs LRU on distractor-heavy non-repeating MQAR
    # 50,000 unique samples (no memorization), 64 key/value tokens so induction heads grok cleanly,
    # seq_len=256 with K=32 L1 slots (8x overflow!) so eviction policy is directly stressed.
    mqar_train = MQARDataset(
        num_samples=50000, seq_len=256, num_kv_pairs=12, num_queries=8, key_vocab=64, val_vocab=64, seed=142
    )
    mqar_val = MQARDataset(
        num_samples=400, seq_len=256, num_kv_pairs=12, num_queries=8, key_vocab=64, val_vocab=64, seed=1999
    )

    for policy in ("learned", "fifo", "lru"):
        _cleanup_cuda()
        cfg = DenseBaselineConfig(
            use_slot_memory=True,
            l1_slots=32,  # 8x smaller than seq_len=256 to stress learned eviction vs FIFO/LRU
            l2_slots=16,
            local_window=32,
            write_chunk_size=16,
            eviction_policy=policy,
        )
        model = DenseTransformerBaseline(cfg)
        tcfg = TrainConfig(
            steps=steps,
            batch_size=8,
            grad_accum=2,
            lambda_bal=0.05 if policy == "learned" else 0.0,
            lambda_sparse=0.01 if policy == "learned" else 0.0,
            sparsity_warmup_steps=max(steps // 3, 50),
            eval_every=max(steps // 2, 1),
            log_every=max(steps // 4, 1),
        )
        m = train_model(model, mqar_train, mqar_val, tcfg, device=device, label=f"P1-Slot-{policy.upper()}")
        out[f"mqar_256_{policy}"] = {
            "val_loss": round(m.final_val_loss, 4),
            "val_tok_acc": round(m.final_val_token_acc, 4),
            "peak_vram_mb": round(m.peak_vram_mb, 1),
            "wall_time_s": round(m.wall_time_s, 1),
        }

    # Measure inference VRAM scaling across 256 -> 2048 -> 4096 tokens (Dense full-KV vs Slot O(1))
    _cleanup_cuda()
    dense_full = DenseTransformerBaseline(DenseBaselineConfig(use_slot_memory=False))
    vram_dense = _measure_inference_vram(dense_full, [256, 1024, 2048, 4096], device)
    del dense_full

    _cleanup_cuda()
    carousel_mem = Carousel25M(CarouselConfig(use_slot_memory=True))
    vram_carousel = _measure_inference_vram(carousel_mem, [256, 1024, 2048, 4096], device)
    del carousel_mem

    out["vram_scaling_mb"] = {"dense_full_kv": vram_dense, "carousel_o1_slots": vram_carousel}
    print(f"VRAM Scaling (MB) Dense Full-KV:   {vram_dense}")
    print(f"VRAM Scaling (MB) Carousel O(1):   {vram_carousel}")
    return out


def run_phase2(tok: ByteFallbackBPETokenizer, device: torch.device, steps: int) -> dict:
    print("\n" + "=" * 72)
    print("PHASE 2: CYCLIC CORE (Carousel-25M T=4..6 vs Dense Baseline on Reasoning)")
    print("=" * 72)
    out: dict = {}

    tasks = [
        (
            "multihop_graph",
            MultiHopGraphDataset(tok, num_samples=3000, seq_len=192, min_hops=2, max_hops=4, seed=42),
            MultiHopGraphDataset(tok, num_samples=300, seq_len=192, min_hops=2, max_hops=4, seed=999),
        ),
        (
            "logic_grid",
            LogicGridDataset(tok, num_samples=2500, seq_len=160, seed=42),
            LogicGridDataset(tok, num_samples=300, seq_len=160, seed=999),
        ),
        (
            "json_spec",
            JSONSpecExtractionDataset(tok, num_samples=2500, seq_len=224, seed=42),
            JSONSpecExtractionDataset(tok, num_samples=300, seq_len=224, seed=999),
        ),
    ]

    for task_name, train_ds, val_ds in tasks:
        out[task_name] = {}

        # 1. Dense 25M baseline
        _cleanup_cuda()
        dense = DenseTransformerBaseline(DenseBaselineConfig(use_slot_memory=False))
        tcfg_d = TrainConfig(steps=steps, batch_size=8, grad_accum=2, eval_every=max(steps // 2, 1), log_every=max(steps // 4, 1))
        m_d = train_model(dense, train_ds, val_ds, tcfg_d, device=device, label=f"P2-Dense-{task_name}")
        out[task_name]["dense_25m"] = {
            "val_loss": round(m_d.final_val_loss, 4),
            "val_tok_acc": round(m_d.final_val_token_acc, 4),
            "val_exact_acc": round(m_d.final_val_exact_acc, 4),
            "peak_vram_mb": round(m_d.peak_vram_mb, 1),
        }
        del dense

        # 2. Carousel-25M (with FWHT + D_t + rank-16 bridge + Anchor + Slot Memory)
        _cleanup_cuda()
        c_cfg = CarouselConfig()
        carousel = Carousel25M(c_cfg)
        tcfg_c = TrainConfig(
            steps=steps,
            batch_size=4,
            grad_accum=4,
            t_train_min=2,
            t_train_max=6,
            eval_ticks=4,
            lambda_distill=0.1,
            lambda_bal=0.05,
            lambda_sparse=0.01,
            sparsity_warmup_steps=max(steps // 2, 50),
            eval_every=max(steps // 2, 1),
            log_every=max(steps // 4, 1),
            checkpoint_path=f"artifacts/carousel25m_{task_name}.pt" if task_name == "multihop_graph" else None,
        )
        m_c = train_model(carousel, train_ds, val_ds, tcfg_c, device=device, label=f"P2-Carousel-{task_name}")

        # Also evaluate depth extrapolation at T=2, T=4, T=6, T=8
        val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)
        depth_curve = {}
        for t_eval in (2, 4, 6, 8):
            r = evaluate_model(carousel, val_loader, device=device, eval_ticks=t_eval, max_batches=20)
            depth_curve[f"T={t_eval}"] = round(r["val_exact_acc"], 4)

        out[task_name]["carousel_25m"] = {
            "params_m": round(carousel.parameter_breakdown()["total"] / 1e6, 2),
            "val_loss": round(m_c.final_val_loss, 4),
            "val_tok_acc": round(m_c.final_val_token_acc, 4),
            "val_exact_acc": round(m_c.final_val_exact_acc, 4),
            "peak_vram_mb": round(m_c.peak_vram_mb, 1),
            "depth_exact_acc": depth_curve,
        }
        print(f"  [{task_name}] Carousel depth curve (exact_acc): {depth_curve}")
        del carousel

    return out


def run_phase3(tok: ByteFallbackBPETokenizer, device: torch.device, steps: int) -> dict:
    print("\n" + "=" * 72)
    print("PHASE 3: ACTIVE RAG BUS & GLOBAL CAROUSEL RUNTIME (Multi-Doc QA / Code)")
    print("=" * 72)
    _cleanup_cuda()

    train_ds = MultiDocRAGDataset(tok, num_samples=2000, seq_len=192, include_retrieved_in_prompt=True, seed=42)
    val_ds = MultiDocRAGDataset(tok, num_samples=300, seq_len=192, include_retrieved_in_prompt=True, seed=999)

    model = Carousel25M(CarouselConfig(enable_rag_bus=True))
    tcfg = TrainConfig(
        steps=steps,
        batch_size=4,
        grad_accum=4,
        eval_ticks=4,
        eval_every=max(steps // 2, 1),
        log_every=max(steps // 4, 1),
        checkpoint_path="artifacts/carousel25m_rag.pt",
    )
    m = train_model(model, train_ds, val_ds, tcfg, device=device, label="P3-Carousel-RAG")

    # Build LocalRAGStore indexed by Prelude mean-pooled embeddings
    store = LocalRAGStore(":memory:", dim=model.config.d_model)
    model.eval()
    doc_embs = []
    with torch.no_grad():
        for doc_id, title, content in train_ds.corpus:
            ids = torch.tensor([tok.encode(f"{title}: {content}", add_bos=True)], device=device)
            h_doc, _, _ = model.encode_prelude(ids)
            doc_embs.append(h_doc.mean(dim=1).squeeze(0).cpu())
    store.add_documents(train_ds.corpus, torch.stack(doc_embs, dim=0))

    # Exercise Global Cyclic Carousel Runtime with batched concurrent requests + RAG lookup
    def rag_lookup(q_vec: torch.Tensor):
        docs = store.search(query_vec=q_vec, top_k=2)
        return [(d.content, torch.tensor(tok.encode(d.content), dtype=torch.long)) for d in docs]

    runtime = CarouselRuntime(model, rag_lookup_fn=rag_lookup, entropy_early_exit=0.1)
    for req_id in range(6):
        sample = val_ds.get_sample(req_id)
        ids = torch.tensor([tok.encode(sample.prompt, add_bos=True)], device=device)
        runtime.enqueue(request_id=req_id, input_ids=ids, max_ticks=6, max_rag_hops=1)

    t0 = time.perf_counter()
    completed = runtime.run_until_empty()
    rt_ms = (time.perf_counter() - t0) * 1000.0
    avg_ticks = sum(r.ticks_done for r in completed.values()) / max(len(completed), 1)
    store.close()

    return {
        "val_loss": round(m.final_val_loss, 4),
        "val_tok_acc": round(m.final_val_token_acc, 4),
        "val_exact_acc": round(m.final_val_exact_acc, 4),
        "peak_vram_mb": round(m.peak_vram_mb, 1),
        "runtime_6req_ms": round(rt_ms, 1),
        "runtime_avg_ticks": round(avg_ticks, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Carousel-25M Phased Validation Suite (Phases 0-3)")
    parser.add_argument("--phases", type=str, default="0,1,2,3", help="Comma-separated phases to run")
    parser.add_argument("--steps", type=int, default=160, help="Training steps per benchmark run")
    parser.add_argument("--tokenizer", type=str, default="artifacts/tokenizer.json")
    parser.add_argument("--output", type=str, default="artifacts/benchmark_report.json")
    args = parser.parse_args()

    device = get_device()
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    tok_path = Path(args.tokenizer)
    if tok_path.exists():
        tok = ByteFallbackBPETokenizer.load(tok_path)
    else:
        from scripts.train_tokenizer import build_training_corpus

        tok = ByteFallbackBPETokenizer(vocab_size=8192)
        tok.train(build_training_corpus(num_samples=800), target_vocab_size=1536, min_freq=2)
        tok.save(tok_path)

    phases = {p.strip() for p in args.phases.split(",") if p.strip()}
    report: dict = {"device": str(device), "steps_per_run": args.steps}

    if "0" in phases:
        report["phase0"] = run_phase0(tok, device, args.steps)
    if "1" in phases:
        report["phase1"] = run_phase1(device, args.steps)
    if "2" in phases:
        report["phase2"] = run_phase2(tok, device, args.steps)
    if "3" in phases:
        report["phase3"] = run_phase3(tok, device, args.steps)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n" + "=" * 72)
    print(f"BENCHMARK REPORT SAVED TO {out_path}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
