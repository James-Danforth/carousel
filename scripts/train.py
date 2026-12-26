"""CLI training entrypoint for Carousel-25M and Dense baselines."""

from __future__ import annotations

import argparse
from pathlib import Path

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
from carousel.tokenizer import ByteFallbackBPETokenizer
from carousel.train import TrainConfig, get_device, train_model


def load_or_create_tokenizer(path: str) -> ByteFallbackBPETokenizer:
    p = Path(path)
    if p.exists():
        return ByteFallbackBPETokenizer.load(p)
    from scripts.train_tokenizer import build_training_corpus

    tok = ByteFallbackBPETokenizer(vocab_size=8192)
    tok.train(build_training_corpus(num_samples=800), target_vocab_size=1536, min_freq=2)
    tok.save(p)
    return tok


def build_datasets(task: str, tok: ByteFallbackBPETokenizer, seq_len: int):
    if task == "mqar":
        train_ds = MQARDataset(num_samples=4000, seq_len=seq_len, num_kv_pairs=16, num_queries=8, seed=42)
        val_ds = MQARDataset(num_samples=400, seq_len=seq_len, num_kv_pairs=16, num_queries=8, seed=999)
    elif task == "tinystories":
        train_ds = TinyStoriesSyntheticDataset(tok, num_samples=4000, seq_len=seq_len, seed=42)
        val_ds = TinyStoriesSyntheticDataset(tok, num_samples=400, seq_len=seq_len, seed=999)
    elif task == "graph":
        train_ds = MultiHopGraphDataset(tok, num_samples=6000, seq_len=seq_len, min_hops=2, max_hops=4, seed=42)
        val_ds = MultiHopGraphDataset(tok, num_samples=500, seq_len=seq_len, min_hops=2, max_hops=4, seed=999)
    elif task == "logic":
        train_ds = LogicGridDataset(tok, num_samples=5000, seq_len=seq_len, seed=42)
        val_ds = LogicGridDataset(tok, num_samples=500, seq_len=seq_len, seed=999)
    elif task == "json":
        train_ds = JSONSpecExtractionDataset(tok, num_samples=5000, seq_len=seq_len, seed=42)
        val_ds = JSONSpecExtractionDataset(tok, num_samples=500, seq_len=seq_len, seed=999)
    elif task == "rag":
        train_ds = MultiDocRAGDataset(tok, num_samples=3000, seq_len=seq_len, include_retrieved_in_prompt=True, seed=42)
        val_ds = MultiDocRAGDataset(tok, num_samples=400, seq_len=seq_len, include_retrieved_in_prompt=True, seed=999)
    else:
        raise ValueError(f"Unknown task: {task}")
    return train_ds, val_ds


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Carousel-25M or Dense baseline")
    parser.add_argument("--model", choices=["carousel", "dense", "dense_slot"], default="carousel")
    parser.add_argument("--eviction", choices=["learned", "fifo", "lru"], default="learned")
    parser.add_argument("--task", choices=["mqar", "tinystories", "graph", "logic", "json", "rag"], default="graph")
    parser.add_argument("--seq-len", type=int, default=192)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--eval-ticks", type=int, default=4)
    parser.add_argument("--tokenizer", type=str, default="artifacts/tokenizer.json")
    parser.add_argument("--save", type=str, default=None)
    args = parser.parse_args()

    device = get_device()
    tok = load_or_create_tokenizer(args.tokenizer)
    train_ds, val_ds = build_datasets(args.task, tok, args.seq_len)

    if args.model == "carousel":
        cfg = CarouselConfig(eviction_policy=args.eviction)
        model = Carousel25M(cfg)
        bd = model.parameter_breakdown()
        print(f"Carousel-25M params: {bd['total']/1e6:.2f}M | breakdown={bd}")
    elif args.model == "dense":
        cfg = DenseBaselineConfig(use_slot_memory=False)
        model = DenseTransformerBaseline(cfg)
        print(f"Dense Baseline params: {model.count_parameters()/1e6:.2f}M")
    else:
        cfg = DenseBaselineConfig(use_slot_memory=True, eviction_policy=args.eviction)
        model = DenseTransformerBaseline(cfg)
        print(f"Dense+Slot ({args.eviction}) params: {model.count_parameters()/1e6:.2f}M")

    tcfg = TrainConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        eval_ticks=args.eval_ticks,
        checkpoint_path=args.save,
    )
    metrics = train_model(model, train_ds, val_ds, tcfg, device=device, label=f"{args.model}-{args.task}")
    print(
        f"\nDONE [{args.model}/{args.task}]: val_loss={metrics.final_val_loss:.4f} | "
        f"tok_acc={metrics.final_val_token_acc*100:.1f}% | exact_acc={metrics.final_val_exact_acc*100:.1f}% | "
        f"peak_vram={metrics.peak_vram_mb:.0f}MB | {metrics.tokens_per_sec:.0f} tok/s | {metrics.wall_time_s:.1f}s"
    )


if __name__ == "__main__":
    main()
