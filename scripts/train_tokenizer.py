"""Train and save the V=8,192 byte-fallback BPE tokenizer for Carousel-25M."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from carousel.tokenizer import ByteFallbackBPETokenizer


def build_training_corpus(num_samples: int = 1500, seed: int = 42) -> list[str]:
    """Generate a balanced code + JSON + English corpus for BPE training."""
    rng = random.Random(seed)
    texts: list[str] = []

    # 1. Include local project Python/Markdown files if present
    model_dir = Path(__file__).resolve().parents[1]
    for ext in ("*.py", "*.md"):
        for p in model_dir.rglob(ext):
            if ".venv" in p.parts:
                continue
            try:
                texts.append(p.read_text(encoding="utf-8"))
            except OSError:
                pass

    # 2. Synthetic JSON specs, graph edges, logic grids, and English stories
    services = ["auth", "billing", "search", "ingest", "cache", "proxy", "users", "orders"]
    regions = ["us-east", "us-west", "eu-west", "ap-south"]
    people = ["Alice", "Bob", "Carol", "Dave", "Lily", "Tom", "Mia", "Ben"]
    colors = ["red", "blue", "green", "gold"]
    nodes = [f"N{i:02d}" for i in range(24)]

    for _ in range(num_samples):
        svc = rng.choice(services)
        spec = {
            "services": {svc: {"port": rng.randint(5000, 9000), "db": "db0"}},
            "dbs": {"db0": {"region": rng.choice(regions), "replicas": rng.randint(1, 5)}},
        }
        texts.append(f"SPEC: {json.dumps(spec, separators=(',', ':'))} <sep> {svc}.db.region <ans> {spec['dbs']['db0']['region']}")

        a, b, c = rng.sample(nodes, 3)
        texts.append(f"GRAPH: {a}->{b}; {b}->{c} <sep> HOPS=2 START={a} <ans> {c}")

        p1, p2 = rng.sample(people, 2)
        c1, c2 = rng.sample(colors, 2)
        texts.append(f"LOGIC: {p1}=={c1}; {p2}!={c1} <sep> {p2}== <ans> {c2}")

        texts.append(
            f"One sunny morning, {p1} walked to the park with a little cat. "
            f"{p2} came by and shared a red ball until sunset. Everyone went home feeling very happy."
        )

    return texts


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Carousel-25M byte-fallback BPE tokenizer")
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--target-merges", type=int, default=2048, help="Max BPE merges to learn")
    parser.add_argument("--output", type=str, default="artifacts/tokenizer.json")
    args = parser.parse_args()

    tok = ByteFallbackBPETokenizer(vocab_size=args.vocab_size)
    corpus = build_training_corpus()
    target_v = min(args.vocab_size, 264 + args.target_merges)
    tok.train(corpus, target_vocab_size=target_v, min_freq=2)
    tok.save(args.output)
    print(f"Saved tokenizer to {args.output} (active_vocab={tok.active_vocab_size}/{tok.vocab_size})")


if __name__ == "__main__":
    main()
