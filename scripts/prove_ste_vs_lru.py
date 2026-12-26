"""Fast 60-second Selective-Retention Proof: Learned STE vs. LRU on Needle-Before-Flood.

Uses Carousel-25M's exact TwoTierSlotMemory (with L2=0 to isolate L1 eviction):
  - Prefix (tokens 0..11): 4 (key, val) pairs (only 8 important tokens)
  - Flood  (tokens 12..107): 96 filler/distractor tokens (6x larger than K=16 L1 slots!)
  - Query  (tokens 108..119): Ask for the 4 buried values from tokens 0..11

Mathematically:
  - LRU writes every filler token -> overwrites all K=16 slots 6x -> 0% early facts survive -> random guessing (~6.25%).
  - Learned STE learns write gate gamma ~ 0 on filler tokens (No-Op trash sink) -> preserves early facts -> ~90-100%!
"""

from __future__ import annotations

import random
import time

import torch
from torch.utils.data import Dataset

from carousel.config import DenseBaselineConfig
from carousel.data import IGNORE_INDEX
from carousel.model import DenseTransformerBaseline
from carousel.tokenizer import BOS_ID, PAD_ID, SEP_ID
from carousel.train import TrainConfig, get_device, train_model


class NeedleBeforeFloodDataset(Dataset):
    def __init__(self, num_samples: int = 20000, num_pairs: int = 4, flood_len: int = 96, seed: int = 42) -> None:
        self.num_samples = num_samples
        self.num_pairs = num_pairs
        self.flood_len = flood_len
        self.seed = seed
        self.key_range = range(16, 32)   # 16 keys
        self.val_range = range(32, 48)   # 16 vals
        self.filler_range = range(48, 80)  # 32 filler tokens

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rng = random.Random(self.seed + idx * 7919)
        keys = rng.sample(list(self.key_range), self.num_pairs)
        vals = rng.sample(list(self.val_range), self.num_pairs)

        prefix = [BOS_ID]
        for k, v in zip(keys, vals):
            prefix.extend([k, v])
        flood = [rng.choice(list(self.filler_range)) for _ in range(self.flood_len)]

        order = list(range(self.num_pairs))
        rng.shuffle(order)
        query = [SEP_ID]
        for i in order:
            query.extend([keys[i], vals[i]])

        tokens = prefix + flood + query
        input_ids = torch.tensor(tokens[:-1], dtype=torch.long)
        targets = torch.full((len(tokens) - 1,), IGNORE_INDEX, dtype=torch.long)
        sep_pos = len(prefix) + len(flood)
        for q_i in range(self.num_pairs):
            val_pos = sep_pos + 1 + 2 * q_i + 1
            targets[val_pos - 1] = tokens[val_pos]
        return {"input_ids": input_ids, "targets": targets}


def main() -> None:
    device = get_device()
    train_ds = NeedleBeforeFloodDataset(num_samples=20000, seed=42)
    val_ds = NeedleBeforeFloodDataset(num_samples=400, seed=999)

    results = {}
    for policy in ("lru", "learned"):
        cfg = DenseBaselineConfig(
            vocab_size=128,
            d_model=128,
            n_heads=4,
            n_layers=3,
            d_ff=256,
            use_slot_memory=True,
            l1_slots=16,      # Strictly smaller than 96-token flood!
            l2_slots=0,       # Isolate L1 eviction directly
            scratchpad_slots=0,
            local_window=16,  # Strictly smaller than 96-token flood!
            write_chunk_size=8,
            eviction_policy=policy,
        )
        model = DenseTransformerBaseline(cfg)
        tcfg = TrainConfig(
            steps=500,
            batch_size=32,
            grad_accum=1,
            lr_muon=0.005,
            lr_adamw=2e-3,
            lambda_bal=0.02 if policy == "learned" else 0.0,
            lambda_sparse=0.05 if policy == "learned" else 0.0,
            sparsity_warmup_steps=50,
            eval_every=250,
            log_every=250,
        )
        m = train_model(model, train_ds, val_ds, tcfg, device=device, label=f"Flood-{policy.upper()}")
        results[policy] = (m.final_val_loss, m.final_val_token_acc, m.final_val_exact_acc)

    print("\n" + "=" * 64)
    print("NEEDLE-BEFORE-FLOOD PROOF (4 KV pairs + 96 filler tokens, K=16 L1)")
    print("=" * 64)
    for pol, (vl, ta, ea) in results.items():
        print(f"  {pol.upper():8s} | val_loss={vl:.4f} | recall_acc={ta*100:5.1f}% | exact_4of4={ea*100:5.1f}%")
    gain = (results["learned"][1] - results["lru"][1]) * 100.0
    print(f"  --> Learned STE gain over LRU: +{gain:.1f}% recall accuracy")


if __name__ == "__main__":
    main()
