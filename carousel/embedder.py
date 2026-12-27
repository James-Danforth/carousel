"""Lightweight semantic embedding helper for Carousel's LocalRAGStore.

Uses `BAAI/bge-small-en-v1.5` (33M params, 384-d) directly via `transformers`
(no sentence-transformers dependency required) so SQLite RAG performs true
semantic retrieval with calibrated cosine similarity scores.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


DEFAULT_EMBEDDER_MODEL = "BAAI/bge-small-en-v1.5"


class SemanticEmbedder:
    """Batched GPU/CPU semantic embedder backed by HuggingFace `transformers`."""

    def __init__(self, model_id: str = DEFAULT_EMBEDDER_MODEL, device: torch.device | str | None = None) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.model_id = model_id
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.bfloat16 if (self.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        self.model = AutoModel.from_pretrained(model_id, dtype=dtype).to(self.device).eval()
        self.dim = int(self.model.config.hidden_size)

    @torch.no_grad()
    def encode(self, texts: list[str], batch_size: int = 128, is_query: bool = False) -> np.ndarray:
        """Encode a list of texts into L2-normalized float32 [N, dim] embeddings."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        # BGE models use a short instruction prefix for queries (recommended by BAAI)
        if is_query and "bge" in self.model_id.lower():
            proc_texts = [f"Represent this sentence for searching relevant passages: {t}" for t in texts]
        else:
            proc_texts = texts

        all_embs: list[np.ndarray] = []
        for start in range(0, len(proc_texts), batch_size):
            batch = proc_texts[start : start + batch_size]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(self.device)
            out = self.model(**enc)
            # CLS pooling (standard for BGE)
            cls_emb = out.last_hidden_state[:, 0, :].float()
            cls_emb = F.normalize(cls_emb, p=2, dim=-1)
            all_embs.append(cls_emb.cpu().numpy())
        return np.concatenate(all_embs, axis=0)
