"""Local SQLite + Dense Vector + BM25 Hybrid Retriever for Phase 3 RAG Bus."""

from __future__ import annotations

import math
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass
class RetrievedDoc:
    doc_id: str
    title: str
    content: str
    score: float


_WORD_RE = re.compile(r"[A-Za-z0-9_]+")


def _tokenize_bm25(text: str) -> list[str]:
    return [m.group(0).lower() for m in _WORD_RE.finditer(text)]


class LocalRAGStore:
    """Lightweight SQLite-backed hybrid dense-vector + BM25 document store.

    Accepts 512-d normalized retrieval vectors q_rag from Carousel-25M's RAG bus,
    optionally fused with BM25 lexical matching when text query terms are provided.
    """

    def __init__(self, db_path: str | Path = ":memory:", dim: int = 512) -> None:
        self.db_path = str(db_path)
        self.dim = dim
        self.conn = sqlite3.connect(self.db_path)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                embedding BLOB NOT NULL
            )
            """
        )
        self.conn.commit()
        self._doc_ids: list[str] = []
        self._titles: list[str] = []
        self._contents: list[str] = []
        self._embeddings: np.ndarray | None = None
        self._bm25_tfs: list[Counter[str]] = []
        self._bm25_df: Counter[str] = Counter()
        self._avg_dl: float = 1.0
        self._reload_index()

    def close(self) -> None:
        self.conn.close()

    def add_documents(
        self,
        docs: list[tuple[str, str, str]],
        embeddings: np.ndarray | torch.Tensor,
    ) -> None:
        """Insert or replace (doc_id, title, content) rows with normalized [N, d] embeddings."""
        if isinstance(embeddings, torch.Tensor):
            emb_np = embeddings.detach().cpu().float().numpy()
        else:
            emb_np = np.asarray(embeddings, dtype=np.float32)

        assert emb_np.shape == (len(docs), self.dim), f"Expected ({len(docs)}, {self.dim}), got {emb_np.shape}"
        norms = np.linalg.norm(emb_np, axis=1, keepdims=True)
        emb_np = emb_np / np.maximum(norms, 1e-8)

        rows = [
            (doc_id, title, content, emb_np[i].astype(np.float32).tobytes())
            for i, (doc_id, title, content) in enumerate(docs)
        ]
        self.conn.executemany(
            "INSERT OR REPLACE INTO documents (doc_id, title, content, embedding) VALUES (?, ?, ?, ?)",
            rows,
        )
        self.conn.commit()
        self._reload_index()

    def _reload_index(self) -> None:
        cur = self.conn.execute("SELECT doc_id, title, content, embedding FROM documents ORDER BY rowid")
        rows = cur.fetchall()
        self._doc_ids = []
        self._titles = []
        self._contents = []
        embs = []
        self._bm25_tfs = []
        self._bm25_df = Counter()

        total_len = 0
        for doc_id, title, content, blob in rows:
            self._doc_ids.append(doc_id)
            self._titles.append(title)
            self._contents.append(content)
            embs.append(np.frombuffer(blob, dtype=np.float32))
            toks = _tokenize_bm25(f"{title} {content}")
            total_len += len(toks)
            tf = Counter(toks)
            self._bm25_tfs.append(tf)
            for term in tf:
                self._bm25_df[term] += 1

        self._embeddings = np.stack(embs, axis=0) if embs else None
        self._avg_dl = total_len / max(len(rows), 1)

    def _bm25_scores(self, query_text: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        n_docs = len(self._doc_ids)
        scores = np.zeros(n_docs, dtype=np.float32)
        if n_docs == 0 or not query_text:
            return scores
        terms = _tokenize_bm25(query_text)
        for i, tf in enumerate(self._bm25_tfs):
            dl = sum(tf.values())
            s = 0.0
            for t in terms:
                f = tf.get(t, 0)
                if f == 0:
                    continue
                df = self._bm25_df[t]
                # Standard RSJ IDF clamped at 0 so boilerplate terms appearing in >=50% of docs score 0
                idf = max(0.0, math.log((n_docs - df + 0.5) / (df + 0.5)))
                if idf <= 0.0:
                    continue
                s += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / self._avg_dl))
            scores[i] = s
        max_s = float(scores.max())
        if max_s > 1e-8:
            scores = scores / max_s
        return scores

    def search(
        self,
        query_vec: torch.Tensor | np.ndarray | None = None,
        query_text: str | None = None,
        top_k: int = 3,
        alpha_dense: float = 0.7,
    ) -> list[RetrievedDoc]:
        """Hybrid dense cosine + BM25 search returning top-k documents."""
        n_docs = len(self._doc_ids)
        if n_docs == 0:
            return []

        dense_scores = np.zeros(n_docs, dtype=np.float32)
        if query_vec is not None and self._embeddings is not None:
            if isinstance(query_vec, torch.Tensor):
                q = query_vec.detach().cpu().float().numpy().reshape(-1)
            else:
                q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
            q = q / max(float(np.linalg.norm(q)), 1e-8)
            dense_scores = self._embeddings @ q

        if query_text:
            bm25 = self._bm25_scores(query_text)
            final_scores = alpha_dense * dense_scores + (1.0 - alpha_dense) * bm25
        else:
            final_scores = dense_scores

        k = min(top_k, n_docs)
        top_idx = np.argsort(-final_scores)[:k]
        return [
            RetrievedDoc(
                doc_id=self._doc_ids[i],
                title=self._titles[i],
                content=self._contents[i],
                score=float(final_scores[i]),
            )
            for i in top_idx
        ]
