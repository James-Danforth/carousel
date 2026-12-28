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
    domain: str = "general"


_WORD_RE = re.compile(r"[A-Za-z0-9_]+")

# Lightweight zero-latency keyword router for multi-domain coding RAG (100% external to model)
DOMAIN_KEYWORDS: dict[str, set[str]] = {
    "python": {"python", "py", "pip", "venv", "pytest", "pytorch", "torch", "numpy", "pandas", "fastapi", "asyncio", "pydantic", "def", "dataclass"},
    "bash": {"bash", "shell", "sh", "zsh", "grep", "awk", "sed", "xargs", "find", "chmod", "systemd", "systemctl", "journalctl", "cron", "tmux", "ssh", "curl", "git", "linux", "apt"},
    "terraform": {"terraform", "tf", "tfvars", "hcl", "tfstate", "provider", "resource", "module", "tofu"},
    "yaml_iac": {"yaml", "yml", "cloudformation", "cfn", "ansible", "playbook", "kubernetes", "k8s", "helm", "compose", "github", "gitlab", "pipeline", "workflow", "ci", "cd", "actions"},
    "docker": {"docker", "dockerfile", "container", "buildkit", "dockerignore", "registry", "podman"},
    "sql": {"sql", "sqlite", "postgres", "postgresql", "mysql", "bigquery", "select", "join", "index", "table", "query"},
    "rust": {"rust", "cargo", "rustc", "crate", "tokio", "serde", "borrow", "lifetime", "impl", "trait"},
    "gcp": {"gcp", "gcloud", "gke", "cloudrun", "gcs", "iam", "bigquery", "pubsub", "vertex", "google"},
    "runpod": {"runpod", "runpodctl", "network_volume", "gpu_type_id", "pod_id"},
    "json": {"json", "jq", "openapi", "swagger", "schema"},
}


def detect_domains(query_text: str, available_domains: set[str] | None = None) -> list[str]:
    """Detect matching coding domain(s) from query keywords (< 1 ms, multi-domain safe)."""
    if not query_text:
        return []
    toks = set(_tokenize_bm25(query_text))
    matched: list[str] = []
    for dom, kws in DOMAIN_KEYWORDS.items():
        if available_domains is not None and dom not in available_domains:
            continue
        if toks & kws:
            matched.append(dom)
    return matched


_STOPWORDS: set[str] = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by",
    "from", "as", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "could", "should", "may", "might", "can", "i",
    "me", "my", "you", "your", "we", "our", "it", "its", "this", "that", "these", "those",
    "how", "what", "when", "where", "why", "who", "which", "hi", "hello", "hey", "please",
    "thanks", "thank", "help", "write", "give", "show", "make", "tell", "explain", "example",
    "code", "script", "use", "using",
}


def _tokenize_bm25(text: str) -> list[str]:
    return [tok for m in _WORD_RE.finditer(text) if (tok := m.group(0).lower()) not in _STOPWORDS and len(tok) > 1]


class LocalRAGStore:
    """Lightweight SQLite-backed hybrid dense-vector + BM25 document store with domain routing.

    Accepts 512-d normalized retrieval vectors q_rag from Carousel-25M's RAG bus,
    optionally fused with BM25 lexical matching and zero-latency domain filtering
    so multiple languages/stacks share one portable SQLite file without cross-language noise.
    """

    def __init__(self, db_path: str | Path = ":memory:", dim: int = 512) -> None:
        self.db_path = str(db_path)
        self.dim = dim
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                embedding BLOB NOT NULL,
                domain TEXT NOT NULL DEFAULT 'general'
            )
            """
        )
        # Auto-migrate existing DBs created before the `domain` column existed
        cols = {row[1] for row in self.conn.execute("PRAGMA table_info(documents)").fetchall()}
        if "domain" not in cols:
            self.conn.execute("ALTER TABLE documents ADD COLUMN domain TEXT NOT NULL DEFAULT 'general'")
        self.conn.commit()
        self._doc_ids: list[str] = []
        self._titles: list[str] = []
        self._contents: list[str] = []
        self._domains: list[str] = []
        self._available_domains: set[str] = set()
        self._embeddings: np.ndarray | None = None
        self._bm25_tfs: list[Counter[str]] = []
        self._bm25_df: Counter[str] = Counter()
        self._avg_dl: float = 1.0
        self._reload_index()

    def close(self) -> None:
        self.conn.close()

    def add_documents(
        self,
        docs: list[tuple[str, str, str]] | list[tuple[str, str, str, str]],
        embeddings: np.ndarray | torch.Tensor,
        domain: str = "general",
        reload: bool = True,
    ) -> None:
        """Insert or replace (doc_id, title, content[, domain]) rows with normalized [N, d] embeddings."""
        if isinstance(embeddings, torch.Tensor):
            emb_np = embeddings.detach().cpu().float().numpy()
        else:
            emb_np = np.asarray(embeddings, dtype=np.float32)

        assert emb_np.shape == (len(docs), self.dim), f"Expected ({len(docs)}, {self.dim}), got {emb_np.shape}"
        norms = np.linalg.norm(emb_np, axis=1, keepdims=True)
        emb_np = emb_np / np.maximum(norms, 1e-8)

        rows = []
        for i, doc in enumerate(docs):
            if len(doc) == 4:
                doc_id, title, content, dom = doc
            else:
                doc_id, title, content = doc
                dom = domain
            rows.append((doc_id, title, content, emb_np[i].astype(np.float32).tobytes(), dom))

        self.conn.executemany(
            "INSERT OR REPLACE INTO documents (doc_id, title, content, embedding, domain) VALUES (?, ?, ?, ?, ?)",
            rows,
        )
        self.conn.commit()
        if reload:
            self._reload_index()

    def _reload_index(self) -> None:
        cur = self.conn.execute("SELECT doc_id, title, content, embedding, domain FROM documents ORDER BY rowid")
        rows = cur.fetchall()
        self._doc_ids = []
        self._titles = []
        self._contents = []
        self._domains = []
        embs = []
        self._bm25_tfs = []
        self._bm25_df = Counter()

        total_len = 0
        for doc_id, title, content, blob, dom in rows:
            self._doc_ids.append(doc_id)
            self._titles.append(title)
            self._contents.append(content)
            self._domains.append(dom or "general")
            embs.append(np.frombuffer(blob, dtype=np.float32))
            toks = _tokenize_bm25(f"{title} {content}")
            total_len += len(toks)
            tf = Counter(toks)
            self._bm25_tfs.append(tf)
            for term in tf:
                self._bm25_df[term] += 1

        self._available_domains = set(self._domains)
        if embs:
            mat = np.stack(embs, axis=0)
            self.dim = int(mat.shape[1])
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            self._embeddings = mat / np.maximum(norms, 1e-8)
        else:
            self._embeddings = None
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
        alpha_dense: float = 0.75,
        domains: list[str] | str | None = None,
        auto_route: bool = True,
        min_score: float = 0.0,
    ) -> list[RetrievedDoc]:
        """Hybrid semantic cosine + BM25 search with automatic domain routing and relevance floor."""
        n_docs = len(self._doc_ids)
        if n_docs == 0:
            return []

        # Determine active domain filter (explicit > auto-detected > global fallback)
        active_domains: set[str] | None = None
        if isinstance(domains, str) and domains:
            active_domains = {domains}
        elif isinstance(domains, list) and domains:
            active_domains = set(domains)
        elif auto_route and query_text:
            detected = detect_domains(query_text, self._available_domains)
            if detected:
                active_domains = set(detected)
                # Always keep the active repo (`workspace`) and `cookbook` recipes eligible alongside language docs
                for always_on in ("workspace", "cookbook"):
                    if always_on in self._available_domains:
                        active_domains.add(always_on)

        dense_scores = np.zeros(n_docs, dtype=np.float32)
        has_dense = query_vec is not None and self._embeddings is not None
        if has_dense:
            if isinstance(query_vec, torch.Tensor):
                q = query_vec.detach().cpu().float().numpy().reshape(-1)
            else:
                q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
            q = q / max(float(np.linalg.norm(q)), 1e-8)
            dense_scores = self._embeddings @ q

        if query_text and has_dense:
            bm25 = self._bm25_scores(query_text)
            final_scores = alpha_dense * dense_scores + (1.0 - alpha_dense) * bm25
        elif query_text:
            final_scores = self._bm25_scores(query_text)
        else:
            final_scores = dense_scores

        if active_domains is not None:
            cand_idx = [i for i, d in enumerate(self._domains) if d in active_domains]
            if cand_idx:
                cand_scores = final_scores[cand_idx]
                k = min(top_k, len(cand_idx))
                top_local = np.argsort(-cand_scores)[:k]
                top_idx = [cand_idx[j] for j in top_local]
            else:
                k = min(top_k, n_docs)
                top_idx = list(np.argsort(-final_scores)[:k])
        else:
            k = min(top_k, n_docs)
            top_idx = list(np.argsort(-final_scores)[:k])

        return [
            RetrievedDoc(
                doc_id=self._doc_ids[i],
                title=self._titles[i],
                content=self._contents[i],
                score=float(final_scores[i]),
                domain=self._domains[i],
            )
            for i in top_idx
            if float(final_scores[i]) >= min_score
        ]
