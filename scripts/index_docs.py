"""Index local code/docs, official DevDocs.io docsets, or HuggingFace datasets into Carousel's SQLite LocalRAGStore.

Examples:
  # 1. Index your full coding stack directly from official ungated DevDocs.io (fast BM25-only, re-embed later):
  carousel index --devdocs-preset stack --bm25-only --max-docs 400 --out-db artifacts/coding_rag.db

  # 2. Index a single DevDocs slug with a specific domain tag:
  carousel index --devdocs terraform --domain terraform --bm25-only --out-db artifacts/coding_rag.db

  # 3. Re-embed all existing SQLite rows once your trained RunPod checkpoint arrives (no re-download!):
  carousel index --reembed --checkpoint artifacts/carousel25m_sft.pt \
      --tokenizer artifacts/tokenizer.json --out-db artifacts/coding_rag.db

  # 4. Index any local repo / folder of code & docs into the always-on `workspace` domain:
  carousel index --folder ./my_repo --domain workspace --bm25-only --out-db artifacts/coding_rag.db
"""

from __future__ import annotations

import argparse
import html
import json
import re
import urllib.request
from pathlib import Path

import numpy as np
import torch

from carousel.embedder import DEFAULT_EMBEDDER_MODEL, SemanticEmbedder
from carousel.model import Carousel25M
from carousel.rag import LocalRAGStore
from carousel.tokenizer import ByteFallbackBPETokenizer
from carousel.train import get_device

# Curated DevDocs.io slugs mapped to Carousel's zero-latency domain router
DEVDOCS_STACK_PRESET: list[tuple[str, str]] = [
    ("python~3.13", "python"),
    ("bash", "bash"),
    ("git", "bash"),
    ("terraform", "terraform"),
    ("docker", "docker"),
    ("sqlite", "sql"),
    ("postgresql~17", "sql"),
    ("rust", "rust"),
    ("ansible", "yaml_iac"),
    ("jq", "json"),
]

_TAG_RE = re.compile(r"<[^>]+>")
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_WS_RE = re.compile(r"[ \t]+")
_NL_RE = re.compile(r"\n{3,}")


def html_to_text(raw_html: str) -> str:
    """Fast, dependency-free HTML-to-text cleaner for DevDocs pages."""
    s = _SCRIPT_STYLE_RE.sub(" ", raw_html)
    s = re.sub(r"</(p|div|li|tr|h[1-6]|pre|code|br)\s*>", "\n", s, flags=re.IGNORECASE)
    s = _TAG_RE.sub(" ", s)
    s = html.unescape(s)
    s = _WS_RE.sub(" ", s)
    s = "\n".join(line.strip() for line in s.splitlines())
    return _NL_RE.sub("\n\n", s).strip()


def chunk_text(text: str, chunk_chars: int = 1200, overlap: int = 150) -> list[str]:
    text = text.strip()
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_chars, n)
        chunks.append(text[start:end].strip())
        if end == n:
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


@torch.no_grad()
def compute_embeddings(
    model: Carousel25M | None,
    tokenizer: ByteFallbackBPETokenizer | None,
    docs: list[tuple[str, str, str]],
    device: torch.device,
    dim: int = 512,
) -> np.ndarray:
    if not docs:
        return np.zeros((0, dim), dtype=np.float32)
    if model is None or tokenizer is None:
        # Fast BM25-only placeholder unit vectors (re-embed later with --reembed)
        v = np.ones((len(docs), dim), dtype=np.float32) / np.sqrt(float(dim))
        return v

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    use_amp = device.type == "cuda" and amp_dtype != torch.float32
    embs = []
    for _, title, content in docs:
        ids = torch.tensor([tokenizer.encode(f"{title}: {content}", add_bos=True)[:512]], device=device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            h, _, _ = model.encode_prelude(ids)
        embs.append(h.mean(dim=1).squeeze(0).float().cpu().numpy())
    return np.stack(embs, axis=0)


def embed_and_store(
    model: Carousel25M | None,
    tokenizer: ByteFallbackBPETokenizer | None,
    store: LocalRAGStore,
    docs: list[tuple[str, str, str]],
    device: torch.device,
    domain: str = "general",
    dim: int = 512,
) -> int:
    if not docs:
        return 0
    embs = compute_embeddings(model, tokenizer, docs, device, dim=dim)
    store.add_documents(docs, embs, domain=domain, reload=False)
    return len(docs)


def fetch_devdocs_slug(
    slug: str,
    domain: str,
    max_docs: int,
    chunk_chars: int,
    model: Carousel25M | None,
    tok: ByteFallbackBPETokenizer | None,
    store: LocalRAGStore,
    device: torch.device,
    dim: int,
) -> int:
    """Download official ungated DevDocs.io db.json for a slug and index into SQLite."""
    url = f"https://documents.devdocs.io/{slug}/db.json"
    print(f"[DevDocs] Fetching {url} -> domain='{domain}' (max {max_docs} pages)...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "carousel-indexer/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        db: dict[str, str] = json.loads(resp.read().decode("utf-8", errors="ignore"))

    batch: list[tuple[str, str, str]] = []
    total_chunks = 0
    pages = 0
    for path_key, raw_html in db.items():
        text = html_to_text(raw_html)
        if len(text) < 80:
            continue
        title = f"{slug}:{path_key}"
        for ci, ch in enumerate(chunk_text(text, chunk_chars)):
            batch.append((f"devdocs:{slug}:{path_key}#{ci}", title, ch))
            if len(batch) >= 128:
                total_chunks += embed_and_store(model, tok, store, batch, device, domain=domain, dim=dim)
                batch.clear()
        pages += 1
        if max_docs > 0 and pages >= max_docs:
            break

    if batch:
        total_chunks += embed_and_store(model, tok, store, batch, device, domain=domain, dim=dim)

    print(f"[DevDocs] {slug}: indexed {total_chunks} chunks from {pages} pages into domain='{domain}'", flush=True)
    return total_chunks


def reembed_database(
    store: LocalRAGStore,
    embedder: SemanticEmbedder,
    batch_size: int = 128,
) -> int:
    """Refresh true semantic dense embeddings for every document already stored in SQLite."""
    rows = store.conn.execute("SELECT doc_id, title, content, domain FROM documents").fetchall()
    total = len(rows)
    print(f"[Re-embed] Encoding {total:,} chunks with {embedder.model_id} (dim={embedder.dim}) on {embedder.device}...", flush=True)
    for start in range(0, total, batch_size):
        chunk = rows[start : start + batch_size]
        texts = [f"{r[1]}: {r[2]}" for r in chunk]
        embs = embedder.encode(texts, batch_size=batch_size, is_query=False)
        updates = [(embs[i].astype(np.float32).tobytes(), chunk[i][0]) for i in range(len(chunk))]
        store.conn.executemany("UPDATE documents SET embedding = ? WHERE doc_id = ?", updates)
        store.conn.commit()
        if (start + batch_size) % 2048 == 0 or start + batch_size >= total:
            print(f"[Re-embed] {min(start + batch_size, total):,}/{total:,} chunks updated", flush=True)
    store.dim = embedder.dim
    store._reload_index()
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="Index coding documentation into Carousel LocalRAGStore (SQLite)")
    parser.add_argument("--folder", type=str, default=None, help="Local folder of code/docs to index")
    parser.add_argument("--devdocs", type=str, default=None, help="Official DevDocs.io slug (e.g. 'python~3.13', 'terraform', 'bash')")
    parser.add_argument("--devdocs-preset", choices=["stack"], default=None, help="Index curated multi-language coding stack from DevDocs.io")
    parser.add_argument("--tldr-linux", action="store_true", help="Index tldr-pages Linux & common CLI coreutils (mv, rev, grep, find, aws, etc.) into domain='bash'")
    parser.add_argument("--cookbook", type=int, default=0, help="Index N coding Q&A cookbook recipes (Python-18K + CodeAlpaca-20K) into domain='cookbook' using --embedder")
    parser.add_argument("--hf-dataset", type=str, default=None, help="HuggingFace dataset (ungated)")
    parser.add_argument("--filter", type=str, default=None, help="Optional case-insensitive substring filter on title/url")
    parser.add_argument("--domain", type=str, default="general", help="Domain tag stored in SQLite (e.g. python, bash, terraform, yaml_iac, docker, sql, rust, gcp, runpod, json, workspace)")
    parser.add_argument("--max-docs", type=int, default=400, help="Max source pages per docset/dataset (0 = unlimited)")
    parser.add_argument("--chunk-chars", type=int, default=1200)
    parser.add_argument("--bm25-only", action="store_true", help="Fast zero-model ingestion (stores BM25 text + domain tags; run --reembed later)")
    parser.add_argument("--reembed", action="store_true", help="Re-embed all existing rows in --out-db using --embedder")
    parser.add_argument("--embedder", type=str, default=DEFAULT_EMBEDDER_MODEL, help="HuggingFace semantic embedding model (default: BAAI/bge-small-en-v1.5)")
    parser.add_argument("--checkpoint", type=str, default="artifacts/carousel25m_stage2_sft.pt")
    parser.add_argument("--tokenizer", type=str, default="artifacts/tokenizer_8k.json")
    parser.add_argument("--dim", type=int, default=384)
    parser.add_argument("--out-db", type=str, default="artifacts/coding_rag.db")
    args = parser.parse_args()

    if not any([args.folder, args.devdocs, args.devdocs_preset, args.tldr_linux, args.cookbook, args.hf_dataset, args.reembed]):
        parser.error("Provide --devdocs, --devdocs-preset, --tldr-linux, --cookbook, --folder, --hf-dataset, or --reembed")

    device = get_device()
    model: Carousel25M | None = None
    tok: ByteFallbackBPETokenizer | None = None
    dim = args.dim

    Path(args.out_db).parent.mkdir(parents=True, exist_ok=True)
    store = LocalRAGStore(args.out_db, dim=dim)

    if args.reembed:
        embedder = SemanticEmbedder(args.embedder, device=device)
        n = reembed_database(store, embedder)
        store.close()
        print(f"DONE: Re-embedded {n:,} chunks with {args.embedder} (dim={embedder.dim}) in {args.out_db}")
        return

    if args.tldr_linux:
        import io
        import zipfile

        url = "https://github.com/tldr-pages/tldr/archive/refs/heads/main.zip"
        print(f"[tldr] Downloading {url} (Linux + common coreutils)...", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "carousel-indexer/0.1"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            zf = zipfile.ZipFile(io.BytesIO(resp.read()))
        tldr_docs: list[tuple[str, str, str]] = []
        for name in zf.namelist():
            if (name.startswith("tldr-main/pages/common/") or name.startswith("tldr-main/pages/linux/")) and name.endswith(".md"):
                cmd = name.rsplit("/", 1)[-1][:-3]
                txt = zf.read(name).decode("utf-8", errors="ignore").strip()
                if len(txt) >= 40:
                    tldr_docs.append((f"tldr:{cmd}", f"linux:{cmd}", txt[:1200]))
        embedder = SemanticEmbedder(args.embedder, device=device)
        store.dim = embedder.dim
        for start in range(0, len(tldr_docs), 256):
            chunk = tldr_docs[start : start + 256]
            embs = embedder.encode([f"{t}\n{c}" for _, t, c in chunk], batch_size=128, is_query=False)
            store.add_documents(chunk, embs, domain="bash", reload=False)
        store.close()
        print(f"DONE: Indexed {len(tldr_docs):,} tldr Linux/CLI pages into {args.out_db}")
        return

    if args.cookbook > 0:
        from datasets import load_dataset

        embedder = SemanticEmbedder(args.embedder, device=device)
        store.dim = embedder.dim
        half = max(1, args.cookbook // 2)
        sources = [
            ("py18k", "iamtarun/python_code_instructions_18k_alpaca", half),
            ("codealpaca", "sahil2801/CodeAlpaca-20k", args.cookbook - half),
        ]
        added = 0
        for tag, ds_name, limit in sources:
            print(f"[Cookbook] Streaming {limit:,} recipes from {ds_name} -> domain='cookbook'...", flush=True)
            ds = load_dataset(ds_name, split="train", streaming=True)
            docs_buf: list[tuple[str, str, str]] = []
            seen = 0
            for idx, row in enumerate(ds):
                inst = (row.get("instruction") or "").strip()
                inp = (row.get("input") or "").strip()
                out = (row.get("output") or "").strip()
                if not inst or not out or len(out) > 1600:
                    continue
                q_str = f"{inst} ({inp})" if inp else inst
                content = f"Task: {q_str}\nSolution:\n{out}"
                docs_buf.append((f"cookbook:{tag}:{idx}", f"cookbook:{tag}:{inst[:60]}", content))
                seen += 1
                if len(docs_buf) >= 256:
                    embs = embedder.encode([f"{t}\n{c}" for _, t, c in docs_buf], batch_size=128, is_query=False)
                    store.add_documents(docs_buf, embs, domain="cookbook", reload=False)
                    added += len(docs_buf)
                    docs_buf.clear()
                    if added % 1024 == 0:
                        print(f"[Cookbook] Indexed {added:,}/{args.cookbook:,} recipes...", flush=True)
                if seen >= limit:
                    break
            if docs_buf:
                embs = embedder.encode([f"{t}\n{c}" for _, t, c in docs_buf], batch_size=128, is_query=False)
                store.add_documents(docs_buf, embs, domain="cookbook", reload=False)
                added += len(docs_buf)
        store.close()
        print(f"DONE: Indexed {added:,} coding cookbook recipes into {args.out_db}")
        return

    if not args.bm25_only:
        tok = ByteFallbackBPETokenizer.load(args.tokenizer)
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model = Carousel25M(ckpt["config"]).to(device).eval()
        model.load_state_dict(ckpt["model_state_dict"])
        dim = model.config.d_model

    total_chunks = 0
    batch: list[tuple[str, str, str]] = []

    if args.devdocs_preset == "stack":
        for slug, dom in DEVDOCS_STACK_PRESET:
            try:
                total_chunks += fetch_devdocs_slug(
                    slug=slug,
                    domain=dom,
                    max_docs=args.max_docs,
                    chunk_chars=args.chunk_chars,
                    model=model,
                    tok=tok,
                    store=store,
                    device=device,
                    dim=dim,
                )
            except Exception as exc:
                print(f"[WARN] Skipped DevDocs slug '{slug}': {exc}", flush=True)

    if args.devdocs:
        total_chunks += fetch_devdocs_slug(
            slug=args.devdocs,
            domain=args.domain,
            max_docs=args.max_docs,
            chunk_chars=args.chunk_chars,
            model=model,
            tok=tok,
            store=store,
            device=device,
            dim=dim,
        )

    if args.folder:
        root = Path(args.folder)
        exts = {".md", ".txt", ".py", ".rst", ".json", ".toml", ".yaml", ".yml", ".tf", ".hcl", ".sh", ".bash", ".rs", ".sql"}
        skip_dirs = {".venv", ".git", ".terraform", "__pycache__", "node_modules", "target", "artifacts"}
        for path in root.rglob("*"):
            if not path.is_file() or any(d in path.parts for d in skip_dirs):
                continue
            if path.suffix.lower() not in exts and path.name != "Dockerfile":
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            rel = str(path.relative_to(root))
            for ci, ch in enumerate(chunk_text(text, args.chunk_chars)):
                batch.append((f"{rel}#{ci}", rel, ch))
                if len(batch) >= 128:
                    total_chunks += embed_and_store(model, tok, store, batch, device, domain=args.domain, dim=dim)
                    batch.clear()

    if args.hf_dataset:
        from datasets import load_dataset

        ds = load_dataset(args.hf_dataset, split="train", streaming=True)
        matched = 0
        filt = args.filter.lower() if args.filter else None
        for idx, row in enumerate(ds):
            title = str(row.get("title") or row.get("source") or row.get("url") or row.get("path") or f"doc_{idx}")
            text = str(row.get("text") or row.get("content") or row.get("markdown") or "")
            if filt and filt not in title.lower() and filt not in text[:300].lower():
                continue
            for ci, ch in enumerate(chunk_text(text, args.chunk_chars)):
                batch.append((f"hf_{idx}#{ci}", title, ch))
                if len(batch) >= 128:
                    total_chunks += embed_and_store(model, tok, store, batch, device, domain=args.domain, dim=dim)
                    batch.clear()
                    print(f"[Indexer] Indexed {total_chunks} chunks ({matched} docs)...", flush=True)
            matched += 1
            if args.max_docs > 0 and matched >= args.max_docs:
                break

    if batch:
        total_chunks += embed_and_store(model, tok, store, batch, device, domain=args.domain, dim=dim)

    store.close()
    print(f"DONE: Indexed {total_chunks} chunks into {args.out_db}")


if __name__ == "__main__":
    main()
