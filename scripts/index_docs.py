"""Index local code/docs OR open-source HuggingFace DevDocs into Carousel's SQLite LocalRAGStore.

Examples:
  # 1. Index open-source DevDocs (Python, JS, Rust, SQL, etc.) from HuggingFace:
  python scripts/index_docs.py --hf-dataset nampdn-ai/devdocs.io --filter python --max-docs 500 \
      --checkpoint artifacts/carousel25m_sft.pt --tokenizer artifacts/tokenizer_8k.json \
      --out-db artifacts/coding_rag.db

  # 2. Index any local folder of docs / codebase (.md, .py, .txt, .rst):
  python scripts/index_docs.py --folder ./my_docs \
      --checkpoint artifacts/carousel25m_sft.pt --tokenizer artifacts/tokenizer_8k.json \
      --out-db artifacts/my_project_rag.db
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from carousel.model import Carousel25M
from carousel.rag import LocalRAGStore
from carousel.tokenizer import ByteFallbackBPETokenizer
from carousel.train import get_device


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
def embed_and_store(
    model: Carousel25M,
    tokenizer: ByteFallbackBPETokenizer,
    store: LocalRAGStore,
    docs: list[tuple[str, str, str]],
    device: torch.device,
    domain: str = "general",
) -> int:
    if not docs:
        return 0
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    use_amp = device.type == "cuda" and amp_dtype != torch.float32
    embs = []
    for _, title, content in docs:
        ids = torch.tensor([tokenizer.encode(f"{title}: {content}", add_bos=True)[:512]], device=device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            h, _, _ = model.encode_prelude(ids)
        embs.append(h.mean(dim=1).squeeze(0).float().cpu())
    store.add_documents(docs, torch.stack(embs, dim=0), domain=domain)
    return len(docs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Index coding documentation into Carousel LocalRAGStore (SQLite)")
    parser.add_argument("--folder", type=str, default=None, help="Local folder of .md/.py/.txt/.rst files to index")
    parser.add_argument("--hf-dataset", type=str, default=None, help="HuggingFace dataset (e.g. nampdn-ai/devdocs.io or m-ric/huggingface_doc)")
    parser.add_argument("--filter", type=str, default=None, help="Optional case-insensitive substring filter on title/url (e.g. 'python')")
    parser.add_argument("--domain", type=str, default="general", help="Domain tag stored in SQLite (e.g. python, bash, terraform, yaml_iac, docker, sql, rust, gcp, runpod, json)")
    parser.add_argument("--max-docs", type=int, default=500, help="Max source pages to index from HF dataset")
    parser.add_argument("--chunk-chars", type=int, default=1200)
    parser.add_argument("--checkpoint", type=str, default="artifacts/carousel25m_20x_gauntlet.pt")
    parser.add_argument("--tokenizer", type=str, default="artifacts/tokenizer.json")
    parser.add_argument("--out-db", type=str, default="artifacts/coding_rag.db")
    args = parser.parse_args()

    if not args.folder and not args.hf_dataset:
        parser.error("Provide either --folder or --hf-dataset")

    device = get_device()
    tok = ByteFallbackBPETokenizer.load(args.tokenizer)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = Carousel25M(ckpt["config"]).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"])

    Path(args.out_db).parent.mkdir(parents=True, exist_ok=True)
    store = LocalRAGStore(args.out_db, dim=model.config.d_model)

    total_chunks = 0
    batch: list[tuple[str, str, str]] = []

    if args.folder:
        root = Path(args.folder)
        exts = {".md", ".txt", ".py", ".rst", ".json", ".toml", ".yaml", ".yml", ".tf", ".hcl", ".sh", ".bash", ".rs", ".sql"}
        skip_dirs = {".venv", ".git", ".terraform", "__pycache__", "node_modules", "target"}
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
                if len(batch) >= 64:
                    total_chunks += embed_and_store(model, tok, store, batch, device, domain=args.domain)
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
                if len(batch) >= 64:
                    total_chunks += embed_and_store(model, tok, store, batch, device, domain=args.domain)
                    batch.clear()
                    print(f"[Indexer] Indexed {total_chunks} chunks ({matched} docs)...", flush=True)
            matched += 1
            if matched >= args.max_docs:
                break

    if batch:
        total_chunks += embed_and_store(model, tok, store, batch, device, domain=args.domain)

    store.close()
    print(f"DONE: Indexed {total_chunks} chunks into {args.out_db}")


if __name__ == "__main__":
    main()
