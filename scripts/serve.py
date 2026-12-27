"""Persistent OpenAI-Compatible Serving Server for Carousel-25M + Local SQLite RAG.

Loads Carousel-25M into GPU VRAM ONCE at startup (zero per-request cold-start delay)
and serves OpenAI-compatible endpoints:
  - GET  /health
  - GET  /v1/models
  - POST /v1/chat/completions   (works with openai SDK, curl, IDEs; optional auto-RAG)
  - POST /v1/completions
  - POST /rag/index             (index local docs/snippets into SQLite LocalRAGStore)

Example:
    python scripts/serve.py \
        --checkpoint artifacts/carousel25m_sft.pt \
        --tokenizer artifacts/tokenizer_8k.json \
        --rag-db artifacts/docs_rag.db \
        --port 8000
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
import torch.nn.functional as F

from carousel.memory import ACTION_FETCH_RAG
from carousel.model import Carousel25M
from carousel.rag import LocalRAGStore
from carousel.tokenizer import EOS_ID, ByteFallbackBPETokenizer
from carousel.train import get_device


class CarouselEngine:
    """Thread-safe persistent inference + RAG engine pinned in GPU VRAM."""

    def __init__(
        self,
        checkpoint_path: str,
        tokenizer_path: str,
        rag_db_path: str = ":memory:",
        default_ticks: int = 4,
    ) -> None:
        self.device = get_device()
        self.default_ticks = default_ticks
        self.model_name = Path(checkpoint_path).stem
        self.tokenizer = ByteFallbackBPETokenizer.load(tokenizer_path)

        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model = Carousel25M(ckpt["config"]).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        self.rag_store = LocalRAGStore(rag_db_path, dim=self.model.config.d_model)
        self._lock = threading.Lock()
        self.amp_dtype = (
            torch.bfloat16
            if (self.device.type == "cuda" and torch.cuda.is_bf16_supported())
            else torch.float32
        )
        self.use_amp = self.device.type == "cuda" and self.amp_dtype != torch.float32

    @torch.no_grad()
    def index_documents(self, docs: list[tuple[str, str, str]] | list[tuple[str, str, str, str]], domain: str = "general") -> int:
        """Embed and store (doc_id, title, content[, domain]) rows in LocalRAGStore."""
        embs = []
        with self._lock:
            for doc in docs:
                title, content = doc[1], doc[2]
                ids = torch.tensor([self.tokenizer.encode(f"{title}: {content}", add_bos=True)[:512]], device=self.device)
                with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                    h, _, _ = self.model.encode_prelude(ids)
                embs.append(h.mean(dim=1).squeeze(0).float().cpu())
            if embs:
                self.rag_store.add_documents(docs, torch.stack(embs, dim=0), domain=domain)
        return len(embs)

    @torch.no_grad()
    def generate(
        self,
        user_prompt: str,
        max_tokens: int = 128,
        temperature: float = 0.0,
        num_ticks: int | None = None,
        use_rag: bool = True,
        rag_top_k: int = 2,
        domain: str | list[str] | None = None,
    ) -> dict:
        t0 = time.perf_counter()
        ticks = num_ticks or self.default_ticks
        retrieved_titles: list[str] = []

        with self._lock:
            # Optional automatic RAG lookup from LocalRAGStore (with automatic domain routing)
            ctx_prefix = ""
            if use_rag and len(self.rag_store._doc_ids) > 0:
                q_ids = torch.tensor([self.tokenizer.encode(f"Q: {user_prompt} <ans> ", add_bos=True)], device=self.device)
                with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                    probe = self.model(q_ids, num_ticks=2, use_tbptt=False, causal_bank=True)
                q_vec = probe.rag_queries[-1][0] if probe.rag_queries else None
                hits = self.rag_store.search(
                    query_vec=q_vec, query_text=user_prompt, top_k=rag_top_k, alpha_dense=0.3, domains=domain, auto_route=True
                )
                if hits:
                    retrieved_titles = [h.title for h in hits]
                    ctx_prefix = "<rag_start> " + " ".join(h.content for h in hits) + " <rag_end> "

            full_prompt = f"{ctx_prefix}Q: {user_prompt} <ans> "
            ids = self.tokenizer.encode(full_prompt, add_bos=True, add_eos=False)
            prompt_len = len(ids)

            generated: list[int] = []
            for _ in range(max_tokens):
                x = torch.tensor([ids], dtype=torch.long, device=self.device)
                pmask = torch.zeros((1, len(ids)), dtype=torch.bool, device=self.device)
                pmask[:, :prompt_len] = True
                with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                    out = self.model(x, num_ticks=ticks, use_tbptt=False, memory_write_mask=pmask, causal_bank=True)
                    logits = out.logits[0, -1, :].float()

                if temperature > 0.0:
                    probs = F.softmax(logits / temperature, dim=-1)
                    next_id = int(torch.multinomial(probs, num_samples=1).item())
                else:
                    next_id = int(logits.argmax().item())

                if next_id == EOS_ID:
                    break
                ids.append(next_id)
                generated.append(next_id)

        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        return {
            "text": text,
            "prompt_tokens": prompt_len,
            "completion_tokens": len(generated),
            "retrieved_docs": retrieved_titles,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }


def make_handler(engine: CarouselEngine):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            return json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "model": engine.model_name, "device": str(engine.device)})
            elif self.path == "/v1/models":
                self._send_json(200, {"object": "list", "data": [{"id": engine.model_name, "object": "model"}]})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            body = self._read_json()
            if self.path == "/v1/chat/completions":
                msgs = body.get("messages", [])
                user_text = next((m["content"] for m in reversed(msgs) if m.get("role") == "user"), "")
                res = engine.generate(
                    user_prompt=user_text,
                    max_tokens=int(body.get("max_tokens", 128)),
                    temperature=float(body.get("temperature", 0.0)),
                    num_ticks=body.get("ticks"),
                    use_rag=bool(body.get("use_rag", True)),
                    domain=body.get("domain"),
                )
                self._send_json(
                    200,
                    {
                        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": engine.model_name,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": res["text"]},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": res["prompt_tokens"],
                            "completion_tokens": res["completion_tokens"],
                            "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
                        },
                        "carousel_meta": {
                            "latency_ms": res["latency_ms"],
                            "retrieved_docs": res["retrieved_docs"],
                        },
                    },
                )
            elif self.path == "/v1/completions":
                res = engine.generate(
                    user_prompt=str(body.get("prompt", "")),
                    max_tokens=int(body.get("max_tokens", 128)),
                    temperature=float(body.get("temperature", 0.0)),
                    num_ticks=body.get("ticks"),
                    use_rag=bool(body.get("use_rag", True)),
                    domain=body.get("domain"),
                )
                self._send_json(
                    200,
                    {
                        "id": f"cmpl-{uuid.uuid4().hex[:12]}",
                        "object": "text_completion",
                        "model": engine.model_name,
                        "choices": [{"index": 0, "text": res["text"], "finish_reason": "stop"}],
                        "carousel_meta": {"latency_ms": res["latency_ms"], "retrieved_docs": res["retrieved_docs"]},
                    },
                )
            elif self.path == "/rag/index":
                docs = [
                    (d["id"], d.get("title", d["id"]), d["content"], d.get("domain", body.get("domain", "general")))
                    for d in body.get("documents", [])
                ]
                n = engine.index_documents(docs)
                self._send_json(200, {"indexed": n})
            else:
                self._send_json(404, {"error": "not found"})

        def log_message(self, fmt: str, *args) -> None:
            print(f"[CarouselServer] {self.address_string()} - {fmt % args}", flush=True)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Persistent OpenAI-compatible server for Carousel-25M + RAG")
    parser.add_argument("--checkpoint", type=str, default="artifacts/carousel25m_20x_gauntlet.pt")
    parser.add_argument("--tokenizer", type=str, default="artifacts/tokenizer.json")
    parser.add_argument("--rag-db", type=str, default=":memory:")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--ticks", type=int, default=4)
    args = parser.parse_args()

    engine = CarouselEngine(args.checkpoint, args.tokenizer, args.rag_db, default_ticks=args.ticks)
    params_m = engine.model.parameter_breakdown()["total"] / 1e6
    print(f"Carousel-25M ({params_m:.2f}M params) hot on {engine.device} -> http://{args.host}:{args.port}/v1/chat/completions")
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
