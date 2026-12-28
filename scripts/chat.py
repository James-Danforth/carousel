"""Interactive CLI to query a trained Carousel-25M checkpoint (with optional RAG docs)."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from carousel.embedder import DEFAULT_EMBEDDER_MODEL, SemanticEmbedder
from carousel.model import Carousel25M
from carousel.rag import LocalRAGStore
from carousel.tokenizer import EOS_ID, ByteFallbackBPETokenizer
from carousel.train import get_device


@torch.no_grad()
def generate(
    model: Carousel25M,
    tokenizer: ByteFallbackBPETokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 64,
    num_ticks: int = 4,
    temperature: float = 0.0,
) -> str:
    model.eval()
    ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    use_amp = device.type == "cuda" and amp_dtype != torch.float32

    prompt_len = len(ids)
    generated: list[int] = []
    for _ in range(max_new_tokens):
        x = torch.tensor([ids[-512:]], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            pmask = torch.zeros((1, x.shape[1]), dtype=torch.bool, device=device)
            pmask[:, : min(prompt_len, x.shape[1])] = True
            out = model(x, num_ticks=num_ticks, use_tbptt=False, memory_write_mask=pmask, causal_bank=True)
            logits = out.logits[0, -1, :].float()

        # Mild repetition penalty to keep small-model outputs crisp
        for prev_id in set(generated[-32:]):
            if logits[prev_id] > 0:
                logits[prev_id] /= 1.15
            else:
                logits[prev_id] *= 1.15

        if temperature > 0.0:
            probs = F.softmax(logits / temperature, dim=-1)
            next_id = int(torch.multinomial(probs, num_samples=1).item())
        else:
            next_id = int(logits.argmax().item())

        if next_id == EOS_ID:
            break
        ids.append(next_id)
        generated.append(next_id)
    return tokenizer.decode(generated, skip_special_tokens=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Query a trained Carousel-25M checkpoint")
    parser.add_argument("--checkpoint", type=str, default="artifacts/carousel25m_stage3_code_sft.pt")
    parser.add_argument("--tokenizer", type=str, default="artifacts/tokenizer_8k.json")
    parser.add_argument("--rag-db", type=str, default=None, help="Optional SQLite LocalRAGStore path (e.g. artifacts/coding_rag.db)")
    parser.add_argument("--top-k", type=int, default=2, help="Number of RAG chunks to retrieve per query")
    parser.add_argument("--ticks", type=int, default=4, help="Number of cyclic reasoning ticks (2..8)")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temp", type=float, default=0.3, help="Sampling temperature (0.0 = greedy)")
    parser.add_argument("--prompt", type=str, default=None, help="Single prompt (omit for interactive REPL)")
    parser.add_argument("--rag-context", type=str, default=None, help="Optional manual doc context")
    args = parser.parse_args()

    device = get_device()
    tok = ByteFallbackBPETokenizer.load(args.tokenizer)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = Carousel25M(ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Loaded {args.checkpoint} ({model.parameter_breakdown()['total']/1e6:.2f}M params) on {device} | ticks={args.ticks}")

    rag_store = LocalRAGStore(args.rag_db, dim=model.config.d_model) if args.rag_db else None
    embedder: SemanticEmbedder | None = None
    if rag_store is not None:
        if rag_store.dim != model.config.d_model:
            embedder = SemanticEmbedder(DEFAULT_EMBEDDER_MODEL, device=device)
        print(
            f"Loaded RAG DB {args.rag_db} ({len(rag_store._doc_ids):,} chunks, dim={rag_store.dim}, "
            f"embedder={embedder.model_id if embedder else 'prelude'})"
        )

    @torch.no_grad()
    def format_prompt(user_text: str) -> str:
        ctx = args.rag_context or ""
        if rag_store is not None:
            if embedder is not None:
                q_vec = embedder.encode([user_text], is_query=True)[0]
                hits = rag_store.search(query_vec=q_vec, query_text=user_text, top_k=args.top_k, alpha_dense=0.90, min_score=0.65)
            else:
                ids = torch.tensor([tok.encode(user_text, add_bos=True)[:256]], device=device)
                h, _, _ = model.encode_prelude(ids)
                q_vec = h.mean(dim=1).squeeze(0).float().cpu()
                hits = rag_store.search(query_vec=q_vec, query_text=user_text, top_k=args.top_k, alpha_dense=0.25, min_score=0.68)
            if hits:
                print("  [RAG hits]: " + ", ".join(f"{h.domain}:{h.title[:35]} ({h.score:.2f})" for h in hits))
                ctx = "\n".join(f"{h.title}: {h.content[:450]}" for h in hits)
        if ctx:
            return f"Q: Using the following documentation:\n{ctx}\n\nAnswer this question: {user_text} <ans> "
        return f"Q: {user_text} <ans> "

    def answer(user_text: str) -> str:
        prompt = format_prompt(user_text)
        resp = generate(model, tok, prompt, device, args.max_tokens, args.ticks, args.temp)
        # Self-RAG fallback: if the model detects the retrieved docs don't answer the question, retry without RAG
        if "does not contain the answer" in resp.lower() and "Using the following documentation:" in prompt:
            print("  [RAG rejected irrelevant docs -> answering directly]")
            resp = generate(model, tok, f"Q: {user_text} <ans> ", device, args.max_tokens, args.ticks, args.temp)
        return resp

    if args.prompt is not None:
        resp = answer(args.prompt)
        print(f"Prompt:   {args.prompt}")
        print(f"Response: {resp}")
        return

    print("Interactive Carousel-25M chat (type 'exit' to quit):")
    while True:
        try:
            user_text = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_text or user_text.lower() in ("exit", "quit"):
            break
        resp = answer(user_text)
        print(f"Carousel-25M> {resp}")


if __name__ == "__main__":
    main()
