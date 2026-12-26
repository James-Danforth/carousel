"""Interactive CLI to query a trained Carousel-25M checkpoint (with optional RAG docs)."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from carousel.model import Carousel25M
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
        x = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            pmask = torch.zeros((1, len(ids)), dtype=torch.bool, device=device)
            pmask[:, :prompt_len] = True
            out = model(x, num_ticks=num_ticks, use_tbptt=False, memory_write_mask=pmask, causal_bank=True)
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
    return tokenizer.decode(generated, skip_special_tokens=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Query a trained Carousel-25M checkpoint")
    parser.add_argument("--checkpoint", type=str, default="artifacts/carousel25m_20x_gauntlet.pt")
    parser.add_argument("--tokenizer", type=str, default="artifacts/tokenizer.json")
    parser.add_argument("--ticks", type=int, default=4, help="Number of cyclic reasoning ticks (2..8)")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--temp", type=float, default=0.0, help="0.0 = greedy")
    parser.add_argument("--prompt", type=str, default=None, help="Single prompt (omit for interactive REPL)")
    parser.add_argument("--rag-context", type=str, default=None, help="Optional retrieved doc context")
    args = parser.parse_args()

    device = get_device()
    tok = ByteFallbackBPETokenizer.load(args.tokenizer)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = Carousel25M(ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Loaded {args.checkpoint} ({model.parameter_breakdown()['total']/1e6:.2f}M params) on {device} | ticks={args.ticks}")

    def format_prompt(user_text: str) -> str:
        if args.rag_context:
            return f"<rag_start> {args.rag_context} <rag_end> Q: {user_text} <ans> "
        return f"Q: {user_text} <ans> "

    if args.prompt is not None:
        resp = generate(model, tok, format_prompt(args.prompt), device, args.max_tokens, args.ticks, args.temp)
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
        resp = generate(model, tok, format_prompt(user_text), device, args.max_tokens, args.ticks, args.temp)
        print(f"Carousel-25M> {resp}")


if __name__ == "__main__":
    main()
