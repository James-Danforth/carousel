"""vLLM out-of-tree plugin for Carousel-25M (`vllm.general_plugins` entry point).

Registers `CarouselForCausalLM` with vLLM's ModelRegistry when vLLM is installed,
allowing vLLM to discover and load Carousel-25M checkpoints via its plugin API.

Note: Because Carousel-25M uses cyclic FWHT weight transforms and fixed O(1) L1/L2
slot memory rather than standard static PagedAttention KV caches, for local/production
serving with full Active RAG Bus + Global Cyclic Runtime support, you can also run
`python scripts/serve.py` directly (OpenAI-compatible /v1/chat/completions).
"""

from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn

from carousel.config import CarouselConfig
from carousel.model import Carousel25M


class CarouselForCausalLM(nn.Module):
    """vLLM-compatible wrapper around Carousel25M."""

    def __init__(self, *, vllm_config=None, prefix: str = "", config: CarouselConfig | None = None) -> None:
        super().__init__()
        if config is None and vllm_config is not None:
            hf_cfg = getattr(vllm_config.model_config, "hf_config", None)
            config = CarouselConfig(
                vocab_size=getattr(hf_cfg, "vocab_size", 8192),
                d_model=getattr(hf_cfg, "hidden_size", 512),
                n_heads=getattr(hf_cfg, "num_attention_heads", 8),
                l1_slots=getattr(hf_cfg, "l1_slots", 512),
                l2_slots=getattr(hf_cfg, "l2_slots", 64),
                scratchpad_slots=getattr(hf_cfg, "scratchpad_slots", 32),
            )
        self.config = config or CarouselConfig()
        self.model = Carousel25M(self.config)
        self.default_ticks = 4

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor | None = None,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
        num_ticks: int | None = None,
    ) -> torch.Tensor:
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        out = self.model(
            input_ids,
            num_ticks=num_ticks or self.default_ticks,
            return_intermediate_logits=False,
            use_tbptt=False,
            causal_bank=True,
        )
        return out.logits

    def compute_logits(self, hidden_states: torch.Tensor, sampling_metadata=None) -> torch.Tensor:
        # CarouselForCausalLM.forward already returns tied LM head logits
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.model.named_parameters())
        loaded: set[str] = set()
        for name, tensor in weights:
            clean = name.removeprefix("model.")
            if clean in params:
                params[clean].data.copy_(tensor.to(dtype=params[clean].dtype))
                loaded.add(name)
        return loaded


def register() -> None:
    """Entry point invoked automatically by vLLM via `vllm.general_plugins`."""
    try:
        from vllm import ModelRegistry
    except ImportError:
        return

    if "CarouselForCausalLM" not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model("CarouselForCausalLM", CarouselForCausalLM)
