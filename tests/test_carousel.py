"""Unit tests verifying every mathematical primitive and guardrail in SPEC.md."""

from __future__ import annotations

import torch

from carousel.config import CarouselConfig, DenseBaselineConfig
from carousel.fwht import CyclicLinear, HadamardTransform, fwht_butterfly
from carousel.losses import compute_carousel_loss
from carousel.memory import TwoTierSlotMemory
from carousel.model import Carousel25M, DenseTransformerBaseline
from carousel.optim import build_hybrid_optimizer
from carousel.rag import LocalRAGStore
from carousel.runtime import CarouselRuntime
from carousel.tokenizer import ByteFallbackBPETokenizer


def test_parameter_budget_matches_spec():
    model = Carousel25M(CarouselConfig())
    bd = model.parameter_breakdown()
    # SPEC Section 1 target: ~25.21M total
    assert 24.5e6 <= bd["total"] <= 26.0e6, f"Total params out of budget: {bd}"
    assert 4.1e6 <= bd["embeddings_tied"] <= 4.3e6
    assert 3.9e6 <= bd["prelude"] <= 4.1e6
    assert 11.8e6 <= bd["cyclic_core_base"] <= 12.2e6
    assert 1.2e6 <= bd["stage_transform_conditioner"] <= 1.6e6
    assert 0.8e6 <= bd["slot_memory_and_rag_bus"] <= 1.3e6
    assert 2.5e6 <= bd["coda"] <= 2.7e6


def test_fwht_orthogonality_and_butterfly_equivalence():
    torch.manual_seed(0)
    x = torch.randn(4, 16, 512)
    h = HadamardTransform(512)
    y_matmul = h(x)
    y_butt = fwht_butterfly(x)
    assert torch.allclose(y_matmul, y_butt, atol=1e-4, rtol=1e-4)
    # Involution / orthogonality: H(H(x)) == x
    assert torch.allclose(h(y_matmul), x, atol=1e-4, rtol=1e-4)
    # Non-power-of-2 block FWHT (d_ff = 1920 = 15 * 128) is also orthogonal
    x_ff = torch.randn(2, 8, 1920)
    h_ff = HadamardTransform(1920)
    assert torch.allclose(h_ff(h_ff(x_ff)), x_ff, atol=1e-4, rtol=1e-4)
    # Zero stored parameters in HadamardTransform
    assert sum(p.numel() for p in h.parameters()) == 0


def test_initialization_guardrails():
    model = Carousel25M(CarouselConfig())
    # anchor_alpha == 0.5
    assert torch.allclose(model.core.anchor_alpha, torch.full_like(model.core.anchor_alpha, 0.5))
    # D1 == 1, D2 == 1, B_t == 0
    for m in model.modules():
        if isinstance(m, CyclicLinear):
            assert torch.allclose(m.d1, torch.ones_like(m.d1))
            assert torch.allclose(m.d2, torch.ones_like(m.d2))
            if m.bridge_b is not None:
                assert torch.allclose(m.bridge_b, torch.zeros_like(m.bridge_b))


def test_slot_memory_ste_and_constant_bank_size():
    mem = TwoTierSlotMemory(d_model=64, l1_slots=16, l2_slots=4, scratchpad_slots=4, write_chunk_size=8)
    x_short = torch.randn(2, 16, 64, requires_grad=True)
    x_long = torch.randn(2, 128, 64)

    state_s, stats_s = mem.ingest_sequence(x_short)
    state_l, _ = mem.ingest_sequence(x_long)

    # Strictly O(1) memory size regardless of sequence length N
    bk_s, bv_s = state_s.concat_bank()
    bk_l, bv_l = state_l.concat_bank()
    assert bk_s.shape == (2, 16 + 4 + 4, 64)
    assert bk_l.shape == (2, 16 + 4 + 4, 64)

    # STE backward gradient flows into write projections and input
    loss = bk_s.pow(2).mean() + stats_s.gammas.mean()
    loss.backward()
    assert x_short.grad is not None and x_short.grad.abs().sum() > 0
    assert mem.write_k.weight.grad is not None and mem.write_k.weight.grad.abs().sum() > 0


def test_carousel_forward_tbptt_and_loss():
    cfg = CarouselConfig(
        vocab_size=256,
        d_model=64,
        n_heads=4,
        prelude_d_ff=128,
        core_d_ff=128,
        coda_d_ff=64,
        l1_slots=16,
        l2_slots=4,
        scratchpad_slots=4,
        bridge_rank=4,
        tbptt_steps=2,
    )
    model = Carousel25M(cfg)
    model.train()
    opt = build_hybrid_optimizer(model, lr_muon=0.01, lr_adamw=1e-3)
    assert opt.muon_opt is not None

    x = torch.randint(0, 256, (2, 24))
    y = torch.randint(0, 256, (2, 24))
    out = model(x, num_ticks=5, return_intermediate_logits=True, use_tbptt=True)
    assert out.logits.shape == (2, 24, 256)
    # TBPTT window = 2 -> only last intermediate tick (t=3) collected before final (t=4)
    assert len(out.tick_logits) == 1

    bd = compute_carousel_loss(out, y, step=10, sparsity_warmup_steps=2000)
    bd.total.backward()
    opt.step()
    opt.zero_grad()


def test_global_carousel_runtime_and_rag():
    cfg = CarouselConfig(
        vocab_size=256,
        d_model=64,
        n_heads=4,
        prelude_d_ff=128,
        core_d_ff=128,
        coda_d_ff=64,
        l1_slots=16,
        l2_slots=4,
        scratchpad_slots=4,
        bridge_rank=4,
    )
    model = Carousel25M(cfg).eval()
    store = LocalRAGStore(":memory:", dim=64)
    docs = [("d1", "Auth", "Header X-Auth"), ("d2", "Port", "Port 8080")]
    store.add_documents(docs, torch.randn(2, 64))

    def rag_fn(q: torch.Tensor):
        hits = store.search(query_vec=q, top_k=1)
        return [(h.content, torch.randint(8, 128, (6,))) for h in hits]

    rt = CarouselRuntime(model, rag_lookup_fn=rag_fn, entropy_early_exit=0.0)
    rt.enqueue(1, torch.randint(8, 256, (1, 12)), max_ticks=3)
    rt.enqueue(2, torch.randint(8, 256, (1, 18)), max_ticks=4)
    done = rt.run_until_empty()
    assert set(done.keys()) == {1, 2}
    assert done[1].output_logits is not None and done[1].output_logits.shape == (1, 12, 256)
    assert done[2].output_logits is not None and done[2].output_logits.shape == (1, 18, 256)
    store.close()


def test_tokenizer_lossless_byte_fallback():
    tok = ByteFallbackBPETokenizer(vocab_size=8192)
    sample = 'def foo(x): return {"key": "hello 🌍", "val": 42}'
    tok.train([sample] * 20, target_vocab_size=320, min_freq=2)
    ids = tok.encode(sample, add_bos=True, add_eos=True)
    assert tok.decode(ids, skip_special_tokens=True) == sample


def test_strict_causality_no_future_leakage():
    """Verify modifying future answer tokens has ZERO effect on earlier logits."""
    cfg = CarouselConfig(
        vocab_size=256,
        d_model=64,
        n_heads=4,
        prelude_d_ff=128,
        core_d_ff=128,
        coda_d_ff=64,
        l1_slots=32,
        l2_slots=4,
        scratchpad_slots=4,
        write_chunk_size=8,
        bridge_rank=4,
    )
    model = Carousel25M(cfg).eval()
    torch.manual_seed(123)
    x1 = torch.randint(8, 256, (1, 48))
    x2 = x1.clone()
    # Mutate future answer tokens at positions 32..47
    x2[:, 32:] = torch.randint(8, 256, (1, 16))
    prompt_mask = torch.zeros(1, 48, dtype=torch.bool)
    prompt_mask[:, :32] = True

    with torch.no_grad():
        out1 = model(x1, num_ticks=3, memory_write_mask=prompt_mask, causal_bank=True)
        out2 = model(x2, num_ticks=3, memory_write_mask=prompt_mask, causal_bank=True)

    # Logits at positions 0..31 (and specifically position 31 predicting token 32)
    # MUST be 100% identical despite completely different future tokens 32..47!
    max_diff = (out1.logits[:, :32, :] - out2.logits[:, :32, :]).abs().max().item()
    assert max_diff < 1e-5, f"Future token leakage detected! max_diff={max_diff}"


def test_rag_domain_routing():
    store = LocalRAGStore(":memory:", dim=16)
    e = torch.ones(3, 16)
    store.add_documents(
        [
            ("py1", "Python JSON", "Use json.loads in Python to parse strings", "python"),
            ("rs1", "Rust Serde", "Use serde_json::from_str in Rust to parse strings", "rust"),
            ("tf1", "Terraform Pod", "Use runpod_pod resource in Terraform HCL", "terraform"),
        ],
        e,
    )
    py_hits = store.search(query_text="How do I parse strings in Python?", top_k=1)
    assert len(py_hits) == 1 and py_hits[0].domain == "python"
    rs_hits = store.search(query_text="How do I parse strings in Rust?", top_k=1)
    assert len(rs_hits) == 1 and rs_hits[0].domain == "rust"
    tf_hits = store.search(query_text="How do I declare a Terraform resource?", top_k=1)
    assert len(tf_hits) == 1 and tf_hits[0].domain == "terraform"
    store.close()


def test_grad_checkpoint_exact_gradient_parity() -> None:
    """grad_checkpoint=True must produce identical gradients to grad_checkpoint=False across all ticks."""
    torch.manual_seed(0)
    cfg = CarouselConfig(
        vocab_size=256,
        d_model=64,
        n_heads=2,
        prelude_d_ff=128,
        core_d_ff=128,
        coda_d_ff=128,
        l1_slots=16,
        l2_slots=4,
        scratchpad_slots=4,
    )
    model = Carousel25M(cfg)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if any(k in name for k in ("d1", "d2", "bridge_b", "anchor_alpha")):
                p.normal_(0.0, 0.5)

    x = torch.randint(1, 256, (2, 16))

    model.zero_grad()
    out_ref = model(x, num_ticks=4, use_tbptt=False, grad_checkpoint=False)
    out_ref.logits.pow(2).mean().backward()
    grads_ref = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    model.zero_grad()
    out_ckpt = model(x, num_ticks=4, use_tbptt=False, grad_checkpoint=True)
    out_ckpt.logits.pow(2).mean().backward()
    grads_ckpt = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    assert set(grads_ref.keys()) == set(grads_ckpt.keys())
    max_diff = max((grads_ref[n] - grads_ckpt[n]).abs().max().item() for n in grads_ref)
    assert max_diff < 1e-5, f"grad_checkpoint gradient mismatch: max_diff={max_diff}"
