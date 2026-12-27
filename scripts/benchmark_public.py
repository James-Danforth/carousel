"""Public benchmark harness for Carousel-25M vs open-weight HuggingFace baselines.

Evaluates on 100% open, ungated parquet datasets:
  1. WikiText-2 (Salesforce/wikitext) -> Bits-Per-Byte (BPB, tokenizer-agnostic!) + Perplexity
  2. Elastic Depth Curve -> WikiText-2 BPB across T=2, T=4, T=6 cyclic ticks
  3. ARC-Easy (allenai/ai2_arc) -> 0-shot multiple-choice log-likelihood accuracy
  4. BoolQ (google/boolq) -> 0-shot reading-comprehension yes/no accuracy
  5. HotpotQA 2-Hop RAG (hotpotqa/hotpot_qa) -> Retrieval-augmented F1 & Substring EM
  6. SQuAD v2 Calibration (rajpurkar/squad_v2) -> [FETCH_RAG] trigger Precision / Recall / F1

Usage:
  # Benchmark your trained RunPod Carousel-25M checkpoint (fast ~2-3 min on local GPU):
  python scripts/benchmark_public.py \
      --checkpoint artifacts/carousel25m_stage2_sft.pt \
      --tokenizer artifacts/tokenizer_8k.json \
      --out artifacts/public_benchmark_report.json

  # Also compare against open-weight HF baselines (requires `pip install transformers`):
  python scripts/benchmark_public.py \
      --checkpoint artifacts/carousel25m_stage2_sft.pt \
      --tokenizer artifacts/tokenizer_8k.json \
      --hf-baselines EleutherAI/pythia-70m HuggingFaceTB/SmolLM-135M
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from carousel.memory import ACTION_FETCH_RAG, ACTION_HALT_EMIT
from carousel.model import Carousel25M
from carousel.rag import LocalRAGStore
from carousel.tokenizer import ByteFallbackBPETokenizer, EOS_ID, PAD_ID
from carousel.train import get_device


def _normalize_ans(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return " ".join(s.split())


def _token_f1(pred: str, gold: str) -> float:
    p_toks = _normalize_ans(pred).split()
    g_toks = _normalize_ans(gold).split()
    if not p_toks or not g_toks:
        return 1.0 if p_toks == g_toks else 0.0
    common = sum((Counter(p_toks) & Counter(g_toks)).values())
    if common == 0:
        return 0.0
    prec = common / len(p_toks)
    rec = common / len(g_toks)
    return 2.0 * prec * rec / (prec + rec)


class CarouselEvaluator:
    """Unified evaluation wrapper for Carousel-25M."""

    def __init__(self, checkpoint: str, tokenizer: str, device: torch.device, num_ticks: int = 4) -> None:
        self.name = f"Carousel-25M (T={num_ticks})"
        self.device = device
        self.num_ticks = num_ticks
        self.tok = ByteFallbackBPETokenizer.load(tokenizer)
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
        self.cfg = ckpt["config"]
        self.model = Carousel25M(self.cfg).to(device).eval()
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        self.use_amp = device.type == "cuda" and self.amp_dtype != torch.float32
        self.param_count = self.model.parameter_breakdown()["total"]

    @torch.no_grad()
    def sequence_nll(self, text: str, max_tokens: int = 512, num_ticks: int | None = None) -> tuple[float, int, int]:
        """Return (total_nll_nats, num_scored_tokens, num_utf8_bytes)."""
        ids = self.tok.encode(text, add_bos=True)[:max_tokens]
        if len(ids) < 2:
            return 0.0, 0, 0
        x = torch.tensor([ids[:-1]], dtype=torch.long, device=self.device)
        y = torch.tensor([ids[1:]], dtype=torch.long, device=self.device)
        t_eval = num_ticks or self.num_ticks
        with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
            out = self.model(x, num_ticks=t_eval, return_intermediate_logits=False, use_tbptt=False, causal_bank=True)
            loss = F.cross_entropy(out.logits.float().reshape(-1, out.logits.shape[-1]), y.reshape(-1), reduction="sum")
        decoded = self.tok.decode(ids[1:])
        return float(loss.item()), len(ids) - 1, max(len(decoded.encode("utf-8")), 1)

    @torch.no_grad()
    def choice_logprob(self, prompt: str, completion: str) -> float:
        """Length-normalized log-likelihood of `completion` given `prompt`."""
        p_ids = self.tok.encode(prompt, add_bos=True)
        c_ids = self.tok.encode(completion, add_bos=False)
        if not c_ids:
            return -1e9
        full = (p_ids + c_ids)[-512:]
        c_len = min(len(c_ids), len(full) - 1)
        if c_len <= 0:
            return -1e9
        x = torch.tensor([full[:-1]], dtype=torch.long, device=self.device)
        y = torch.tensor([full[1:]], dtype=torch.long, device=self.device)
        with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
            out = self.model(x, num_ticks=self.num_ticks, return_intermediate_logits=False, use_tbptt=False, causal_bank=True)
            logp = F.log_softmax(out.logits.float(), dim=-1)
        # Score only the last c_len target tokens (the completion)
        target_slice = y[0, -c_len:]
        lp_slice = logp[0, -c_len:, :]
        token_lp = lp_slice.gather(1, target_slice.unsqueeze(-1)).squeeze(-1)
        return float(token_lp.mean().item())

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 48) -> str:
        ids = self.tok.encode(prompt, add_bos=True)[-460:]
        generated: list[int] = []
        for _ in range(max_new_tokens):
            x = torch.tensor([ids[-512:]], dtype=torch.long, device=self.device)
            with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                out = self.model(x, num_ticks=self.num_ticks, return_intermediate_logits=False, use_tbptt=False, causal_bank=True)
            next_id = int(out.logits[0, -1, :].argmax().item())
            if next_id in (EOS_ID, PAD_ID):
                break
            ids.append(next_id)
            generated.append(next_id)
            if len(generated) >= 6 and "\n" in self.tok.decode(generated[-2:]):
                break
        return self.tok.decode(generated).strip()

    @torch.no_grad()
    def predict_rag_action(self, prompt: str) -> int:
        ids = self.tok.encode(prompt, add_bos=True)[-512:]
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
            out = self.model(x, num_ticks=self.num_ticks, return_intermediate_logits=False, use_tbptt=False, causal_bank=True)
        if not out.action_logits:
            return ACTION_HALT_EMIT
        return int(out.action_logits[-1][0].argmax().item())

    @torch.no_grad()
    def embed_text(self, text: str) -> torch.Tensor:
        ids = self.tok.encode(text, add_bos=True)[:256]
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
            h, _, _ = self.model.encode_prelude(x)
        return h.mean(dim=1).squeeze(0).float().cpu()


class HFEvaluator:
    """Optional HuggingFace AutoModelForCausalLM baseline wrapper for apples-to-apples comparison."""

    def __init__(self, model_id: str, device: torch.device) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = model_id
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
        self.param_count = sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def sequence_nll(self, text: str, max_tokens: int = 512, num_ticks: int | None = None) -> tuple[float, int, int]:
        ids = self.tok.encode(text)[:max_tokens]
        if len(ids) < 2:
            return 0.0, 0, 0
        x = torch.tensor([ids[:-1]], dtype=torch.long, device=self.device)
        y = torch.tensor([ids[1:]], dtype=torch.long, device=self.device)
        out = self.model(x)
        loss = F.cross_entropy(out.logits.float().reshape(-1, out.logits.shape[-1]), y.reshape(-1), reduction="sum")
        decoded = self.tok.decode(ids[1:])
        return float(loss.item()), len(ids) - 1, max(len(decoded.encode("utf-8")), 1)

    @torch.no_grad()
    def choice_logprob(self, prompt: str, completion: str) -> float:
        p_ids = self.tok.encode(prompt)
        c_ids = self.tok.encode(completion, add_special_tokens=False)
        if not c_ids:
            return -1e9
        full = (p_ids + c_ids)[-512:]
        c_len = min(len(c_ids), len(full) - 1)
        if c_len <= 0:
            return -1e9
        x = torch.tensor([full[:-1]], dtype=torch.long, device=self.device)
        y = torch.tensor([full[1:]], dtype=torch.long, device=self.device)
        out = self.model(x)
        logp = F.log_softmax(out.logits.float(), dim=-1)
        target_slice = y[0, -c_len:]
        lp_slice = logp[0, -c_len:, :]
        return float(lp_slice.gather(1, target_slice.unsqueeze(-1)).squeeze(-1).mean().item())

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 48) -> str:
        inputs = self.tok(prompt, return_tensors="pt", truncation=True, max_length=460).to(self.device)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.tok.eos_token_id)
        gen_ids = out[0, inputs["input_ids"].shape[1] :]
        return self.tok.decode(gen_ids, skip_special_tokens=True).strip().split("\n")[0]


def eval_wikitext2(ev: Any, max_docs: int = 80, num_ticks: int | None = None) -> dict[str, float]:
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    total_nll = 0.0
    total_toks = 0
    total_bytes = 0
    buf: list[str] = []
    docs_used = 0
    for row in ds:
        txt = row["text"].strip()
        if not txt:
            continue
        buf.append(txt)
        if len(" ".join(buf)) >= 1800:
            nll, ntok, nbytes = ev.sequence_nll("\n".join(buf), max_tokens=512, num_ticks=num_ticks)
            total_nll += nll
            total_toks += ntok
            total_bytes += nbytes
            buf.clear()
            docs_used += 1
            if docs_used >= max_docs:
                break
    ce = total_nll / max(total_toks, 1)
    bpb = total_nll / (max(total_bytes, 1) * math.log(2.0))
    return {"ce": round(ce, 4), "ppl": round(math.exp(min(ce, 20.0)), 2), "bpb": round(bpb, 4), "chunks": docs_used}


def eval_arc_easy(ev: Any, max_items: int = 200) -> dict[str, float]:
    from datasets import load_dataset

    ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    correct = 0
    total = 0
    for row in ds:
        q = row["question"]
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        ans_key = row["answerKey"]
        if ans_key not in labels:
            continue
        prompt = f"Question: {q}\nAnswer:"
        scores = [ev.choice_logprob(prompt, " " + t) for t in texts]
        pred_label = labels[int(max(range(len(scores)), key=lambda i: scores[i]))]
        if pred_label == ans_key:
            correct += 1
        total += 1
        if total >= max_items:
            break
    return {"acc": round(correct / max(total, 1), 4), "correct": correct, "total": total}


def eval_boolq(ev: Any, max_items: int = 200) -> dict[str, float]:
    from datasets import load_dataset

    ds = load_dataset("google/boolq", split="validation")
    correct = 0
    total = 0
    for row in ds:
        prompt = f"Passage: {row['passage'][:900]}\nQuestion: {row['question']}?\nAnswer:"
        s_yes = ev.choice_logprob(prompt, " yes")
        s_no = ev.choice_logprob(prompt, " no")
        pred = s_yes > s_no
        if pred == bool(row["answer"]):
            correct += 1
        total += 1
        if total >= max_items:
            break
    return {"acc": round(correct / max(total, 1), 4), "correct": correct, "total": total}


def eval_hotpotqa_rag(ev: Any, max_items: int = 50) -> dict[str, float]:
    from datasets import load_dataset

    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation", streaming=True)
    f1_sum = 0.0
    em_sum = 0.0
    total = 0
    for row in ds:
        q = row["question"]
        ans = row["answer"]
        titles = row["context"]["title"]
        sents = row["context"]["sentences"]

        # Build a per-question LocalRAGStore over the 10 distractor Wikipedia docs
        dim = ev.cfg.d_model if isinstance(ev, CarouselEvaluator) else 16
        store = LocalRAGStore(":memory:", dim=dim)
        docs = [(f"d{i}", titles[i], " ".join(sents[i])[:900]) for i in range(len(titles))]
        if isinstance(ev, CarouselEvaluator):
            embs = torch.stack([ev.embed_text(f"{t}: {c}") for _, t, c in docs], dim=0)
            q_emb = ev.embed_text(q)
            store.add_documents(docs, embs)
            hits = store.search(query_vec=q_emb, query_text=q, top_k=2, auto_route=False)
        else:
            embs = torch.ones(len(docs), dim)
            store.add_documents(docs, embs)
            hits = store.search(query_text=q, top_k=2, auto_route=False)
        store.close()

        ctx = " ".join(f"{h.title}: {h.content[:350]}" for h in hits)
        if isinstance(ev, CarouselEvaluator):
            prompt = f"<rag_start> {ctx} <rag_end> Q: {q} <ans> "
        else:
            prompt = f"Context: {ctx}\nQ: {q}\nAnswer:"
        pred = ev.generate(prompt, max_new_tokens=24)
        f1_sum += _token_f1(pred, ans)
        if _normalize_ans(ans) and _normalize_ans(ans) in _normalize_ans(pred):
            em_sum += 1.0
        total += 1
        if total >= max_items:
            break
    return {"f1": round(f1_sum / max(total, 1), 4), "sub_em": round(em_sum / max(total, 1), 4), "total": total}


def eval_squad_v2_rag_calibration(ev: CarouselEvaluator, max_items: int = 100) -> dict[str, float]:
    from datasets import load_dataset

    ds = load_dataset("rajpurkar/squad_v2", split="validation", streaming=True)
    tp = fp = tn = fn = 0
    ans_cnt = unans_cnt = 0
    half = max_items // 2
    for row in ds:
        has_ans = len(row["answers"]["text"]) > 0
        if has_ans and ans_cnt >= half:
            continue
        if (not has_ans) and unans_cnt >= half:
            continue
        prompt = f"<rag_start> {row['context'][:800]} <rag_end> Q: {row['question']} <ans> "
        pred_action = ev.predict_rag_action(prompt)
        should_fetch = not has_ans
        did_fetch = pred_action == ACTION_FETCH_RAG
        if should_fetch and did_fetch:
            tp += 1
        elif (not should_fetch) and did_fetch:
            fp += 1
        elif (not should_fetch) and (not did_fetch):
            tn += 1
        else:
            fn += 1
        if has_ans:
            ans_cnt += 1
        else:
            unans_cnt += 1
        if ans_cnt >= half and unans_cnt >= half:
            break
    total = tp + fp + tn + fn
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-8)
    return {
        "acc": round((tp + tn) / max(total, 1), 4),
        "fetch_prec": round(prec, 4),
        "fetch_rec": round(rec, 4),
        "fetch_f1": round(f1, 4),
        "total": total,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Public Benchmark Harness for Carousel-25M")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to Carousel-25M checkpoint (.pt)")
    parser.add_argument("--tokenizer", type=str, required=True, help="Path to tokenizer.json")
    parser.add_argument("--ticks", type=int, default=4, help="Default evaluation cyclic ticks (default 4)")
    parser.add_argument("--hf-baselines", nargs="*", default=[], help="Optional HF model IDs to benchmark alongside Carousel-25M")
    parser.add_argument("--wikitext-chunks", type=int, default=60)
    parser.add_argument("--arc-items", type=int, default=200)
    parser.add_argument("--boolq-items", type=int, default=200)
    parser.add_argument("--hotpot-items", type=int, default=40)
    parser.add_argument("--squad-items", type=int, default=100)
    parser.add_argument("--out", type=str, default="artifacts/public_benchmark_report.json")
    args = parser.parse_args()

    device = get_device()
    t0 = time.perf_counter()
    report: dict[str, Any] = {"device": str(device), "models": {}}

    # 1. Evaluate Carousel-25M
    print(f"=== Benchmarking Carousel-25M ({args.checkpoint}) on {device} ===", flush=True)
    car = CarouselEvaluator(args.checkpoint, args.tokenizer, device, num_ticks=args.ticks)
    car_res: dict[str, Any] = {
        "params_M": round(car.param_count / 1e6, 2),
        "o1_memory_mb_32k": round((car.cfg.l1_slots * 2 + car.cfg.l2_slots * 2 + car.cfg.scratchpad_slots) * car.cfg.d_model * 2 / (1024**2), 3),
    }

    print("[1/5] WikiText-2 BPB & Elastic Depth (T=2, 4, 6)...", flush=True)
    car_res["wikitext2_by_tick"] = {
        f"T={t}": eval_wikitext2(car, max_docs=args.wikitext_chunks, num_ticks=t) for t in (2, 4, 6)
    }
    car_res["wikitext2"] = car_res["wikitext2_by_tick"][f"T={args.ticks}"]

    print("[2/5] ARC-Easy (0-shot)...", flush=True)
    car_res["arc_easy"] = eval_arc_easy(car, max_items=args.arc_items)

    print("[3/5] BoolQ (0-shot)...", flush=True)
    car_res["boolq"] = eval_boolq(car, max_items=args.boolq_items)

    print("[4/5] HotpotQA 2-Hop RAG...", flush=True)
    car_res["hotpotqa_rag"] = eval_hotpotqa_rag(car, max_items=args.hotpot_items)

    print("[5/5] SQuAD v2 [FETCH_RAG] Calibration...", flush=True)
    car_res["squad_v2_rag_cal"] = eval_squad_v2_rag_calibration(car, max_items=args.squad_items)

    report["models"][car.name] = car_res
    del car
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Optional HuggingFace baselines
    for hf_id in args.hf_baselines:
        print(f"\n=== Benchmarking HF Baseline: {hf_id} ===", flush=True)
        hf = HFEvaluator(hf_id, device)
        hf_res: dict[str, Any] = {"params_M": round(hf.param_count / 1e6, 2)}
        hf_res["wikitext2"] = eval_wikitext2(hf, max_docs=args.wikitext_chunks)
        hf_res["arc_easy"] = eval_arc_easy(hf, max_items=args.arc_items)
        hf_res["boolq"] = eval_boolq(hf, max_items=args.boolq_items)
        hf_res["hotpotqa_rag"] = eval_hotpotqa_rag(hf, max_items=args.hotpot_items)
        report["models"][hf_id] = hf_res
        del hf
        if device.type == "cuda":
            torch.cuda.empty_cache()

    report["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Print crisp summary table
    print("\n=== PUBLIC BENCHMARK SUMMARY ===")
    print(f"{'Model':28s} | {'Params':>7s} | {'WT2 BPB':>7s} | {'ARC-E':>6s} | {'BoolQ':>6s} | {'Hotpot F1':>9s}")
    print("-" * 78)
    for mname, mres in report["models"].items():
        print(
            f"{mname:28s} | {mres['params_M']:6.2f}M | "
            f"{mres['wikitext2']['bpb']:7.4f} | "
            f"{mres['arc_easy']['acc']*100:5.1f}% | "
            f"{mres['boolq']['acc']*100:5.1f}% | "
            f"{mres['hotpotqa_rag']['f1']*100:8.1f}%"
        )
    print(f"\nElastic Depth BPB (Carousel): {car_res['wikitext2_by_tick']}")
    print(f"SQuAD v2 [FETCH_RAG] Calibration: {car_res['squad_v2_rag_cal']}")
    print(f"Saved report -> {out_path} ({report['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
