"""Pure Reasoning & Coding Benchmark Suite for Carousel-25M vs Open-Weight Baselines.

Evaluates 3 reasoning-focused benchmarks where closed-book trivia memorization is insufficient:
  1. GSM8K (openai/gsm8k) -> Multi-step math word-problem exact numeric accuracy
  2. MBPP (google-research-datasets/mbpp) -> Spec-to-Python unit-test execution pass@1 (3s sandboxed subprocess)
  3. Zero-Shot Unseen Doc-to-Code (2-Hop RAG) -> Brand-new invented API specs in LocalRAGStore
     (100% unmemorizable; grades 4-field accuracy & exact 4-of-4 synthesis)

Usage:
  python scripts/benchmark_reasoning.py \
      --checkpoint artifacts/carousel25m_stage2_sft.pt \
      --tokenizer artifacts/tokenizer_8k.json \
      --hf-baselines EleutherAI/pythia-70m HuggingFaceTB/SmolLM-135M Qwen/Qwen2.5-0.5B \
      --out artifacts/reasoning_benchmark_report.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

from carousel.rag import LocalRAGStore
from carousel.train import get_device
from scripts.benchmark_public import CarouselEvaluator, HFEvaluator


_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def _extract_last_number(text: str) -> str | None:
    if "####" in text:
        text = text.split("####")[-1]
    nums = _NUM_RE.findall(text)
    if not nums:
        return None
    val = nums[-1].replace(",", "").strip()
    try:
        f = float(val)
        return str(int(f)) if f.is_integer() else f"{f:.4f}".rstrip("0").rstrip(".")
    except ValueError:
        return val


def _extract_python_code(text: str) -> str:
    """Extract Python code block from model generation."""
    m = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    # Otherwise keep lines starting from first `def ` or `import `
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        if ln.lstrip().startswith(("def ", "import ", "from ")):
            return "\n".join(lines[i:]).strip()
    return text.strip()


def _run_python_tests(code: str, tests: list[str], timeout_sec: float = 3.0) -> bool:
    """Execute generated Python code + MBPP assertions in an isolated subprocess."""
    script = code + "\n\n" + "\n".join(tests) + "\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        return proc.returncode == 0
    except Exception:
        return False


def eval_gsm8k(ev: Any, max_items: int = 40) -> dict[str, Any]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    correct = 0
    total = 0
    for row in ds:
        q = row["question"].strip()
        gold = _extract_last_number(row["answer"])
        if isinstance(ev, CarouselEvaluator):
            prompt = f"Q: {q} Solve step by step and end with the final number. <ans> "
            pred_txt = ev.generate(prompt, max_new_tokens=96)
        else:
            prompt = f"Question: {q}\nLet's solve step by step.\nAnswer:"
            inputs = ev.tok(prompt, return_tensors="pt", truncation=True, max_length=400).to(ev.device)
            out = ev.model.generate(
                **inputs,
                max_new_tokens=96,
                do_sample=False,
                pad_token_id=ev.tok.eos_token_id,
            )
            pred_txt = ev.tok.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)

        pred = _extract_last_number(pred_txt)
        if gold is not None and pred == gold:
            correct += 1
        total += 1
        if total >= max_items:
            break
    return {"acc": round(correct / max(total, 1), 4), "correct": correct, "total": total}


def eval_mbpp(ev: Any, max_items: int = 40) -> dict[str, Any]:
    from datasets import load_dataset

    ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    passed = 0
    total = 0
    for row in ds:
        task_prompt = row["prompt"].strip()
        tests = list(row["test_list"])
        test_hint = tests[0] if tests else ""
        if isinstance(ev, CarouselEvaluator):
            prompt = f"Q: Write a Python function to solve this task: {task_prompt}\nExample test: {test_hint} <ans> "
            gen = ev.generate(prompt, max_new_tokens=128)
        else:
            prompt = f"# Task: {task_prompt}\n# Example test: {test_hint}\ndef "
            inputs = ev.tok(prompt, return_tensors="pt", truncation=True, max_length=380).to(ev.device)
            out = ev.model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,
                pad_token_id=ev.tok.eos_token_id,
            )
            gen = "def " + ev.tok.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)

        code = _extract_python_code(gen)
        if code and _run_python_tests(code, tests):
            passed += 1
        total += 1
        if total >= max_items:
            break
    return {"pass_at_1": round(passed / max(total, 1), 4), "passed": passed, "total": total}


def eval_unseen_doc2code_rag(ev: Any, max_items: int = 40, seed: int = 9999) -> dict[str, Any]:
    """Zero-shot 2-hop unseen API spec synthesis using LocalRAGStore (impossible to memorize)."""
    rng = random.Random(seed)
    roots = [
        "kestrel", "zephyr", "obsidian", "veridian", "solstice", "barium", "cobalt", "quartz",
        "meridian", "caldera", "tundra", "cygnus", "orion", "lyra", "draco", "vellum",
        "cinder", "halcyon", "prism", "talon", "vertex", "lattice", "beacon", "stride",
        "harbor", "canyon", "glacier", "monolith", "saffron", "amber", "garnet", "topaz",
        "basalt", "granite", "slate", "cedar", "spruce", "aspen", "birch", "willow",
    ]
    exact_hits = 0
    field_hits = 0
    total_fields = 0

    for i in range(max_items):
        root = roots[i % len(roots)] + str(i)
        ver = rng.choice(["v1", "v2", "v3", "v4"])
        method = rng.choice(["GET", "POST", "PUT", "DELETE", "PATCH"])
        prof = f"prof_{rng.randint(100, 999)}"
        scope = f"sc_{rng.randint(100, 999)}"
        header = f"X-{root.capitalize()}-Token"
        path = f"/{ver}/{root}"

        # Build 2 relevant docs + 6 distractors in a fresh LocalRAGStore
        docs = [
            (f"svc_{i}", f"Service svc_{root}", f"Service svc_{root} uses {method} {path} via call_{root} with auth={prof}."),
            (f"auth_{i}", f"Auth {prof}", f"Auth profile {prof} requires header {header} and scope={scope}."),
        ]
        for d in range(6):
            fake = f"decoy{i}_{d}"
            docs.append(
                (f"dec_{d}", f"Service svc_{fake}", f"Service svc_{fake} uses GET /v9/{fake} via call_{fake} with auth=prof_000 header X-Fake-{d} scope=sc_000.")
            )
        rng.shuffle(docs)

        dim = ev.cfg.d_model if isinstance(ev, CarouselEvaluator) else 16
        store = LocalRAGStore(":memory:", dim=dim)
        q_text = f"Write a function call for service svc_{root} using its documented method, path, header, and scope."
        if isinstance(ev, CarouselEvaluator):
            embs = torch.stack([ev.embed_text(f"{t}: {c}") for _, t, c in docs], dim=0)
            q_emb = ev.embed_text(f"svc_{root} {prof}")
            store.add_documents(docs, embs)
            hits = store.search(query_vec=q_emb, query_text=f"svc_{root} {prof}", top_k=3, auto_route=False)
        else:
            store.add_documents(docs, torch.ones(len(docs), dim))
            hits = store.search(query_text=f"svc_{root} {prof}", top_k=3, auto_route=False)
        store.close()

        ctx = " ".join(h.content for h in hits)
        if isinstance(ev, CarouselEvaluator):
            prompt = f"<rag_start> {ctx} <rag_end> Q: {q_text} <ans> "
            pred = ev.generate(prompt, max_new_tokens=64)
        else:
            prompt = (
                f"Documentation:\n{ctx}\n\n"
                f"Task: {q_text}\n"
                f"Format: call_<name>(method='...', path='...', header='...', scope='...')\n"
                f"Code: call_{root}("
            )
            inputs = ev.tok(prompt, return_tensors="pt", truncation=True, max_length=420).to(ev.device)
            out = ev.model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=False,
                pad_token_id=ev.tok.eos_token_id,
            )
            pred = f"call_{root}(" + ev.tok.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).split("\n")[0]

        checks = [
            method in pred,
            path in pred,
            header in pred,
            scope in pred,
        ]
        field_hits += sum(checks)
        total_fields += 4
        if all(checks):
            exact_hits += 1

    return {
        "exact_4of4": round(exact_hits / max(max_items, 1), 4),
        "field_acc": round(field_hits / max(total_fields, 1), 4),
        "exact_count": exact_hits,
        "total": max_items,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pure Reasoning & Coding Benchmarks for Carousel-25M")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--tokenizer", type=str, required=True)
    parser.add_argument("--ticks", type=int, default=4)
    parser.add_argument("--hf-baselines", nargs="*", default=[])
    parser.add_argument("--gsm8k-items", type=int, default=40)
    parser.add_argument("--mbpp-items", type=int, default=40)
    parser.add_argument("--doc2code-items", type=int, default=40)
    parser.add_argument("--out", type=str, default="artifacts/reasoning_benchmark_report.json")
    args = parser.parse_args()

    device = get_device()
    t0 = time.perf_counter()
    report: dict[str, Any] = {"device": str(device), "models": {}}

    # 1. Carousel-25M
    print(f"=== Reasoning Benchmarks: Carousel-25M ({args.checkpoint}) ===", flush=True)
    car = CarouselEvaluator(args.checkpoint, args.tokenizer, device, num_ticks=args.ticks)
    car_res: dict[str, Any] = {"params_M": round(car.param_count / 1e6, 2)}
    print("[1/3] GSM8K (multi-step math)...", flush=True)
    car_res["gsm8k"] = eval_gsm8k(car, max_items=args.gsm8k_items)
    print("[2/3] MBPP (Python unit-test pass@1)...", flush=True)
    car_res["mbpp"] = eval_mbpp(car, max_items=args.mbpp_items)
    print("[3/3] Zero-Shot Unseen Doc-to-Code (2-Hop RAG)...", flush=True)
    car_res["unseen_doc2code"] = eval_unseen_doc2code_rag(car, max_items=args.doc2code_items)
    report["models"][car.name] = car_res
    del car
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. HF Baselines
    for hf_id in args.hf_baselines:
        print(f"\n=== Reasoning Benchmarks: {hf_id} ===", flush=True)
        hf = HFEvaluator(hf_id, device)
        hf_res: dict[str, Any] = {"params_M": round(hf.param_count / 1e6, 2)}
        print("[1/3] GSM8K...", flush=True)
        hf_res["gsm8k"] = eval_gsm8k(hf, max_items=args.gsm8k_items)
        print("[2/3] MBPP...", flush=True)
        hf_res["mbpp"] = eval_mbpp(hf, max_items=args.mbpp_items)
        print("[3/3] Zero-Shot Unseen Doc-to-Code...", flush=True)
        hf_res["unseen_doc2code"] = eval_unseen_doc2code_rag(hf, max_items=args.doc2code_items)
        report["models"][hf_id] = hf_res
        del hf
        if device.type == "cuda":
            torch.cuda.empty_cache()

    report["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== REASONING & CODING BENCHMARK SUMMARY ===")
    print(f"{'Model':28s} | {'Params':>7s} | {'GSM8K':>6s} | {'MBPP p@1':>8s} | {'Doc2Code 4/4':>12s} | {'Doc2Code Field':>14s}")
    print("-" * 92)
    for mname, mres in report["models"].items():
        print(
            f"{mname:28s} | {mres['params_M']:6.2f}M | "
            f"{mres['gsm8k']['acc']*100:5.1f}% | "
            f"{mres['mbpp']['pass_at_1']*100:7.1f}% | "
            f"{mres['unseen_doc2code']['exact_4of4']*100:11.1f}% | "
            f"{mres['unseen_doc2code']['field_acc']*100:13.1f}%"
        )
    print(f"\nSaved report -> {out_path} ({report['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
