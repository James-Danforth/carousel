"""Benchmark and training datasets matching SPEC Section 5 (Phases 0-3).

All datasets are deterministic given a seed, support our V=8,192 ByteFallbackBPETokenizer
(or direct token-ID mode for pure MQAR stress tests), and work 100% offline.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset

from carousel.tokenizer import ANS_ID, BOS_ID, EOS_ID, PAD_ID, SEP_ID, ByteFallbackBPETokenizer

IGNORE_INDEX = -100


class MQARDataset(Dataset):
    """Multi-Query Associative Recall (Phase 0 & Phase 1).

    Format:
      [BOS] [key_1, val_1, distractors..., key_2, val_2, ..., SEP, key_q1, val_q1, ...]
    Loss & accuracy are evaluated strictly on the queried value tokens after SEP.
    Supports distractor lengths from 64 up to 8192 for Phase 1 memory stress tests.
    """

    def __init__(
        self,
        num_samples: int = 2000,
        seq_len: int = 256,
        num_kv_pairs: int = 16,
        num_queries: int = 8,
        vocab_size: int = 8192,
        key_vocab: int = 448,
        val_vocab: int = 512,
        seed: int = 42,
    ) -> None:
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.num_kv_pairs = num_kv_pairs
        self.num_queries = min(num_queries, num_kv_pairs)
        self.vocab_size = vocab_size
        self.seed = seed

        # Disjoint ID ranges so keys, values, and distractors are unambiguous
        self.key_start = 64
        self.key_end = self.key_start + max(key_vocab, num_kv_pairs)
        self.val_start = self.key_end
        self.val_end = self.val_start + max(val_vocab, num_kv_pairs)
        self.dist_start = max(self.val_end, 1024)
        self.dist_end = min(vocab_size, 4096)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rng = random.Random(self.seed + idx * 9973)
        keys = rng.sample(range(self.key_start, self.key_end), self.num_kv_pairs)
        vals = rng.sample(range(self.val_start, self.val_end), self.num_kv_pairs)

        # Query tail takes 1 (SEP) + 2 * num_queries tokens
        query_len = 1 + 2 * self.num_queries
        body_len = max(self.seq_len - 1 - query_len, 2 * self.num_kv_pairs)

        # Fill body with distractor tokens, then bury KV pairs at distinct positions
        body = [rng.randint(self.dist_start, self.dist_end - 1) for _ in range(body_len)]
        # Choose non-overlapping even positions for (key, val) pairs
        avail_slots = list(range(0, body_len - 1, 2))
        chosen_pos = sorted(rng.sample(avail_slots, self.num_kv_pairs))
        for pos, k, v in zip(chosen_pos, keys, vals):
            body[pos] = k
            body[pos + 1] = v

        # Pick queries (bias toward earlier pairs when seq_len is large to test retention)
        q_indices = rng.sample(range(self.num_kv_pairs), self.num_queries)
        query_seq: list[int] = [SEP_ID]
        for qi in q_indices:
            query_seq.append(keys[qi])
            query_seq.append(vals[qi])

        tokens = [BOS_ID] + body + query_seq
        tokens = tokens[: self.seq_len]
        if len(tokens) < self.seq_len:
            tokens = tokens + [PAD_ID] * (self.seq_len - len(tokens))

        input_ids = torch.tensor(tokens[:-1], dtype=torch.long)
        targets = torch.full((len(tokens) - 1,), IGNORE_INDEX, dtype=torch.long)

        # Mark ONLY the value token positions in the query tail as supervised targets
        # In `tokens`, query_seq starts at `sep_pos = 1 + len(body)`
        sep_pos = 1 + len(body)
        for q_i in range(self.num_queries):
            val_pos = sep_pos + 1 + 2 * q_i + 1  # position of val_qi in `tokens`
            if val_pos < len(tokens):
                # Predicting tokens[val_pos] from input_ids[val_pos - 1] (which is key_qi)
                targets[val_pos - 1] = tokens[val_pos]

        return {"input_ids": input_ids, "targets": targets}


class TinyStoriesSyntheticDataset(Dataset):
    """Compact narrative LM dataset for Phase 0 baseline perplexity & speed tracking."""

    _NAMES = ["Lily", "Tom", "Mia", "Ben", "Sam", "Zoe", "Leo", "Eva", "Max", "Ada"]
    _ANIMALS = ["cat", "dog", "bird", "fox", "rabbit", "duck", "turtle", "owl"]
    _PLACES = ["park", "garden", "forest", "beach", "meadow", "hill", "river", "pond"]
    _OBJECTS = ["red ball", "shiny key", "blue hat", "wooden box", "small bell", "gold coin"]
    _ACTIONS = ["found", "carried", "shared", "hid", "painted", "fixed", "washed"]
    _FEELINGS = ["happy", "proud", "excited", "calm", "curious", "grateful"]

    def __init__(
        self,
        tokenizer: ByteFallbackBPETokenizer,
        num_samples: int = 2000,
        seq_len: int = 128,
        seed: int = 101,
    ) -> None:
        self.tokenizer = tokenizer
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.seed = seed

    def __len__(self) -> int:
        return self.num_samples

    def _make_story(self, rng: random.Random) -> str:
        n1, n2 = rng.sample(self._NAMES, 2)
        ani = rng.choice(self._ANIMALS)
        place = rng.choice(self._PLACES)
        obj = rng.choice(self._OBJECTS)
        act = rng.choice(self._ACTIONS)
        feel = rng.choice(self._FEELINGS)
        return (
            f"One sunny morning, {n1} walked to the {place} with a little {ani}. "
            f"Near a tall tree, {n1} {act} a {obj}. "
            f"{n2} came by and asked about the {obj}. "
            f"Together, {n1} and {n2} played with the {ani} until sunset. "
            f"Everyone went home feeling very {feel}."
        )

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rng = random.Random(self.seed + idx * 7919)
        text = self._make_story(rng) + " " + self._make_story(rng)
        ids = self.tokenizer.encode(text, add_bos=True, add_eos=True)
        if len(ids) < self.seq_len + 1:
            ids = ids + [PAD_ID] * (self.seq_len + 1 - len(ids))
        else:
            ids = ids[: self.seq_len + 1]

        input_ids = torch.tensor(ids[:-1], dtype=torch.long)
        targets = torch.tensor(ids[1:], dtype=torch.long)
        targets[targets == PAD_ID] = IGNORE_INDEX
        return {"input_ids": input_ids, "targets": targets}


class MultiHopGraphDataset(Dataset):
    """Phase 2 Torture Test: Multi-hop graph reachability / path tracing.

    Example:
      Edges: N04->N11; N02->N09; N11->N07; N07->N15; ... | Query: 3 hops from N04 <ans> N15
    Requires iterative composition of hops across cycles T = 4..8.
    """

    def __init__(
        self,
        tokenizer: ByteFallbackBPETokenizer,
        num_samples: int = 3000,
        seq_len: int = 192,
        num_nodes: int = 24,
        min_hops: int = 2,
        max_hops: int = 5,
        seed: int = 202,
    ) -> None:
        self.tokenizer = tokenizer
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.num_nodes = num_nodes
        self.min_hops = min_hops
        self.max_hops = max_hops
        self.seed = seed

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rng = random.Random(self.seed + idx * 6151)
        hops = rng.randint(self.min_hops, self.max_hops)
        nodes = [f"N{i:02d}" for i in range(self.num_nodes)]
        chain = rng.sample(nodes, hops + 1)

        # Build functional graph (each node has 1 outgoing edge) with shuffled edges
        edges: dict[str, str] = {}
        for a, b in zip(chain[:-1], chain[1:]):
            edges[a] = b
        remaining = [n for n in nodes if n not in edges]
        for n in remaining[: min(10, len(remaining))]:
            edges[n] = rng.choice(nodes)

        edge_items = list(edges.items())
        rng.shuffle(edge_items)
        edge_str = "; ".join(f"{a}->{b}" for a, b in edge_items)
        prompt = f"GRAPH: {edge_str} <sep> HOPS={hops} START={chain[0]} <ans> "
        answer = f"{chain[-1]}"

        return _encode_qa_pair(self.tokenizer, prompt, answer, self.seq_len)


class LogicGridDataset(Dataset):
    """Phase 2 Torture Test: Constraint-satisfaction logic grid puzzles.

    Assigns 4 people to 4 distinct colors via elimination clues and asks for one person's color.
    """

    _PEOPLE = ["Alice", "Bob", "Carol", "Dave"]
    _COLORS = ["red", "blue", "green", "gold"]

    def __init__(
        self,
        tokenizer: ByteFallbackBPETokenizer,
        num_samples: int = 2500,
        seq_len: int = 192,
        seed: int = 303,
    ) -> None:
        self.tokenizer = tokenizer
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.seed = seed

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rng = random.Random(self.seed + idx * 5381)
        colors = list(self._COLORS)
        rng.shuffle(colors)
        assign = dict(zip(self._PEOPLE, colors))

        # Generate exact elimination clues so the solution is uniquely determined
        order = list(self._PEOPLE)
        rng.shuffle(order)
        p0, p1, p2, p3 = order
        clues = [
            f"{p0}=={assign[p0]}",
            f"{p1}!={assign[p2]}",
            f"{p1}!={assign[p3]}",
            f"{p2}!={assign[p3]}",
        ]
        rng.shuffle(clues)
        target_person = p3  # Requires full 3-step elimination!
        prompt = f"LOGIC: {'; '.join(clues)} <sep> {target_person}== <ans> "
        answer = assign[target_person]
        return _encode_qa_pair(self.tokenizer, prompt, answer, self.seq_len)


class JSONSpecExtractionDataset(Dataset):
    """Phase 2 Torture Test: Synthetic nested JSON spec cross-reference extraction."""

    _SERVICES = ["auth", "billing", "search", "ingest", "cache", "proxy"]
    _REGIONS = ["us-east", "us-west", "eu-west", "ap-south"]

    def __init__(
        self,
        tokenizer: ByteFallbackBPETokenizer,
        num_samples: int = 2500,
        seq_len: int = 256,
        seed: int = 404,
    ) -> None:
        self.tokenizer = tokenizer
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.seed = seed

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rng = random.Random(self.seed + idx * 4219)
        svcs = rng.sample(self._SERVICES, 4)
        dbs = {}
        services = {}
        for i, svc in enumerate(svcs):
            db_key = f"db{i}"
            port = rng.randint(5000, 9000)
            region = rng.choice(self._REGIONS)
            services[svc] = {"port": port, "db": db_key}
            dbs[db_key] = {"region": region, "replicas": rng.randint(1, 5)}

        spec = {"services": services, "dbs": dbs}
        target_svc = rng.choice(svcs)
        target_db = services[target_svc]["db"]
        target_region = dbs[target_db]["region"]

        prompt = f"SPEC: {json.dumps(spec, separators=(',', ':'))} <sep> {target_svc}.db.region <ans> "
        return _encode_qa_pair(self.tokenizer, prompt, target_region, self.seq_len)


@dataclass
class RAGSample:
    prompt: str
    answer: str
    doc_ids: list[str]
    needs_rag: bool


class MultiDocRAGDataset(Dataset):
    """Phase 3 Benchmark: Multi-document QA & spec-to-code synthesis over LocalRAGStore."""

    _ENDPOINTS = [
        ("users", "/v2/users", "X-User-Token", "GET", "list_users"),
        ("orders", "/v2/orders", "X-Order-Key", "POST", "create_order"),
        ("metrics", "/v1/metrics", "X-Metrics-Auth", "GET", "fetch_metrics"),
        ("alerts", "/v3/alerts", "X-Alert-Secret", "POST", "send_alert"),
        ("billing", "/v2/invoices", "X-Bill-Key", "GET", "get_invoices"),
        ("storage", "/v1/blobs", "X-Blob-Token", "PUT", "put_blob"),
        ("search", "/v2/query", "X-Search-Key", "POST", "run_query"),
        ("audit", "/v1/logs", "X-Audit-Token", "GET", "read_logs"),
    ]

    def __init__(
        self,
        tokenizer: ByteFallbackBPETokenizer,
        num_samples: int = 1200,
        seq_len: int = 192,
        include_retrieved_in_prompt: bool = True,
        seed: int = 505,
    ) -> None:
        self.tokenizer = tokenizer
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.include_retrieved_in_prompt = include_retrieved_in_prompt
        self.seed = seed

        # Build the external document corpus
        self.corpus: list[tuple[str, str, str]] = []
        for name, path, header, method, fn_name in self._ENDPOINTS:
            self.corpus.append(
                (
                    f"doc_route_{name}",
                    f"Route spec for {name}",
                    f"Service {name} uses {method} {path} via function {fn_name}.",
                )
            )
            self.corpus.append(
                (
                    f"doc_auth_{name}",
                    f"Auth spec for {name}",
                    f"Service {name} requires header {header}.",
                )
            )
        self.doc_map = {d[0]: d[2] for d in self.corpus}

    def __len__(self) -> int:
        return self.num_samples

    def get_sample(self, idx: int) -> RAGSample:
        rng = random.Random(self.seed + idx * 3571)
        name, path, header, method, fn_name = rng.choice(self._ENDPOINTS)
        doc_ids = [f"doc_route_{name}", f"doc_auth_{name}"]
        q_type = rng.randint(0, 1)
        if q_type == 0:
            q = f"Q: What HTTP method, path, and auth header does {name} require?"
            ans = f"{method} {path} {header}"
        else:
            q = f"Q: Synthesize call for {name} service."
            ans = f"{fn_name}('{method}','{path}','{header}')"
        return RAGSample(prompt=q, answer=ans, doc_ids=doc_ids, needs_rag=True)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        sample = self.get_sample(idx)
        if self.include_retrieved_in_prompt:
            ctx = " ".join(self.doc_map[did] for did in sample.doc_ids)
            full_prompt = f"<rag_start> {ctx} <rag_end> {sample.prompt} <ans> "
        else:
            full_prompt = f"{sample.prompt} <ans> "
        item = _encode_qa_pair(self.tokenizer, full_prompt, sample.answer, self.seq_len)
        item["needs_rag"] = torch.tensor(1 if sample.needs_rag else 0, dtype=torch.long)
        return item


def _encode_qa_pair(
    tokenizer: ByteFallbackBPETokenizer,
    prompt: str,
    answer: str,
    seq_len: int,
) -> dict[str, torch.Tensor]:
    """Encode prompt + answer with targets masked on prompt and active on answer+EOS."""
    p_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
    a_ids = tokenizer.encode(answer, add_bos=False, add_eos=True)
    full = p_ids + a_ids
    ans_start = len(p_ids)

    if len(full) > seq_len + 1:
        full = full[: seq_len + 1]
    elif len(full) < seq_len + 1:
        full = full + [PAD_ID] * (seq_len + 1 - len(full))

    input_ids = torch.tensor(full[:-1], dtype=torch.long)
    targets = torch.full((seq_len,), IGNORE_INDEX, dtype=torch.long)

    # Supervise only answer tokens (including EOS)
    end_pos = min(ans_start + len(a_ids), len(full))
    for pos in range(ans_start, end_pos):
        if pos - 1 >= 0 and pos - 1 < seq_len:
            targets[pos - 1] = full[pos]

    return {"input_ids": input_ids, "targets": targets}
