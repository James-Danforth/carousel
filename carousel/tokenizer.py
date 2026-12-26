"""Compact V=8,192 byte-fallback BPE tokenizer for code, JSON, and English.

Layout:
- IDs 0..7: Special tokens (<pad>, <bos>, <eos>, <unk>, <rag_start>, <rag_end>, <sep>, <ans>)
- IDs 8..263: Raw byte fallback (0x00..0xFF) guaranteeing 100% lossless UTF-8 roundtrip
- IDs 264..8191: Learned BPE merges (up to vocab_size=8192)
"""

from __future__ import annotations

import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

SPECIAL_TOKENS = [
    "<pad>",
    "<bos>",
    "<eos>",
    "<unk>",
    "<rag_start>",
    "<rag_end>",
    "<sep>",
    "<ans>",
]

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3
RAG_START_ID = 4
RAG_END_ID = 5
SEP_ID = 6
ANS_ID = 7
BYTE_OFFSET = len(SPECIAL_TOKENS)  # 8
MERGE_OFFSET = BYTE_OFFSET + 256   # 264

# Pre-tokenization regex tuned for code, JSON, numbers, and English words
_PRETOK_RE = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z_]+| ?[0-9]+| ?[^\sA-Za-z0-9_]+|\s+(?!\S)|\s+"""
)


class ByteFallbackBPETokenizer:
    """Self-contained byte-fallback BPE tokenizer with V <= 8192."""

    def __init__(
        self,
        vocab_size: int = 8192,
        merges: list[tuple[int, int]] | None = None,
    ) -> None:
        self.vocab_size = vocab_size
        self.special_to_id = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
        self.id_to_special = {i: tok for i, tok in enumerate(SPECIAL_TOKENS)}
        self.merges: list[tuple[int, int]] = merges or []
        self._merge_ranks: dict[tuple[int, int], int] = {}
        self._id_to_bytes: dict[int, bytes] = {
            BYTE_OFFSET + b: bytes([b]) for b in range(256)
        }
        self._chunk_cache: dict[str, list[int]] = {}
        self._rebuild_tables()

    def _rebuild_tables(self) -> None:
        self._merge_ranks = {}
        self._chunk_cache.clear()
        self._id_to_bytes = {BYTE_OFFSET + b: bytes([b]) for b in range(256)}
        for idx, pair in enumerate(self.merges):
            new_id = MERGE_OFFSET + idx
            self._merge_ranks[pair] = idx
            self._id_to_bytes[new_id] = self._id_to_bytes[pair[0]] + self._id_to_bytes[pair[1]]

    @property
    def active_vocab_size(self) -> int:
        return MERGE_OFFSET + len(self.merges)

    def train(self, texts: list[str], target_vocab_size: int | None = None, min_freq: int = 2) -> None:
        """Train BPE merges over a list of strings (code, JSON, English)."""
        target = target_vocab_size or self.vocab_size
        num_merges = max(0, target - MERGE_OFFSET)

        # Count pre-tokenized byte sequences
        word_counts: Counter[tuple[int, ...]] = Counter()
        for text in texts:
            for chunk in _PRETOK_RE.findall(text):
                ids = tuple(BYTE_OFFSET + b for b in chunk.encode("utf-8"))
                if ids:
                    word_counts[ids] += 1

        merges: list[tuple[int, int]] = []
        for step in range(num_merges):
            pair_counts: Counter[tuple[int, int]] = Counter()
            for word, count in word_counts.items():
                if len(word) < 2:
                    continue
                for a, b in zip(word, word[1:]):
                    pair_counts[(a, b)] += count

            if not pair_counts:
                break
            best_pair, best_freq = pair_counts.most_common(1)[0]
            if best_freq < min_freq:
                break

            new_id = MERGE_OFFSET + step
            merges.append(best_pair)

            # Merge best_pair across all words
            a_t, b_t = best_pair
            new_word_counts: Counter[tuple[int, ...]] = Counter()
            for word, count in word_counts.items():
                if len(word) < 2:
                    new_word_counts[word] += count
                    continue
                merged: list[int] = []
                i = 0
                n = len(word)
                while i < n:
                    if i + 1 < n and word[i] == a_t and word[i + 1] == b_t:
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(word[i])
                        i += 1
                new_word_counts[tuple(merged)] += count
            word_counts = new_word_counts

        self.merges = merges
        self._rebuild_tables()

    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._chunk_cache.get(chunk)
        if cached is not None:
            return cached
        ids = [BYTE_OFFSET + b for b in chunk.encode("utf-8")]
        if not self._merge_ranks or len(ids) < 2:
            return ids
        while len(ids) >= 2:
            best_rank = None
            best_pair = None
            for a, b in zip(ids, ids[1:]):
                r = self._merge_ranks.get((a, b))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = (a, b)
            if best_pair is None or best_rank is None:
                break
            new_id = MERGE_OFFSET + best_rank
            a_t, b_t = best_pair
            out: list[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i + 1 < n and ids[i] == a_t and ids[i + 1] == b_t:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        if len(self._chunk_cache) < 65536:
            self._chunk_cache[chunk] = ids
        return ids

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        """Encode text into token IDs, preserving special tokens verbatim."""
        out: list[int] = []
        if add_bos:
            out.append(BOS_ID)

        # Split around special tokens if present
        special_pattern = "|".join(re.escape(s) for s in SPECIAL_TOKENS)
        parts = re.split(f"({special_pattern})", text)
        for part in parts:
            if not part:
                continue
            if part in self.special_to_id:
                out.append(self.special_to_id[part])
            else:
                for chunk in _PRETOK_RE.findall(part):
                    out.extend(self._encode_chunk(chunk))

        if add_eos:
            out.append(EOS_ID)
        return out

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        """Decode token IDs back to UTF-8 string."""
        chunks: list[str] = []
        byte_buf = bytearray()
        for tid in ids:
            if tid in self.id_to_special:
                if byte_buf:
                    chunks.append(byte_buf.decode("utf-8", errors="replace"))
                    byte_buf.clear()
                if not skip_special_tokens:
                    chunks.append(self.id_to_special[tid])
            elif tid in self._id_to_bytes:
                byte_buf.extend(self._id_to_bytes[tid])
        if byte_buf:
            chunks.append(byte_buf.decode("utf-8", errors="replace"))
        return "".join(chunks)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "vocab_size": self.vocab_size,
            "special_tokens": SPECIAL_TOKENS,
            "merges": [[a, b] for a, b in self.merges],
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> ByteFallbackBPETokenizer:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        merges = [(int(a), int(b)) for a, b in data.get("merges", [])]
        return cls(vocab_size=int(data.get("vocab_size", 8192)), merges=merges)
