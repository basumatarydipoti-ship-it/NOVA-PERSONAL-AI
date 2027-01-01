"""Lossless byte tokenizer and trainable byte-level BPE tokenizer for NOVA.

BPE merges are learned only from text explicitly supplied by the trainer.
The base byte alphabet guarantees that every UTF-8 input remains representable.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3
BYTE_OFFSET = 4
BASE_VOCAB_SIZE = 260
VOCAB_SIZE = BASE_VOCAB_SIZE


class ByteTokenizer:
    """Encode UTF-8 text as byte tokens with explicit sequence boundaries."""

    vocab_size = VOCAB_SIZE
    pad_id = PAD_ID
    bos_id = BOS_ID
    eos_id = EOS_ID
    unk_id = UNK_ID

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        tokens = [byte + BYTE_OFFSET for byte in text.encode("utf-8")]
        return [BOS_ID, *tokens, EOS_ID] if add_special_tokens else tokens

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = True) -> str:
        raw = bytearray()
        for token in token_ids:
            token = int(token)
            if token in (PAD_ID, BOS_ID, EOS_ID, UNK_ID):
                if skip_special_tokens:
                    continue
                raise ValueError("special tokens cannot be decoded as UTF-8 bytes")
            if not BYTE_OFFSET <= token < BASE_VOCAB_SIZE:
                raise ValueError(f"token id out of range: {token}")
            raw.append(token - BYTE_OFFSET)
        return raw.decode("utf-8", errors="replace")


class BPETokenizer:
    """Deterministic byte-level BPE with JSON persistence and byte fallback."""

    pad_id = PAD_ID
    bos_id = BOS_ID
    eos_id = EOS_ID
    unk_id = UNK_ID

    def __init__(self, merges: Iterable[tuple[int, int]] = ()) -> None:
        self.merges = [tuple(pair) for pair in merges]
        if any(len(pair) != 2 for pair in self.merges):
            raise ValueError("each BPE merge must contain two token ids")
        self._rebuild()

    def _rebuild(self) -> None:
        self.merge_ranks: dict[tuple[int, int], int] = {}
        self.expansions: dict[int, bytes] = {
            BYTE_OFFSET + value: bytes([value]) for value in range(256)
        }
        next_id = BASE_VOCAB_SIZE
        for rank, pair in enumerate(self.merges):
            left, right = pair
            if left not in self.expansions or right not in self.expansions:
                raise ValueError("BPE merge references an unknown earlier token")
            if pair in self.merge_ranks:
                raise ValueError("duplicate BPE merge")
            self.merge_ranks[pair] = rank
            self.expansions[next_id] = self.expansions[left] + self.expansions[right]
            next_id += 1
        self.vocab_size = next_id

    @classmethod
    def train(cls, texts: Iterable[str], *, vocab_size: int = 1000,
              min_frequency: int = 2) -> "BPETokenizer":
        """Learn deterministic merges from caller-provided training text."""
        if vocab_size < BASE_VOCAB_SIZE:
            raise ValueError(f"vocab_size must be at least {BASE_VOCAB_SIZE}")
        if min_frequency < 2:
            raise ValueError("min_frequency must be at least 2")
        sequences = []
        for text in texts:
            if not isinstance(text, str):
                raise TypeError("training texts must be strings")
            if text:
                sequences.append([byte + BYTE_OFFSET for byte in text.encode("utf-8")])
        merges: list[tuple[int, int]] = []
        next_id = BASE_VOCAB_SIZE
        while next_id < vocab_size:
            pairs: Counter[tuple[int, int]] = Counter()
            for sequence in sequences:
                pairs.update(zip(sequence, sequence[1:]))
            if not pairs:
                break
            pair, count = min(pairs.items(), key=lambda item: (-item[1], item[0]))
            if count < min_frequency:
                break
            merges.append(pair)
            for index, sequence in enumerate(sequences):
                merged: list[int] = []
                cursor = 0
                while cursor < len(sequence):
                    if cursor + 1 < len(sequence) and (sequence[cursor], sequence[cursor + 1]) == pair:
                        merged.append(next_id)
                        cursor += 2
                    else:
                        merged.append(sequence[cursor])
                        cursor += 1
                sequences[index] = merged
            next_id += 1
        return cls(merges)

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        sequence = [byte + BYTE_OFFSET for byte in text.encode("utf-8")]
        while len(sequence) > 1:
            best_rank = None
            best_pair = None
            for pair in zip(sequence, sequence[1:]):
                rank = self.merge_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank, best_pair = rank, pair
            if best_pair is None:
                break
            merged_id = BASE_VOCAB_SIZE + best_rank
            merged: list[int] = []
            cursor = 0
            while cursor < len(sequence):
                if cursor + 1 < len(sequence) and (sequence[cursor], sequence[cursor + 1]) == best_pair:
                    merged.append(merged_id)
                    cursor += 2
                else:
                    merged.append(sequence[cursor])
                    cursor += 1
            sequence = merged
        return [BOS_ID, *sequence, EOS_ID] if add_special_tokens else sequence

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = True) -> str:
        raw = bytearray()
        for token in token_ids:
            token = int(token)
            if token in (PAD_ID, BOS_ID, EOS_ID, UNK_ID):
                if skip_special_tokens:
                    continue
                raise ValueError("special tokens cannot be decoded as UTF-8 bytes")
            try:
                raw.extend(self.expansions[token])
            except KeyError as exc:
                raise ValueError(f"token id out of range: {token}") from exc
        return raw.decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(tokenizer_to_dict(self), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        return tokenizer_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))  # type: ignore[return-value]


def tokenizer_to_dict(tokenizer: ByteTokenizer | BPETokenizer) -> dict:
    """Return a safe, JSON-compatible tokenizer definition for checkpoints."""
    if isinstance(tokenizer, BPETokenizer):
        return {"format": "nova-byte-bpe-v1", "merges": [list(pair) for pair in tokenizer.merges]}
    if isinstance(tokenizer, ByteTokenizer):
        return {"format": "nova-byte-v1"}
    raise TypeError("unsupported NOVA tokenizer")


def tokenizer_from_dict(payload: dict | None) -> ByteTokenizer | BPETokenizer:
    """Restore a tokenizer; missing metadata means a legacy byte checkpoint."""
    if payload is None:
        return ByteTokenizer()
    if not isinstance(payload, dict):
        raise ValueError("invalid tokenizer metadata")
    if payload.get("format") == "nova-byte-v1":
        return ByteTokenizer()
    if payload.get("format") == "nova-byte-bpe-v1":
        merges = payload.get("merges")
        if not isinstance(merges, list) or any(
            not isinstance(pair, list) or len(pair) != 2 or
            any(not isinstance(value, int) for value in pair)
            for pair in merges
        ):
            raise ValueError("invalid tokenizer merges")
        return BPETokenizer(merges)
    raise ValueError("unsupported tokenizer format")


__all__ = [
    "PAD_ID", "BOS_ID", "EOS_ID", "UNK_ID", "BYTE_OFFSET",
    "BASE_VOCAB_SIZE", "VOCAB_SIZE", "ByteTokenizer", "BPETokenizer",
    "tokenizer_to_dict", "tokenizer_from_dict",
]
