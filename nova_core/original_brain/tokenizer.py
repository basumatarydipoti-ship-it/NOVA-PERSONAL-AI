"""Deterministic byte-level tokenizer for NOVA's first neural experiments.

This tokenizer has no external vocabulary/API dependency. It is deliberately
simple and lossless; a learned subword tokenizer can replace it later.
"""
from __future__ import annotations

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3
BYTE_OFFSET = 4
VOCAB_SIZE = 260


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
        if add_special_tokens:
            return [BOS_ID, *tokens, EOS_ID]
        return tokens

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = True) -> str:
        raw = bytearray()
        for token in token_ids:
            token = int(token)
            if token in (PAD_ID, BOS_ID, EOS_ID, UNK_ID):
                if skip_special_tokens:
                    continue
                raise ValueError("special tokens cannot be decoded as UTF-8 bytes")
            if not BYTE_OFFSET <= token < VOCAB_SIZE:
                raise ValueError(f"token id out of range: {token}")
            raw.append(token - BYTE_OFFSET)
        return raw.decode("utf-8", errors="replace")
