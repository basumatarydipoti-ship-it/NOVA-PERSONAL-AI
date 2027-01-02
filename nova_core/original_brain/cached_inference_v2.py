"""V2.4: incremental KV-cached inference for the NOVA V2 decoder.

The cache is request-local, immutable by convention, and never serialized into
model checkpoints. This module does not change training or production runtime.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from .model_v2 import NovaLanguageModelV2, _apply_rotary


@dataclass(frozen=True)
class V2KVCache:
    """Per-layer projected keys and values for one active generation request."""

    layers: tuple[tuple[Tensor, Tensor], ...]
    sequence_length: int

    def __post_init__(self) -> None:
        if isinstance(self.sequence_length, bool) or not isinstance(self.sequence_length, int):
            raise ValueError("sequence_length must be an integer")
        if self.sequence_length < 0:
            raise ValueError("sequence_length cannot be negative")
        for key, value in self.layers:
            if key.ndim != 4 or value.shape != key.shape:
                raise ValueError("each cached key/value pair must have matching [batch, heads, seq, dim] shapes")
            if key.size(2) != self.sequence_length:
                raise ValueError("cached tensor length does not match sequence_length")


def cached_forward(
    model: NovaLanguageModelV2,
    input_ids: Tensor,
    cache: V2KVCache | None = None,
) -> tuple[Tensor, V2KVCache]:
    """Run new tokens and return logits plus an extended KV cache.

    With a cache, input_ids contains only tokens not already represented by it.
    Causal masking is explicit so multi-token continuation is correct too.
    """
    if not isinstance(model, NovaLanguageModelV2):
        raise TypeError("model must be a NovaLanguageModelV2")
    if input_ids.ndim != 2 or input_ids.size(1) == 0:
        raise ValueError("input_ids must be a non-empty [batch, sequence] tensor")
    if input_ids.dtype != torch.long:
        raise ValueError("input_ids must use torch.long")
    if input_ids.device != model.token_embedding.weight.device:
        raise ValueError("input_ids and model must be on the same device")
    if torch.any(input_ids < 0) or torch.any(input_ids >= model.config.vocab_size):
        raise ValueError("input token id is outside the vocabulary")
    past_length = 0 if cache is None else cache.sequence_length
    if past_length + input_ids.size(1) > model.config.max_sequence_length:
        raise ValueError("cached sequence exceeds configured context length")
    if cache is not None:
        if len(cache.layers) != len(model.blocks):
            raise ValueError("cache layer count does not match model")
        for key, value in cache.layers:
            expected = (input_ids.size(0), model.config.heads, past_length, model.config.width // model.config.heads)
            if tuple(key.shape) != expected or tuple(value.shape) != expected:
                raise ValueError("cache shape does not match model or input batch")

    value = model.token_embedding(input_ids)
    positions = torch.arange(past_length, past_length + input_ids.size(1), device=input_ids.device)
    new_layers: list[tuple[Tensor, Tensor]] = []
    query_length = input_ids.size(1)

    for index, block in enumerate(model.blocks):
        normalised = block.attention_norm(value)
        batch, length, width = normalised.shape
        attention = block.attention
        qkv = attention.qkv(normalised).view(batch, length, 3, attention.heads, attention.head_dim)
        query, key, content = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        query = _apply_rotary(query, positions, attention.theta)
        key = _apply_rotary(key, positions, attention.theta)
        if cache is not None:
            old_key, old_value = cache.layers[index]
            key = torch.cat((old_key, key), dim=2)
            content = torch.cat((old_value, content), dim=2)

        total_length = key.size(2)
        allowed = torch.arange(total_length, device=input_ids.device)[None, :] <= (
            past_length + torch.arange(query_length, device=input_ids.device)[:, None]
        )
        attended = F.scaled_dot_product_attention(
            query, key, content,
            attn_mask=allowed,
            dropout_p=attention.dropout if model.training else 0.0,
        )
        attended = attended.transpose(1, 2).contiguous().view(batch, query_length, width)
        value = value + attention.output(attended)
        value = value + block.feed_forward(block.ffn_norm(value))
        new_layers.append((key, content))

    logits = model.lm_head(model.final_norm(value))
    return logits, V2KVCache(tuple(new_layers), past_length + query_length)


class V2CachedGenerator:
    """Greedy autoregressive generation using one request-local KV cache."""

    def __init__(self, model: NovaLanguageModelV2) -> None:
        if not isinstance(model, NovaLanguageModelV2):
            raise TypeError("model must be a NovaLanguageModelV2")
        self.model = model

    @torch.inference_mode()
    def generate(
        self, input_ids: Tensor, *, max_new_tokens: int = 80, eos_id: int | None = None
    ) -> Tensor:
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a non-negative integer")
        if input_ids.ndim != 2 or input_ids.size(1) == 0:
            raise ValueError("input_ids must be a non-empty [batch, sequence] tensor")
        if input_ids.size(1) + max_new_tokens > self.model.config.max_sequence_length:
            raise ValueError("requested generation exceeds model context length")
        if eos_id is not None and (isinstance(eos_id, bool) or not isinstance(eos_id, int) or not 0 <= eos_id < self.model.config.vocab_size):
            raise ValueError("eos_id is outside the model vocabulary")
        self.model.eval()
        output = input_ids.clone()
        if max_new_tokens == 0:
            return output
        logits, cache = cached_forward(self.model, output)
        for _ in range(max_new_tokens):
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            output = torch.cat((output, next_token), dim=1)
            if eos_id is not None and torch.all(next_token == eos_id):
                break
            if output.size(1) >= self.model.config.max_sequence_length:
                break
            logits, cache = cached_forward(self.model, next_token, cache)
        return output


__all__ = ["V2KVCache", "cached_forward", "V2CachedGenerator"]
