"""Small decoder-only Transformer language model for NOVA experiments.

PyTorch is an optional research dependency and is not imported by production
NOVA. This is a trainable starter model, not a pretrained capable assistant.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .tokenizer import EOS_ID


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 260
    max_sequence_length: int = 256
    width: int = 128
    layers: int = 4
    heads: int = 4
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.width % self.heads:
            raise ValueError("width must be divisible by heads")
        if min(self.vocab_size, self.max_sequence_length, self.width,
               self.layers, self.heads) <= 0:
            raise ValueError("model dimensions must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


class CausalBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.width)
        self.attention = nn.MultiheadAttention(
            config.width, config.heads, dropout=config.dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(config.width)
        self.feed_forward = nn.Sequential(
            nn.Linear(config.width, config.width * 4),
            nn.GELU(),
            nn.Linear(config.width * 4, config.width),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = x.size(1)
        causal_mask = torch.triu(
            torch.ones(length, length, device=x.device, dtype=torch.bool), diagonal=1
        )
        normalized = self.norm1(x)
        attended, _ = self.attention(
            normalized, normalized, normalized, attn_mask=causal_mask,
            need_weights=False,
        )
        x = x + attended
        return x + self.feed_forward(self.norm2(x))


class NovaLanguageModel(nn.Module):
    """A compact causal language model with controllable next-token sampling."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        c = self.config
        self.token_embedding = nn.Embedding(c.vocab_size, c.width)
        self.position_embedding = nn.Embedding(c.max_sequence_length, c.width)
        self.blocks = nn.ModuleList(CausalBlock(c) for _ in range(c.layers))
        self.final_norm = nn.LayerNorm(c.width)
        self.output = nn.Linear(c.width, c.vocab_size, bias=False)
        self.output.weight = self.token_embedding.weight

    def forward(
        self, input_ids: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        batch, length = input_ids.shape
        if length == 0:
            raise ValueError("input_ids must contain at least one token")
        if length > self.config.max_sequence_length:
            raise ValueError("sequence exceeds configured context length")
        if torch.any(input_ids < 0) or torch.any(input_ids >= self.config.vocab_size):
            raise ValueError("input token id is outside the vocabulary")
        if targets is not None and targets.shape != input_ids.shape:
            raise ValueError("targets must have the same shape as input_ids")
        positions = torch.arange(length, device=input_ids.device).expand(batch, length)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        for block in self.blocks:
            x = block(x)
        logits = self.output(self.final_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 40,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        eos_id: int | None = EOS_ID,
    ) -> torch.Tensor:
        """Sample tokens with optional filtering, repetition penalty and EOS stop.

        top_k=0 and top_p=1.0 disable filtering. Finished batch rows are padded
        with EOS while other rows continue generating.
        """
        if input_ids.ndim != 2 or input_ids.size(1) == 0:
            raise ValueError("input_ids must be a non-empty [batch, sequence] tensor")
        if torch.any(input_ids < 0) or torch.any(input_ids >= self.config.vocab_size):
            raise ValueError("input token id is outside the vocabulary")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if top_k < 0:
            raise ValueError("top_k must be non-negative")
        if not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if repetition_penalty < 1.0:
            raise ValueError("repetition_penalty must be at least 1")
        if eos_id is not None and not 0 <= eos_id < self.config.vocab_size:
            raise ValueError("eos_id is outside the vocabulary")

        self.eval()
        generated = input_ids.clone()
        finished = torch.zeros(generated.size(0), dtype=torch.bool, device=generated.device)
        for _ in range(max_new_tokens):
            context = generated[:, -self.config.max_sequence_length:]
            logits, _ = self(context)
            next_logits = logits[:, -1, :].clone()

            if repetition_penalty > 1.0:
                for row in range(generated.size(0)):
                    seen = generated[row].unique()
                    values = next_logits[row, seen]
                    next_logits[row, seen] = torch.where(
                        values < 0, values * repetition_penalty,
                        values / repetition_penalty,
                    )

            next_logits = next_logits / temperature
            if top_k:
                count = min(top_k, next_logits.size(-1))
                threshold = torch.topk(next_logits, count, dim=-1).values[:, -1, None]
                next_logits = next_logits.masked_fill(next_logits < threshold, float("-inf"))

            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(next_logits, descending=True, dim=-1)
                cumulative = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                remove = cumulative - F.softmax(sorted_logits, dim=-1) >= top_p
                sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                filtered = torch.full_like(next_logits, float("-inf"))
                next_logits = filtered.scatter(1, sorted_indices, sorted_logits)

            next_tokens = torch.multinomial(F.softmax(next_logits, dim=-1), num_samples=1)
            if eos_id is not None:
                eos_tokens = torch.full_like(next_tokens, eos_id)
                next_tokens = torch.where(finished[:, None], eos_tokens, next_tokens)
                finished = finished | (next_tokens[:, 0] == eos_id)
            generated = torch.cat((generated, next_tokens), dim=1)
            if eos_id is not None and bool(torch.all(finished)):
                break
        return generated

    def checkpoint_payload(self) -> dict:
        return {"config": asdict(self.config), "state_dict": self.state_dict()}
