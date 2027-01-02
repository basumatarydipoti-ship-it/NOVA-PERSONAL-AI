"""Second-generation decoder-only Transformer for isolated NOVA research.

Implements pre-normalized RMSNorm blocks, rotary positions, causal scaled-dot
product attention and SwiGLU feed-forward layers. It is a randomly initialised
research architecture, not a pretrained model or a production replacement.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class NovaV2Config:
    vocab_size: int = 4096
    max_sequence_length: int = 1024
    width: int = 256
    layers: int = 6
    heads: int = 8
    dropout: float = 0.0
    rope_theta: float = 10000.0
    ffn_multiplier: float = 8.0 / 3.0
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        if min(self.vocab_size, self.max_sequence_length, self.width, self.layers, self.heads) <= 0:
            raise ValueError("model dimensions must be positive")
        if self.width % self.heads:
            raise ValueError("width must be divisible by heads")
        if (self.width // self.heads) % 2:
            raise ValueError("rotary attention requires an even head dimension")
        if not math.isfinite(self.dropout) or not 0 <= self.dropout < 1:
            raise ValueError("dropout must be finite and in [0, 1)")
        if not math.isfinite(self.rope_theta) or self.rope_theta <= 0:
            raise ValueError("rope_theta must be finite and positive")
        if not math.isfinite(self.ffn_multiplier) or self.ffn_multiplier <= 0:
            raise ValueError("ffn_multiplier must be finite and positive")


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        variance = value.float().pow(2).mean(dim=-1, keepdim=True)
        normalized = value * torch.rsqrt(variance + self.eps).to(value.dtype)
        return normalized * self.weight


def _rotate_half(value: torch.Tensor) -> torch.Tensor:
    left, right = value.chunk(2, dim=-1)
    return torch.cat((-right, left), dim=-1)


def _apply_rotary(value: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    head_dim = value.size(-1)
    inverse = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=value.device, dtype=torch.float32) / head_dim)
    )
    angles = torch.outer(positions.to(torch.float32), inverse)
    embedding = torch.cat((angles, angles), dim=-1)
    cosine = embedding.cos().to(value.dtype)[None, None, :, :]
    sine = embedding.sin().to(value.dtype)[None, None, :, :]
    return value * cosine + _rotate_half(value) * sine


class V2Attention(nn.Module):
    def __init__(self, config: NovaV2Config) -> None:
        super().__init__()
        self.heads = config.heads
        self.head_dim = config.width // config.heads
        self.theta = config.rope_theta
        self.dropout = config.dropout
        self.qkv = nn.Linear(config.width, 3 * config.width, bias=False)
        self.output = nn.Linear(config.width, config.width, bias=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        batch, length, width = value.shape
        qkv = self.qkv(value).view(batch, length, 3, self.heads, self.head_dim)
        query, key, content = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        positions = torch.arange(length, device=value.device)
        query = _apply_rotary(query, positions, self.theta)
        key = _apply_rotary(key, positions, self.theta)
        attended = F.scaled_dot_product_attention(
            query, key, content, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).contiguous().view(batch, length, width)
        return self.output(attended)


class SwiGLU(nn.Module):
    def __init__(self, width: int, multiplier: float, dropout: float) -> None:
        super().__init__()
        hidden = max(64, int((width * multiplier + 63) // 64 * 64))
        self.gate = nn.Linear(width, hidden, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down(F.silu(self.gate(value)) * self.up(value)))


class V2Block(nn.Module):
    def __init__(self, config: NovaV2Config) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(config.width)
        self.attention = V2Attention(config)
        self.ffn_norm = RMSNorm(config.width)
        self.feed_forward = SwiGLU(config.width, config.ffn_multiplier, config.dropout)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = value + self.attention(self.attention_norm(value))
        return value + self.feed_forward(self.ffn_norm(value))


class NovaLanguageModelV2(nn.Module):
    def __init__(self, config: NovaV2Config | None = None) -> None:
        super().__init__()
        self.config = config or NovaV2Config()
        cfg = self.config
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.width)
        self.blocks = nn.ModuleList(V2Block(cfg) for _ in range(cfg.layers))
        self.final_norm = RMSNorm(cfg.width)
        self.lm_head = nn.Linear(cfg.width, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight

    def forward(
        self, input_ids: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if input_ids.ndim != 2 or input_ids.size(1) == 0:
            raise ValueError("input_ids must be a non-empty [batch, sequence] tensor")
        if input_ids.size(1) > self.config.max_sequence_length:
            raise ValueError("sequence exceeds configured context length")
        if torch.any(input_ids < 0) or torch.any(input_ids >= self.config.vocab_size):
            raise ValueError("input token id is outside the vocabulary")
        if targets is not None and targets.shape != input_ids.shape:
            raise ValueError("targets must match input_ids shape")
        value = self.token_embedding(input_ids)
        for block in self.blocks:
            value = block(value)
        logits = self.lm_head(self.final_norm(value))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100
            )
        return logits, loss

    def checkpoint_payload(self) -> dict:
        return {
            "architecture": "nova_v2_rope_rmsnorm_swiglu",
            "config": asdict(self.config),
            "state_dict": self.state_dict(),
        }


__all__ = ["NovaV2Config", "NovaLanguageModelV2", "RMSNorm"]
