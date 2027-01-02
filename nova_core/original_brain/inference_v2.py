"""Checkpoint-backed inference for NOVA's isolated V2 Transformer."""
from __future__ import annotations

from pathlib import Path
from threading import RLock
import math

import torch

from .model_v2 import NovaLanguageModelV2, NovaV2Config
from .tokenizer import tokenizer_from_dict


class V2InferenceEngine:
    """Loads only a V2 checkpoint and performs bounded autoregressive sampling."""

    def __init__(self, checkpoint_path: str | Path, *, device: str = "cpu") -> None:
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        self.checkpoint_path = Path(checkpoint_path).resolve()
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(self.checkpoint_path)
        self.device = torch.device(device)
        payload = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
        if not isinstance(payload, dict) or payload.get("architecture") != "nova_v2_rope_rmsnorm_swiglu":
            raise ValueError("checkpoint is not a NOVA V2 checkpoint")
        if not isinstance(payload.get("config"), dict) or "state_dict" not in payload:
            raise ValueError("invalid NOVA V2 checkpoint format")
        self.config = NovaV2Config(**payload["config"])
        self.tokenizer = tokenizer_from_dict(payload.get("tokenizer"))
        if self.tokenizer.vocab_size != self.config.vocab_size:
            raise ValueError("checkpoint tokenizer and model vocabulary sizes do not match")
        self.model = NovaLanguageModelV2(self.config).to(self.device)
        self.model.load_state_dict(payload["state_dict"], strict=True)
        self.model.eval()
        self._lock = RLock()

    @property
    def model_info(self) -> dict:
        return {
            "model": "NOVA Original Brain V2",
            "checkpoint": self.checkpoint_path.name,
            "device": str(self.device),
            "context_length": self.config.max_sequence_length,
            "vocab_size": self.config.vocab_size,
            "ready": True,
        }

    def generate(self, prompt: str, *, max_new_tokens: int = 80,
                 temperature: float = 0.8, top_k: int = 40,
                 top_p: float = 0.95, repetition_penalty: float = 1.05) -> dict:
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 16000:
            raise ValueError("prompt must be non-empty and at most 16000 characters")
        if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or not 1 <= max_new_tokens <= 512:
            raise ValueError("max_new_tokens must be between 1 and 512")
        if not math.isfinite(temperature) or not 0.05 <= temperature <= 2.0:
            raise ValueError("temperature must be between 0.05 and 2.0")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or not 0 <= top_k <= self.config.vocab_size:
            raise ValueError("top_k is outside the model vocabulary")
        if not math.isfinite(top_p) or not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if not math.isfinite(repetition_penalty) or not 1.0 <= repetition_penalty <= 2.0:
            raise ValueError("repetition_penalty must be between 1 and 2")
        ids = self.tokenizer.encode(prompt)
        ids = ids[-self.config.max_sequence_length:]
        generated = []
        with self._lock, torch.inference_mode():
            for _ in range(max_new_tokens):
                context = ids[-self.config.max_sequence_length:]
                input_ids = torch.tensor([context], dtype=torch.long, device=self.device)
                logits, _ = self.model(input_ids)
                scores = logits[0, -1, :].float()
                if generated and repetition_penalty > 1:
                    for token_id in set(generated):
                        scores[token_id] = scores[token_id] / repetition_penalty if scores[token_id] > 0 else scores[token_id] * repetition_penalty
                scores = scores / temperature
                if top_k:
                    threshold = torch.topk(scores, min(top_k, scores.numel())).values[-1]
                    scores = scores.masked_fill(scores < threshold, float("-inf"))
                probs = torch.softmax(scores, dim=-1)
                if top_p < 1.0:
                    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                    cumulative = torch.cumsum(sorted_probs, dim=-1)
                    remove = cumulative - sorted_probs >= top_p
                    sorted_probs[remove] = 0
                    probs = torch.zeros_like(probs).scatter(0, sorted_indices, sorted_probs)
                    probs = probs / probs.sum().clamp_min(1e-12)
                next_id = int(torch.multinomial(probs, num_samples=1).item())
                if next_id == self.tokenizer.eos_id:
                    break
                ids.append(next_id)
                generated.append(next_id)
        return {
            "text": self.tokenizer.decode(generated),
            "generated_tokens": len(generated),
            "model": self.model_info,
        }


__all__ = ["V2InferenceEngine"]
