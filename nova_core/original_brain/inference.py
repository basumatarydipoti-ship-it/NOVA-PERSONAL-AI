"""Checkpoint-backed inference engine for NOVA's original language model."""
from __future__ import annotations

from pathlib import Path
from threading import RLock

import torch

from .model import ModelConfig, NovaLanguageModel
from .tokenizer import tokenizer_from_dict


class InferenceEngine:
    """Loads one verified checkpoint and provides bounded text generation."""

    def __init__(self, checkpoint_path: str | Path, *, device: str = "cpu") -> None:
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        self.checkpoint_path = Path(checkpoint_path).resolve()
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(self.checkpoint_path)
        self.device = torch.device(device)
        payload = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
        if not isinstance(payload, dict) or not isinstance(payload.get("config"), dict) or "state_dict" not in payload:
            raise ValueError("invalid NOVA checkpoint format")
        self.config = ModelConfig(**payload["config"])
        self.tokenizer = tokenizer_from_dict(payload.get("tokenizer"))
        if self.tokenizer.vocab_size != self.config.vocab_size:
            raise ValueError("checkpoint tokenizer and model vocabulary sizes do not match")
        self.model = NovaLanguageModel(self.config).to(self.device)
        self.model.load_state_dict(payload["state_dict"], strict=True)
        self.model.eval()
        self._lock = RLock()

    @property
    def model_info(self) -> dict:
        return {
            "model": "NOVA Original Brain",
            "checkpoint": self.checkpoint_path.name,
            "device": str(self.device),
            "context_length": self.config.max_sequence_length,
            "vocab_size": self.config.vocab_size,
            "tokenizer": "BPE" if self.tokenizer.__class__.__name__ == "BPETokenizer" else "byte",
            "ready": True,
        }

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 80,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.95,
        repetition_penalty: float = 1.05,
    ) -> dict:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if len(prompt) > 16000:
            raise ValueError("prompt exceeds the 16000-character limit")
        if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or not 1 <= max_new_tokens <= 512:
            raise ValueError("max_new_tokens must be between 1 and 512")
        if not 0.05 <= temperature <= 2.0:
            raise ValueError("temperature must be between 0.05 and 2.0")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or not 0 <= top_k <= self.config.vocab_size:
            raise ValueError("top_k is outside the model vocabulary")
        if not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if not 1.0 <= repetition_penalty <= 2.0:
            raise ValueError("repetition_penalty must be between 1 and 2")

        input_ids = self.tokenizer.encode(prompt)
        input_ids = input_ids[-self.config.max_sequence_length:]
        tensor = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        with self._lock, torch.inference_mode():
            generated = self.model.generate(
                tensor,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                eos_id=self.tokenizer.eos_id,
            )
        new_tokens = generated[0, tensor.size(1):].tolist()
        return {
            "text": self.tokenizer.decode(new_tokens),
            "generated_tokens": len(new_tokens),
            "model": self.model_info,
        }


__all__ = ["InferenceEngine"]
