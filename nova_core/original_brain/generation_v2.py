"""Checkpoint-backed text generation for isolated NOVA V2 candidates.

This module is research-only. It never loads or changes the production runtime.
"""
from __future__ import annotations

from pathlib import Path

import torch

from .cached_inference_v2 import V2CachedGenerator
from .model_v2 import NovaLanguageModelV2, NovaV2Config
from .tokenizer import tokenizer_from_dict


class V2CheckpointGenerator:
    """Load a verified V2 checkpoint and generate decoded text from a prompt."""

    def __init__(self, checkpoint_path: str | Path, *, device: str = "cpu") -> None:
        if device != "cpu" and not device.startswith("cuda"):
            raise ValueError("device must be cpu or a CUDA device")
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
        if not isinstance(payload, dict):
            raise ValueError("checkpoint payload must be a mapping")
        if payload.get("architecture") != "nova_v2_rope_rmsnorm_swiglu":
            raise ValueError("checkpoint is not a NOVA V2 model")
        config_data = payload.get("config")
        state_dict = payload.get("state_dict")
        tokenizer_data = payload.get("tokenizer")
        if not isinstance(config_data, dict) or not isinstance(state_dict, dict):
            raise ValueError("checkpoint is missing model configuration or weights")
        if not isinstance(tokenizer_data, dict):
            raise ValueError("checkpoint is missing tokenizer metadata")
        self.config = NovaV2Config(**config_data)
        self.tokenizer = tokenizer_from_dict(tokenizer_data)
        if self.tokenizer.vocab_size != self.config.vocab_size:
            raise ValueError("checkpoint tokenizer vocabulary does not match model")
        self.model = NovaLanguageModelV2(self.config).to(device)
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()
        self.device = torch.device(device)
        self.generator = V2CachedGenerator(self.model)

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 80,
        stop_at_eos: bool = True,
    ) -> str:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int):
            raise ValueError("max_new_tokens must be an integer")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative")
        if not isinstance(stop_at_eos, bool):
            raise ValueError("stop_at_eos must be a boolean")
        ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        available = self.config.max_sequence_length - 1
        if len(ids) > available:
            ids = ids[-available:]
        input_ids = torch.tensor([[1, *ids]], dtype=torch.long, device=self.device)
        # Account for the BOS token as part of the model context. Without this,
        # the final prompt token could make input_length + budget exceed the
        # configured context by one and abort an otherwise valid campaign.
        budget = min(max_new_tokens, self.config.max_sequence_length - input_ids.size(1))
        if budget == 0:
            return ""
        output = self.generator.generate(
            input_ids,
            max_new_tokens=budget,
            eos_id=2 if stop_at_eos else None,
        )
        generated = output[0, input_ids.size(1):].tolist()
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()


__all__ = ["V2CheckpointGenerator"]
