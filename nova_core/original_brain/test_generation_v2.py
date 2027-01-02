from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from nova_core.original_brain.generation_v2 import V2CheckpointGenerator
from nova_core.original_brain.model_v2 import NovaLanguageModelV2, NovaV2Config
from nova_core.original_brain.tokenizer import ByteTokenizer, tokenizer_to_dict


class V2CheckpointGenerationTests(unittest.TestCase):
    def _checkpoint(self, path: Path) -> None:
        tokenizer = ByteTokenizer()
        model = NovaLanguageModelV2(NovaV2Config(
            vocab_size=tokenizer.vocab_size,
            max_sequence_length=32,
            width=32,
            layers=1,
            heads=4,
            dropout=0.0,
        ))
        payload = model.checkpoint_payload()
        payload["tokenizer"] = tokenizer_to_dict(tokenizer)
        torch.save(payload, path)

    def test_loads_checkpoint_and_generates_text(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate.pt"
            self._checkpoint(path)
            generator = V2CheckpointGenerator(path)
            result = generator.generate("Master: Hello", max_new_tokens=4)
            self.assertIsInstance(result, str)

    def test_full_context_prompt_returns_without_overflow(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate.pt"
            self._checkpoint(path)
            generator = V2CheckpointGenerator(path)
            # A long prompt is truncated to the context window; BOS occupies
            # one position, so there is no room left for generated tokens.
            result = generator.generate("x" * 100, max_new_tokens=8)
            self.assertEqual(result, "")

    def test_rejects_empty_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate.pt"
            self._checkpoint(path)
            generator = V2CheckpointGenerator(path)
            with self.assertRaises(ValueError):
                generator.generate("  ")

    def test_rejects_negative_generation_budget(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate.pt"
            self._checkpoint(path)
            generator = V2CheckpointGenerator(path)
            with self.assertRaises(ValueError):
                generator.generate("hello", max_new_tokens=-1)


if __name__ == "__main__":
    unittest.main()
