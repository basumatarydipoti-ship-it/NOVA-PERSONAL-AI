"""Tests for V2 checkpoint loading and autoregressive generation."""
import tempfile
import unittest
from pathlib import Path

import torch

from .inference_v2 import V2InferenceEngine
from .model_v2 import NovaLanguageModelV2, NovaV2Config
from .tokenizer import ByteTokenizer, tokenizer_to_dict


class V2InferenceTests(unittest.TestCase):
    def test_loads_v2_checkpoint_and_generates_bounded_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny-v2.pt"
            tokenizer = ByteTokenizer()
            config = NovaV2Config(vocab_size=tokenizer.vocab_size,
                                  max_sequence_length=32, width=16, layers=1, heads=2)
            model = NovaLanguageModelV2(config)
            payload = model.checkpoint_payload()
            payload["tokenizer"] = tokenizer_to_dict(tokenizer)
            torch.save(payload, path)
            engine = V2InferenceEngine(path)
            result = engine.generate("Explain solar energy", max_new_tokens=2, top_k=5)
            self.assertIn("text", result)
            self.assertLessEqual(result["generated_tokens"], 2)
            self.assertTrue(result["model"]["ready"])
            self.assertIn("V2", result["model"]["model"])

    def test_rejects_legacy_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.pt"
            torch.save({"config": {}, "state_dict": {}}, path)
            with self.assertRaises(ValueError):
                V2InferenceEngine(path)


if __name__ == "__main__":
    unittest.main()
