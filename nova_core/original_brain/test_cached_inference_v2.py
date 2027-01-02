"""Tests for V2.4 incremental KV-cached inference."""
import unittest

import torch

from .cached_inference_v2 import V2CachedGenerator, V2KVCache, cached_forward
from .model_v2 import NovaLanguageModelV2, NovaV2Config


class CachedInferenceV2Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.config = NovaV2Config(
            vocab_size=97, max_sequence_length=24, width=32, layers=2, heads=4
        )
        self.model = NovaLanguageModelV2(self.config).eval()

    def test_full_cached_forward_matches_regular_forward(self):
        tokens = torch.tensor([[1, 5, 9, 3, 7], [2, 8, 4, 6, 1]])
        with torch.inference_mode():
            expected, _ = self.model(tokens)
            actual, cache = cached_forward(self.model, tokens)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6, rtol=1e-5))
        self.assertEqual(cache.sequence_length, tokens.size(1))
        self.assertEqual(len(cache.layers), self.config.layers)

    def test_incremental_logits_match_full_prefix(self):
        tokens = torch.tensor([[1, 5, 9, 3, 7]])
        with torch.inference_mode():
            _, cache = cached_forward(self.model, tokens[:, :3])
            incremental, cache = cached_forward(self.model, tokens[:, 3:4], cache)
            expected, _ = self.model(tokens[:, :4])
        self.assertTrue(torch.allclose(incremental[:, -1], expected[:, -1], atol=1e-6, rtol=1e-5))
        self.assertEqual(cache.sequence_length, 4)

    def test_multi_token_continuation_uses_correct_causal_mask(self):
        tokens = torch.tensor([[1, 5, 9, 3, 7, 2]])
        with torch.inference_mode():
            _, cache = cached_forward(self.model, tokens[:, :2])
            actual, _ = cached_forward(self.model, tokens[:, 2:], cache)
            expected, _ = self.model(tokens)
        self.assertTrue(torch.allclose(actual, expected[:, 2:], atol=1e-6, rtol=1e-5))

    def test_cache_rejects_wrong_batch_or_layer_count(self):
        tokens = torch.tensor([[1, 2, 3]])
        _, cache = cached_forward(self.model, tokens)
        with self.assertRaisesRegex(ValueError, "cache shape"):
            cached_forward(self.model, torch.tensor([[4], [5]]), cache)
        invalid = V2KVCache(cache.layers[:-1], cache.sequence_length)
        with self.assertRaisesRegex(ValueError, "layer count"):
            cached_forward(self.model, torch.tensor([[4]]), invalid)

    def test_cache_rejects_context_overflow(self):
        tokens = torch.ones((1, self.config.max_sequence_length), dtype=torch.long)
        _, cache = cached_forward(self.model, tokens)
        with self.assertRaisesRegex(ValueError, "context length"):
            cached_forward(self.model, torch.ones((1, 1), dtype=torch.long), cache)

    def test_greedy_generation_is_bounded_and_preserves_prompt(self):
        prompt = torch.tensor([[1, 5, 9]])
        result = V2CachedGenerator(self.model).generate(prompt, max_new_tokens=4)
        self.assertEqual(result.shape, (1, 7))
        self.assertTrue(torch.equal(result[:, :3], prompt))

    def test_zero_token_generation_and_eos(self):
        prompt = torch.tensor([[1, 5]])
        generator = V2CachedGenerator(self.model)
        self.assertTrue(torch.equal(generator.generate(prompt, max_new_tokens=0), prompt))
        with torch.inference_mode():
            first_logits, _ = cached_forward(self.model, prompt)
            eos = int(first_logits[:, -1].argmax(dim=-1).item())
        result = generator.generate(prompt, max_new_tokens=8, eos_id=eos)
        self.assertEqual(result.size(1), 3)

    def test_invalid_inputs_rejected(self):
        with self.assertRaisesRegex(ValueError, "torch.long"):
            cached_forward(self.model, torch.ones((1, 2), dtype=torch.int32))
        with self.assertRaisesRegex(ValueError, "non-negative"):
            V2CachedGenerator(self.model).generate(torch.tensor([[1]]), max_new_tokens=-1)


if __name__ == "__main__":
    unittest.main()
