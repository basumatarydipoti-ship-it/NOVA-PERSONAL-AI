"""Tests for NOVA V2 architecture primitives and causal behaviour."""
import unittest

import torch

from .model_v2 import NovaLanguageModelV2, NovaV2Config, RMSNorm


class NovaV2ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.config = NovaV2Config(
            vocab_size=300, max_sequence_length=16, width=32, layers=2, heads=4
        )

    def test_forward_and_loss_shapes(self):
        model = NovaLanguageModelV2(self.config)
        inputs = torch.randint(0, 300, (2, 9))
        logits, loss = model(inputs, inputs)
        self.assertEqual(tuple(logits.shape), (2, 9, 300))
        self.assertIsNotNone(loss)
        self.assertTrue(torch.isfinite(loss))

    def test_causal_attention_does_not_read_future_tokens(self):
        model = NovaLanguageModelV2(self.config).eval()
        first = torch.tensor([[4, 5, 6, 7, 8]])
        changed = torch.tensor([[4, 5, 6, 99, 100]])
        with torch.no_grad():
            left, _ = model(first)
            right, _ = model(changed)
        self.assertTrue(torch.allclose(left[:, :3], right[:, :3], atol=1e-6, rtol=1e-5))

    def test_checkpoint_identifies_architecture_and_config(self):
        payload = NovaLanguageModelV2(self.config).checkpoint_payload()
        self.assertEqual(payload["architecture"], "nova_v2_rope_rmsnorm_swiglu")
        self.assertEqual(payload["config"]["width"], 32)
        self.assertIn("state_dict", payload)

    def test_weight_tying_is_configurable(self):
        tied = NovaLanguageModelV2(self.config)
        untied = NovaLanguageModelV2(
            NovaV2Config(vocab_size=300, max_sequence_length=16, width=32,
                         layers=1, heads=4, tie_embeddings=False)
        )
        self.assertIs(tied.token_embedding.weight, tied.lm_head.weight)
        self.assertIsNot(untied.token_embedding.weight, untied.lm_head.weight)

    def test_invalid_rotary_head_dimension_rejected(self):
        with self.assertRaisesRegex(ValueError, "even head dimension"):
            NovaV2Config(width=30, heads=5)

    def test_rmsnorm_output_is_finite(self):
        output = RMSNorm(32)(torch.randn(3, 5, 32))
        self.assertEqual(tuple(output.shape), (3, 5, 32))
        self.assertTrue(torch.isfinite(output).all())


if __name__ == "__main__":
    unittest.main()
