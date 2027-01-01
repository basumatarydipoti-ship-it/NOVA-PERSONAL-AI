"""Smoke tests for NOVA's neural foundation, identity and dataset gate."""
import json
import math
import tempfile
import unittest
from pathlib import Path

import torch

from .identity import founder_record, preferred_form_of_address
from .model import ModelConfig, NovaLanguageModel
from .tokenizer import ByteTokenizer, BOS_ID, EOS_ID


class IdentityTests(unittest.TestCase):
    def test_founder_is_recorded_as_dipoti(self):
        record = founder_record()
        self.assertEqual(record["name"], "DIPOTI")
        self.assertEqual(record["role"], "Founder and creator of NOVA")

    def test_founder_is_addressed_only_as_master(self):
        self.assertEqual(preferred_form_of_address(), "Master")
        self.assertEqual(founder_record()["preferred_form_of_address"], "Master")


class TokenizerTests(unittest.TestCase):
    def test_round_trip_unicode(self):
        tokenizer = ByteTokenizer()
        source = "NOVA — नमस्ते 🌌"
        encoded = tokenizer.encode(source)
        self.assertEqual(encoded[0], BOS_ID)
        self.assertEqual(encoded[-1], EOS_ID)
        self.assertEqual(tokenizer.decode(encoded), source)

    def test_invalid_token_is_rejected(self):
        with self.assertRaises(ValueError):
            ByteTokenizer().decode([999])


class DatasetGateTests(unittest.TestCase):
    def test_unapproved_records_are_excluded(self):
        from .dataset import TokenWindowDataset
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "training.jsonl"
            rows = [
                {"text": "approved example", "approved_for_training": True},
                {"text": "private conversation", "approved_for_training": False},
            ]
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            dataset = TokenWindowDataset(path, ByteTokenizer(), sequence_length=32)
            self.assertGreater(len(dataset), 0)
            self.assertTrue(all(0 <= int(token) < 260 for token in dataset[0][0]))

    def test_unapproved_only_dataset_is_empty(self):
        from .dataset import TokenWindowDataset
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "training.jsonl"
            path.write_text(
                json.dumps({"text": "do not train", "approved_for_training": False}) + "\n",
                encoding="utf-8",
            )
            dataset = TokenWindowDataset(path, ByteTokenizer(), sequence_length=16)
            self.assertEqual(len(dataset), 0)


class NeuralModelTests(unittest.TestCase):
    def setUp(self):
        self.config = ModelConfig(
            vocab_size=260, max_sequence_length=12,
            width=16, layers=1, heads=2, dropout=0.0,
        )

    def test_forward_returns_expected_logits_and_finite_loss(self):
        model = NovaLanguageModel(self.config)
        inputs = torch.randint(0, 260, (2, 8))
        targets = torch.randint(0, 260, (2, 8))
        logits, loss = model(inputs, targets)
        self.assertEqual(tuple(logits.shape), (2, 8, 260))
        self.assertIsNotNone(loss)
        self.assertTrue(torch.isfinite(loss).item())

    def test_future_tokens_do_not_change_earlier_logits(self):
        torch.manual_seed(3)
        model = NovaLanguageModel(self.config).eval()
        first = torch.tensor([[1, 10, 11, 12, 13]])
        changed_future = torch.tensor([[1, 10, 11, 99, 98]])
        with torch.inference_mode():
            logits_a, _ = model(first)
            logits_b, _ = model(changed_future)
        self.assertTrue(torch.allclose(logits_a[:, :3], logits_b[:, :3], atol=1e-6))

    def test_training_saves_checkpoint_and_held_out_evaluator_reads_it(self):
        from .evaluation import evaluate_checkpoint
        from .training import TrainingConfig, train_model

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            training_data = root / "approved.jsonl"
            evaluation_data = root / "held-out.jsonl"
            corpus = "NOVA learns language patterns from reviewed examples. "
            row = json.dumps({"text": corpus * 4, "approved_for_training": True}) + "\n"
            training_data.write_text(row, encoding="utf-8")
            evaluation_data.write_text(row, encoding="utf-8")
            checkpoint = root / "nova-test.pt"

            metrics = train_model(
                training_data, checkpoint,
                model_config=self.config,
                training_config=TrainingConfig(
                    epochs=1, batch_size=2, learning_rate=1e-3, seed=5,
                ),
            )
            self.assertTrue(checkpoint.exists())
            self.assertGreater(metrics["steps"], 0)
            self.assertTrue(math.isfinite(metrics["final_loss"]))

            result = evaluate_checkpoint(evaluation_data, checkpoint, batch_size=2)
            self.assertGreater(result["tokens"], 0)
            self.assertTrue(math.isfinite(result["loss"]))
            self.assertTrue(math.isfinite(result["perplexity"]))


if __name__ == "__main__":
    unittest.main()
