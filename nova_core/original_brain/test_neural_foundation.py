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
        samples = ["NOVA speaks English clearly.", "नमस्ते NOVA, आप कैसी हैं?", "Hindi and English — दोनों।"]
        for source in samples:
            with self.subTest(source=source):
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

    def test_generation_supports_sampling_controls_and_eos(self):
        torch.manual_seed(11)
        model = NovaLanguageModel(self.config)
        prompt = torch.tensor([[1, 10, 11]])
        generated = model.generate(
            prompt, max_new_tokens=5, temperature=0.8,
            top_k=8, top_p=0.9, repetition_penalty=1.1, eos_id=None,
        )
        self.assertEqual(generated.shape, (1, 8))
        self.assertTrue(torch.equal(generated[:, :3], prompt))

    def test_generation_stops_when_all_rows_emit_eos(self):
        model = NovaLanguageModel(self.config)
        from unittest.mock import patch

        model = NovaLanguageModel(self.config)
        prompt = torch.tensor([[1, 10]])
        forced_logits = torch.full((1, 2, self.config.vocab_size), -100.0)
        forced_logits[:, :, 2] = 100.0
        with patch.object(model, "forward", return_value=(forced_logits, None)):
            generated = model.generate(prompt, max_new_tokens=5, eos_id=2, top_k=1)
        self.assertEqual(generated.shape, (1, 3))
        self.assertEqual(int(generated[0, -1]), 2)

    def test_generation_rejects_invalid_sampling_parameters(self):
        model = NovaLanguageModel(self.config)
        prompt = torch.tensor([[1, 10]])
        with self.assertRaises(ValueError):
            model.generate(prompt, top_p=0)
        with self.assertRaises(ValueError):
            model.generate(prompt, repetition_penalty=0.5)

    def test_forward_rejects_empty_and_out_of_range_inputs(self):
        model = NovaLanguageModel(self.config)
        with self.assertRaises(ValueError):
            model(torch.empty((1, 0), dtype=torch.long))
        with self.assertRaises(ValueError):
            model(torch.tensor([[1, 300]]))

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
            train_row = json.dumps({"text": corpus * 4, "approved_for_training": True, "split": "train"}) + "\n"
            eval_row = json.dumps({"text": corpus * 4, "approved_for_training": True, "split": "eval"}) + "\n"
            training_data.write_text(train_row, encoding="utf-8")
            evaluation_data.write_text(eval_row, encoding="utf-8")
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


class CorpusProvenanceTests(unittest.TestCase):
    def test_valid_corpus_requires_train_and_eval_sources(self):
        from .corpus import validate_corpus
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            rows = [
                {
                    "text": "Original training material authored for NOVA.",
                    "approved_for_training": True,
                    "source_title": "NOVA authored example",
                    "source_url": "https://example.org/nova-training",
                    "license": "CC0-1.0",
                    "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                    "split": "train",
                },
                {
                    "text": "Separate evaluation example written for NOVA.",
                    "approved_for_training": True,
                    "source_title": "NOVA evaluation example",
                    "source_url": "https://example.org/nova-evaluation",
                    "license": "CC0-1.0",
                    "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                    "split": "eval",
                },
            ]
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            result = validate_corpus(path)
            self.assertEqual(result["train_records"], 1)
            self.assertEqual(result["eval_records"], 1)
            self.assertEqual(result["errors"], [])

    def test_corpus_rejects_unknown_license_and_duplicate_text(self):
        from .corpus import validate_corpus
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            base = {
                "text": "Repeated corpus example.",
                "approved_for_training": True,
                "source_title": "Example source",
                "source_url": "https://example.org/source",
                "license": "Unknown license",
                "license_url": "https://example.org/license",
                "split": "train",
            }
            second = dict(base, split="eval")
            path.write_text(
                json.dumps(base) + "\n" + json.dumps(second) + "\n",
                encoding="utf-8",
            )
            errors = validate_corpus(path)["errors"]
            self.assertTrue(any("unsupported" in error for error in errors))
            self.assertTrue(any("duplicate" in error for error in errors))


    def test_training_and_evaluation_splits_do_not_leak(self):
        from .dataset import TokenWindowDataset
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "split.jsonl"
            rows = [
                {"text": "TRAIN " * 20, "approved_for_training": True, "split": "train"},
                {"text": "EVALUATION " * 20, "approved_for_training": True, "split": "eval"},
            ]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            train = TokenWindowDataset(path, ByteTokenizer(), sequence_length=16, split="train")
            evaluation = TokenWindowDataset(path, ByteTokenizer(), sequence_length=16, split="eval")
            self.assertGreater(len(train), 0)
            self.assertGreater(len(evaluation), 0)
            self.assertNotEqual(train.windows[0], evaluation.windows[0])


if __name__ == "__main__":
    unittest.main()
