"""Tests for the validated end-to-end research training pipeline."""
import json
import tempfile
import unittest
from pathlib import Path

from .inference import InferenceEngine
from .model import ModelConfig
from .pipeline import run_training_pipeline
from .tokenizer import BPETokenizer
from .training import TrainingConfig


class TrainingPipelineTests(unittest.TestCase):
    def test_pipeline_validates_trains_evaluates_and_registers_without_promoting(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.jsonl"
            rows = [
                {
                    "text": ("NOVA learns reviewed English and Hindi language examples. " * 4),
                    "approved_for_training": True,
                    "source_title": "Original training text",
                    "source_url": "https://example.org/train",
                    "license": "CC0-1.0",
                    "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                    "split": "train",
                },
                {
                    "text": ("Held out evaluation text checks language modelling. " * 4),
                    "approved_for_training": True,
                    "source_title": "Original evaluation text",
                    "source_url": "https://example.org/eval",
                    "license": "CC0-1.0",
                    "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                    "split": "eval",
                },
            ]
            corpus.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            result = run_training_pipeline(
                corpus,
                root / "nova.pt",
                root / "registry.json",
                model_config=ModelConfig(max_sequence_length=16, width=16, layers=1, heads=2),
                training_config=TrainingConfig(epochs=1, batch_size=2, learning_rate=1e-3),
            )
            self.assertTrue((root / "nova.pt").is_file())
            self.assertGreater(result["evaluation"]["tokens"], 0)
            self.assertGreater(result["training"]["supervised_tokens"], 0)
            self.assertGreater(result["training"]["parameters"], 0)
            self.assertEqual(len(result["training"]["epoch_losses"]), 1)
            self.assertAlmostEqual(
                result["training"]["final_loss"],
                result["training"]["epoch_losses"][-1],
            )
            self.assertIsNotNone(result["registered_model"]["model_id"])
            self.assertFalse(result["promoted"])

    def test_pipeline_preserves_bpe_tokenizer_for_evaluation_and_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.jsonl"
            train_text = "NOVA learns Hindi and English. नमस्ते Master. " * 8
            eval_text = "NOVA checks held out language examples. " * 8
            rows = [
                {
                    "text": train_text,
                    "approved_for_training": True,
                    "source_title": "Original training text",
                    "source_url": "https://example.org/train",
                    "license": "CC0-1.0",
                    "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                    "split": "train",
                },
                {
                    "text": eval_text,
                    "approved_for_training": True,
                    "source_title": "Original evaluation text",
                    "source_url": "https://example.org/eval",
                    "license": "CC0-1.0",
                    "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                    "split": "eval",
                },
            ]
            corpus.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            tokenizer = BPETokenizer.train([train_text], vocab_size=300)
            checkpoint = root / "nova-bpe.pt"
            result = run_training_pipeline(
                corpus,
                checkpoint,
                root / "registry.json",
                model_config=ModelConfig(
                    vocab_size=tokenizer.vocab_size,
                    max_sequence_length=16,
                    width=16,
                    layers=1,
                    heads=2,
                ),
                training_config=TrainingConfig(epochs=1, batch_size=2, learning_rate=1e-3),
                tokenizer=tokenizer,
            )
            self.assertEqual(result["training"]["tokenizer_format"], "nova-byte-bpe-v1")
            self.assertGreater(result["evaluation"]["tokens"], 0)
            engine = InferenceEngine(checkpoint)
            self.assertEqual(engine.model_info["tokenizer"], "BPE")
            generated = engine.generate("नमस्ते Master", max_new_tokens=2, top_k=5)
            self.assertGreaterEqual(generated["generated_tokens"], 1)
            self.assertLessEqual(generated["generated_tokens"], 2)

    def test_gradient_accumulation_reduces_optimizer_steps(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.jsonl"
            rows = [
                {
                    "text": ("NOVA learns reviewed examples for gradient accumulation. " * 8),
                    "approved_for_training": True,
                    "source_title": "Training material",
                    "source_url": "https://example.org/train",
                    "license": "CC0-1.0",
                    "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                    "split": "train",
                },
                {
                    "text": ("Held out examples evaluate language modelling quality. " * 8),
                    "approved_for_training": True,
                    "source_title": "Evaluation material",
                    "source_url": "https://example.org/eval",
                    "license": "CC0-1.0",
                    "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                    "split": "eval",
                },
            ]
            corpus.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            result = run_training_pipeline(
                corpus,
                root / "accumulated.pt",
                root / "registry.json",
                model_config=ModelConfig(max_sequence_length=16, width=16, layers=1, heads=2),
                training_config=TrainingConfig(
                    epochs=1, batch_size=1, gradient_accumulation_steps=2, seed=9,
                ),
            )
            self.assertGreater(result["training"]["micro_batches"], 1)
            self.assertLess(
                result["training"]["steps"],
                result["training"]["micro_batches"],
            )
            self.assertEqual(result["training"]["gradient_accumulation_steps"], 2)
            self.assertGreater(result["training"]["supervised_tokens"], 0)

    def test_same_seed_reproduces_identical_checkpoint_weights(self):
        import torch

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "train.jsonl"
            rows = [{
                "text": ("NOVA learns deterministic training examples. " * 8),
                "approved_for_training": True,
                "source_title": "Training material",
                "source_url": "https://example.org/train",
                "license": "CC0-1.0",
                "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                "split": "train",
            }, {
                "text": ("Held out evaluation examples for deterministic checks. " * 8),
                "approved_for_training": True,
                "source_title": "Evaluation material",
                "source_url": "https://example.org/eval",
                "license": "CC0-1.0",
                "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                "split": "eval",
            }]
            corpus.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            config = ModelConfig(
                max_sequence_length=16, width=16, layers=1, heads=2
            )
            training = TrainingConfig(epochs=2, batch_size=2, seed=123)
            first = root / "first.pt"
            second = root / "second.pt"
            run_training_pipeline(
                corpus, first, root / "registry-one.json",
                model_config=config, training_config=training,
            )
            run_training_pipeline(
                corpus, second, root / "registry-two.json",
                model_config=config, training_config=training,
            )
            first_state = torch.load(first, map_location="cpu", weights_only=True)["state_dict"]
            second_state = torch.load(second, map_location="cpu", weights_only=True)["state_dict"]
            self.assertEqual(first_state.keys(), second_state.keys())
            for name in first_state:
                self.assertTrue(torch.equal(first_state[name], second_state[name]), name)

    def test_pipeline_rejects_invalid_corpus_before_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "bad.jsonl"
            corpus.write_text('{"text":"unreviewed","approved_for_training":false}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "corpus validation failed"):
                run_training_pipeline(corpus, root / "nova.pt", root / "registry.json")


if __name__ == "__main__":
    unittest.main()
