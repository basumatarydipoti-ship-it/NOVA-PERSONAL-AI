"""Tests for response-only NOVA V2 supervised fine-tuning."""
import json
import tempfile
import unittest
from pathlib import Path

from .model_v2 import NovaV2Config
from .pretraining_v2 import PretrainingConfig, train_v2_pretraining
from .supervised_v2 import SupervisedTurnDataset, SupervisedTrainingConfig, train_v2_supervised
from .tokenizer import ByteTokenizer


def _base(split, url):
    return {
        "source_title": "reviewed supervised fixture",
        "source_url": "https://example.org/" + url,
        "license": "CC-BY-4.0",
        "license_url": "https://example.org/license",
        "split": split,
        "approved_for_training": True,
    }


class V2SupervisedTests(unittest.TestCase):
    def _data(self, root):
        path = Path(root) / "supervised.jsonl"
        rows = []
        for split, suffix in (("train", "a"), ("validation", "b"), ("eval", "c")):
            conversation = _base(split, "conversation-" + suffix)
            conversation.update({
                "training_stage": "conversation",
                "text": f"नमस्ते, आज हमें भाषा सीखनी है {suffix}। बिल्कुल, चलिए अभ्यास करते हैं। What is a helpful next step {suffix}? Start with one clear example. Split {suffix}.",
                "messages": [
                    {"role": "user", "content": f"नमस्ते, आज हमें भाषा सीखनी है {suffix}।"},
                    {"role": "assistant", "content": "बिल्कुल, चलिए अभ्यास करते हैं।"},
                    {"role": "user", "content": f"What is a helpful next step {suffix}?"},
                    {"role": "assistant", "content": "Start with one clear example."},
                ],
            })
            instruction = _base(split, "instruction-" + suffix)
            instruction.update({
                "training_stage": "instruction",
                "text": f"Follow the instruction and answer briefly: explain a simple idea for split {suffix}. A simple idea can be explained with a clear example. Split {suffix}.",
                "prompt": f"Follow the instruction and answer briefly: explain a simple idea for split {suffix}.",
                "response": "A simple idea can be explained with a clear example.",
            })
            rows.extend((conversation, instruction))
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        return path

    def test_conversation_dataset_masks_user_targets(self):
        with tempfile.TemporaryDirectory() as root:
            path = self._data(root)
            dataset = SupervisedTurnDataset(path, ByteTokenizer(), sequence_length=128,
                                            split="train", stage="conversation")
            inputs, targets = dataset[0]
        self.assertEqual(inputs.numel(), 128)
        self.assertTrue((targets != -100).any())
        self.assertTrue((targets == -100).any())
        self.assertEqual(dataset.turn_count, 2)

    def test_instruction_prompt_serialization_matches_inference_template(self):
        with tempfile.TemporaryDirectory() as root:
            path = self._data(root)
            tokenizer = ByteTokenizer()
            dataset = SupervisedTurnDataset(path, tokenizer, sequence_length=128,
                                            split="train", stage="instruction")
            serialized = tokenizer.decode(dataset.windows[0][1:])
        self.assertTrue(serialized.startswith("<user>\\nFollow the instruction"))
        self.assertIn("\\n<assistant>\\n", serialized)

    def test_instruction_stage_uses_only_prompt_response_records(self):
        with tempfile.TemporaryDirectory() as root:
            path = self._data(root)
            dataset = SupervisedTurnDataset(path, ByteTokenizer(), sequence_length=128,
                                            split="train", stage="instruction")
        self.assertEqual(dataset.turn_count, 1)

    def test_plural_curriculum_instruction_label_is_accepted(self):
        with tempfile.TemporaryDirectory() as root:
            path = self._data(root)
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            for row in rows:
                if row.get("training_stage") == "instruction":
                    row["training_stage"] = "instructions"
            path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
            dataset = SupervisedTurnDataset(path, ByteTokenizer(), sequence_length=128,
                                            split="train", stage="instructions")
        self.assertEqual(dataset.turn_count, 1)
    def test_canonical_stage_field_is_accepted(self):
        with tempfile.TemporaryDirectory() as root:
            path = self._data(root)
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            for row in rows:
                if row.get("training_stage") == "instruction":
                    row["stage"] = row.pop("training_stage")
            path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
            dataset = SupervisedTurnDataset(path, ByteTokenizer(), sequence_length=128,
                                            split="train", stage="instruction")
        self.assertEqual(dataset.turn_count, 1)

    def test_full_conversation_then_instruction_finetune(self):
        with tempfile.TemporaryDirectory() as root:
            path = self._data(root)
            tokenizer = ByteTokenizer()
            config = NovaV2Config(vocab_size=260, max_sequence_length=128, width=32, layers=1, heads=4)
            base = Path(root) / "base.pt"
            conversation = Path(root) / "conversation.pt"
            instruction = Path(root) / "instruction.pt"
            # A minimal V2 checkpoint is created through the pretraining stage.
            pretrain_data = Path(root) / "pretrain.jsonl"
            pre_rows = [
                {**_base("train", "pretrain-train"), "text": "This is a small pretraining example."},
                {**_base("eval", "pretrain-eval"), "text": "This is a held out pretraining example."},
            ]
            pretrain_data.write_text("".join(json.dumps(row) + "\n" for row in pre_rows))
            train_v2_pretraining(
                pretrain_data, base, model_config=config, tokenizer=tokenizer,
                training_config=PretrainingConfig(epochs=1, batch_size=2),
            )
            first = train_v2_supervised(
                path, conversation, model_config=config, tokenizer=tokenizer, stage="conversation",
                training_config=SupervisedTrainingConfig(epochs=1, batch_size=1),
                initial_checkpoint_path=base,
            )
            second = train_v2_supervised(
                path, instruction, model_config=config, tokenizer=tokenizer, stage="instruction",
                training_config=SupervisedTrainingConfig(epochs=1, batch_size=1),
                initial_checkpoint_path=conversation,
            )
        self.assertTrue(first["response_only_loss"])
        self.assertTrue(second["response_only_loss"])
        self.assertEqual(first["best_epoch"], 1)
        self.assertEqual(len(first["epoch_validation_response_losses"]), 1)
        self.assertGreaterEqual(first["best_epoch"], 1)
        self.assertGreater(second["heldout"]["response_tokens"], 0)
        self.assertFalse(second["heldout_used_for_early_stopping"])
        self.assertFalse(second["production_changed"])

    def test_missing_stage_fails_closed(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "empty.jsonl"
            path.write_text("")
            with self.assertRaisesRegex(ValueError, "no approved conversation"):
                SupervisedTurnDataset(path, ByteTokenizer(), sequence_length=128,
                                      split="train", stage="conversation")


if __name__ == "__main__":
    unittest.main()
