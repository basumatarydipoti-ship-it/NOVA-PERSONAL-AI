"""Tests for response-only supervised conversation training."""
import json
import tempfile
import unittest
from pathlib import Path

from .dataset import TokenWindowDataset
from .tokenizer import ByteTokenizer


class SupervisedConversationDatasetTests(unittest.TestCase):
    def _write(self, rows):
        temporary = tempfile.TemporaryDirectory()
        path = Path(temporary.name) / "data.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        self.addCleanup(temporary.cleanup)
        return path

    def test_conversation_masks_prompt_and_trains_response(self):
        path = self._write([{
            "prompt": "User: Say hello",
            "response": "Hello, Master!",
            "approved_for_training": True,
            "split": "train",
        }])
        dataset = TokenWindowDataset(path, ByteTokenizer(), sequence_length=64)
        self.assertEqual(len(dataset), 1)
        inputs, targets = dataset[0]
        supervised = targets[targets != -100].tolist()
        self.assertEqual(ByteTokenizer().decode(supervised), "Hello, Master!")
        self.assertGreater((targets == -100).sum().item(), 0)

    def test_unapproved_conversations_are_excluded(self):
        path = self._write([{
            "prompt": "User: private",
            "response": "Do not train",
            "approved_for_training": False,
        }])
        self.assertEqual(len(TokenWindowDataset(path, ByteTokenizer())), 0)

    def test_conversation_split_is_respected(self):
        path = self._write([{
            "prompt": "Question",
            "response": "Answer",
            "approved_for_training": True,
            "split": "eval",
        }])
        self.assertEqual(len(TokenWindowDataset(path, ByteTokenizer(), split="train")), 0)
        self.assertEqual(len(TokenWindowDataset(path, ByteTokenizer(), split="eval")), 1)

    def test_plain_text_training_remains_compatible(self):
        path = self._write([{
            "text": "NOVA learns from reviewed text.",
            "approved_for_training": True,
            "split": "train",
        }])
        dataset = TokenWindowDataset(path, ByteTokenizer(), sequence_length=64)
        _, targets = dataset[0]
        self.assertNotIn(-100, targets.tolist())


    def test_bpe_tokenizer_keeps_prompt_response_boundary_exact(self):
        from .tokenizer import BPETokenizer

        tokenizer = BPETokenizer.train(
            ["Question\nAnswer", "Question\nAnswer", "Question\nAnswer"],
            vocab_size=280,
            min_frequency=2,
        )
        path = self._write([{
            "prompt": "Question",
            "response": "Answer",
            "approved_for_training": True,
            "split": "train",
        }])
        dataset = TokenWindowDataset(path, tokenizer, sequence_length=64)
        self.assertEqual(len(dataset), 1)
        _, targets = dataset[0]
        supervised = targets[targets != -100].tolist()
        self.assertEqual(tokenizer.decode(supervised), "Answer")

if __name__ == "__main__":
    unittest.main()
