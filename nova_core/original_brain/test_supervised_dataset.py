"""Tests for response-only supervised conversation training."""
import json
import tempfile
import unittest
from pathlib import Path

from .dataset import TokenWindowDataset, approved_text_records
from .tokenizer import ByteTokenizer


class SupervisedConversationDatasetTests(unittest.TestCase):
    def _write(self, rows):
        temporary = tempfile.TemporaryDirectory()
        path = Path(temporary.name) / "data.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        self.addCleanup(temporary.cleanup)
        return path

    def test_conversation_masks_prompt_and_trains_response(self):
        path = self._write([{"prompt": "User: Say hello", "response": "Hello, Master!",
                            "approved_for_training": True, "split": "train"}])
        dataset = TokenWindowDataset(path, ByteTokenizer(), sequence_length=64)
        self.assertEqual(len(dataset), 1)
        _, targets = dataset[0]
        supervised = targets[targets != -100].tolist()
        self.assertEqual(ByteTokenizer().decode(supervised), "Hello, Master!")
        self.assertGreater((targets == -100).sum().item(), 0)

    def test_unapproved_conversations_are_excluded(self):
        path = self._write([{"prompt": "User: private", "response": "Do not train",
                            "approved_for_training": False}])
        self.assertEqual(len(TokenWindowDataset(path, ByteTokenizer())), 0)

    def test_conversation_split_is_respected(self):
        path = self._write([{"prompt": "Question", "response": "Answer",
                            "approved_for_training": True, "split": "eval"}])
        self.assertEqual(len(TokenWindowDataset(path, ByteTokenizer(), split="train")), 0)
        self.assertEqual(len(TokenWindowDataset(path, ByteTokenizer(), split="eval")), 1)

    def test_plain_text_training_remains_compatible(self):
        path = self._write([{"text": "NOVA learns from reviewed text.",
                            "approved_for_training": True, "split": "train"}])
        dataset = TokenWindowDataset(path, ByteTokenizer(), sequence_length=64)
        _, targets = dataset[0]
        supervised = targets[targets != -100].tolist()
        self.assertEqual(ByteTokenizer().decode(supervised), "NOVA learns from reviewed text.")
        self.assertGreater((targets == -100).sum().item(), 0)

    def test_bpe_tokenizer_keeps_prompt_response_boundary_exact(self):
        from .tokenizer import BPETokenizer
        tokenizer = BPETokenizer.train(["Question\nAnswer"] * 3, vocab_size=280, min_frequency=2)
        path = self._write([{"prompt": "Question", "response": "Answer",
                            "approved_for_training": True, "split": "train"}])
        dataset = TokenWindowDataset(path, tokenizer, sequence_length=64)
        self.assertEqual(len(dataset), 1)
        _, targets = dataset[0]
        self.assertEqual(tokenizer.decode(targets[targets != -100].tolist()), "Answer")

    def test_every_assistant_turn_becomes_a_supervised_example(self):
        from .dataset import conversation_pairs
        row = {"messages": [
            {"role": "user", "content": "I like blue."},
            {"role": "assistant", "content": "I'll remember the colour."},
            {"role": "user", "content": "What colour did I say?"},
            {"role": "assistant", "content": "You said blue."},
        ], "approved_for_training": True, "split": "train"}
        pairs = conversation_pairs(row)
        self.assertEqual(len(pairs), 2)
        self.assertEqual(pairs[0][1], "I'll remember the colour.")
        self.assertEqual(pairs[1][1], "You said blue.")
        self.assertNotIn("What colour did I say?", pairs[0][0])
        self.assertIn("I'll remember the colour.", pairs[1][0])

        path = self._write([row])
        dataset = TokenWindowDataset(path, ByteTokenizer(), sequence_length=160)
        self.assertEqual(len(dataset), 2)
        supervised = [
            ByteTokenizer().decode(targets[targets != -100].tolist())
            for _, targets in (dataset[i] for i in range(len(dataset)))
        ]
        self.assertEqual(supervised, ["I'll remember the colour.", "You said blue."])

    def test_multiturn_bpe_preserves_each_response_boundary(self):
        from .tokenizer import BPETokenizer
        conversation = "<user>\nHi\n<assistant>\nHello\n<user>\nHow are you?\n<assistant>\nDoing well."
        tokenizer = BPETokenizer.train([conversation] * 3, vocab_size=320)
        row = {"messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": "How are you?"},
            {"role": "assistant", "content": "Doing well."},
        ], "approved_for_training": True, "split": "train"}
        dataset = TokenWindowDataset(self._write([row]), tokenizer, sequence_length=128)
        self.assertEqual(len(dataset), 2)
        responses = [tokenizer.decode(targets[targets != -100].tolist())
                     for _, targets in (dataset[i] for i in range(len(dataset)))]
        self.assertEqual(responses, ["Hello", "Doing well."])

    def test_tokenizer_corpus_includes_all_assistant_turns(self):
        row = {"messages": [
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First answer"},
            {"role": "user", "content": "Second question"},
            {"role": "assistant", "content": "Second answer"},
        ], "approved_for_training": True, "split": "train"}
        path = self._write([row])
        records = list(approved_text_records(path))
        self.assertEqual(len(records), 2)
        self.assertTrue(records[0].endswith("First answer"))
        self.assertTrue(records[1].endswith("Second answer"))

if __name__ == "__main__":
    unittest.main()
