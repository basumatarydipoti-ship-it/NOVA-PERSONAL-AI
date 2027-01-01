"""Tests for NOVA's byte and trainable byte-level BPE tokenizers."""
import tempfile
import unittest
from pathlib import Path

from .tokenizer import BASE_VOCAB_SIZE, BPETokenizer, BOS_ID, EOS_ID, ByteTokenizer


class TokenizerTests(unittest.TestCase):
    def test_byte_tokenizer_round_trip_unicode(self):
        tokenizer = ByteTokenizer()
        samples = ["NOVA speaks English clearly.", "नमस्ते NOVA, आप कैसी हैं?", "Hindi and English — दोनों।"]
        for source in samples:
            encoded = tokenizer.encode(source)
            self.assertEqual(encoded[0], BOS_ID)
            self.assertEqual(encoded[-1], EOS_ID)
            self.assertEqual(tokenizer.decode(encoded), source)

    def test_bpe_round_trip_hindi_english_and_unseen_unicode(self):
        tokenizer = BPETokenizer.train([
            "NOVA learns Hindi and English. नमस्ते NOVA।",
            "NOVA learns Hindi and English. नमस्ते NOVA।",
            "NOVA helps Master build useful tools.",
        ], vocab_size=340, min_frequency=2)
        samples = [
            "NOVA learns Hindi and English. नमस्ते NOVA।",
            "एक नया वाक्य और unseen words.",
            "Emoji 🧠 and punctuation — ठीक है!",
        ]
        for source in samples:
            encoded = tokenizer.encode(source)
            self.assertEqual(encoded[0], BOS_ID)
            self.assertEqual(encoded[-1], EOS_ID)
            self.assertEqual(tokenizer.decode(encoded), source)
            self.assertTrue(all(0 <= token < tokenizer.vocab_size for token in encoded))

    def test_bpe_uses_fewer_tokens_on_repeated_training_text(self):
        text = "NOVA learns Hindi and English. नमस्ते NOVA। " * 8
        tokenizer = BPETokenizer.train([text, text], vocab_size=380)
        self.assertLess(
            len(tokenizer.encode(text, add_special_tokens=False)),
            len(ByteTokenizer().encode(text, add_special_tokens=False)),
        )

    def test_bpe_save_and_load_preserves_encoding(self):
        tokenizer = BPETokenizer.train(["नमस्ते NOVA " * 5] * 2, vocab_size=300)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            tokenizer.save(path)
            loaded = BPETokenizer.load(path)
            self.assertEqual(loaded.encode("नमस्ते NOVA"), tokenizer.encode("नमस्ते NOVA"))
            self.assertEqual(loaded.vocab_size, tokenizer.vocab_size)

    def test_bpe_rejects_invalid_vocab_size_and_unknown_ids(self):
        with self.assertRaises(ValueError):
            BPETokenizer.train(["text"], vocab_size=BASE_VOCAB_SIZE - 1)
        with self.assertRaises(ValueError):
            BPETokenizer().decode([99999])


if __name__ == "__main__":
    unittest.main()
