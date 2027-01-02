"""V3.1 architecture freeze tests."""
import json
import tempfile
import unittest
from pathlib import Path

import torch

from .architecture_freeze import (
    build_architecture_freeze, load_architecture_freeze,
    validate_architecture_freeze, verify_checkpoint_against_freeze,
    write_architecture_freeze,
)
from .model_v2 import NovaLanguageModelV2, NovaV2Config
from .tokenizer import BPETokenizer, ByteTokenizer, tokenizer_to_dict


class ArchitectureFreezeTests(unittest.TestCase):
    def setUp(self):
        self.config = NovaV2Config(
            vocab_size=260, max_sequence_length=32, width=16, layers=1, heads=2,
        )
        self.tokenizer = ByteTokenizer()
        self.freeze = build_architecture_freeze(self.config, self.tokenizer)

    def test_freeze_is_deterministic_and_valid(self):
        again = build_architecture_freeze(self.config, ByteTokenizer())
        self.assertEqual(self.freeze, again)
        report = validate_architecture_freeze(self.freeze)
        self.assertTrue(report["valid"])
        self.assertEqual(report["language_scope"], ("en", "hi", "mixed"))

    def test_model_and_tokenizer_vocab_must_match(self):
        with self.assertRaises(ValueError):
            build_architecture_freeze(
                NovaV2Config(vocab_size=300, max_sequence_length=32, width=16, layers=1, heads=2),
                self.tokenizer,
            )

    def test_tampering_with_each_frozen_contract_is_detected(self):
        for key in ("model_config", "tokenizer_definition", "tokenizer_policy", "data_contract"):
            changed = json.loads(json.dumps(self.freeze))
            if key == "model_config":
                changed[key]["width"] = 32
            elif key == "tokenizer_definition":
                changed[key]["format"] = "unknown"
            elif key == "tokenizer_policy":
                changed[key]["evaluation_text_used_for_tokenizer_training"] = True
            else:
                changed[key]["approval_required"] = False
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_architecture_freeze(changed)

    def test_freeze_rejects_schema_and_production_authority_changes(self):
        changed = dict(self.freeze)
        changed["unexpected"] = True
        with self.assertRaises(ValueError):
            validate_architecture_freeze(changed)
        changed = dict(self.freeze)
        changed["production_mutation_allowed"] = True
        changed.pop("freeze_sha256")
        from .architecture_freeze import canonical_sha256
        changed["freeze_sha256"] = canonical_sha256(changed)
        with self.assertRaises(ValueError):
            validate_architecture_freeze(changed)

    def test_bpe_definition_round_trips(self):
        tokenizer = BPETokenizer.train(["hello hello", "नमस्ते नमस्ते"], vocab_size=270)
        config = NovaV2Config(
            vocab_size=tokenizer.vocab_size, max_sequence_length=32,
            width=16, layers=1, heads=2,
        )
        freeze = build_architecture_freeze(config, tokenizer)
        self.assertTrue(validate_architecture_freeze(freeze)["valid"])
        self.assertEqual(freeze["tokenizer_definition"], tokenizer_to_dict(tokenizer))

    def test_atomic_write_load_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "architecture-freeze.json"
            result = write_architecture_freeze(path, self.freeze)
            self.assertTrue(result["written"])
            self.assertEqual(load_architecture_freeze(path), self.freeze)
            with self.assertRaises(FileExistsError):
                write_architecture_freeze(path, self.freeze)

    def test_checkpoint_matches_exact_frozen_architecture_and_tokenizer(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate.pt"
            model = NovaLanguageModelV2(self.config)
            payload = model.checkpoint_payload()
            payload["tokenizer"] = tokenizer_to_dict(self.tokenizer)
            torch.save(payload, path)
            report = verify_checkpoint_against_freeze(path, self.freeze)
            self.assertTrue(report["verified"])
            self.assertTrue(all(report["checks"].values()))
            payload["tokenizer"] = tokenizer_to_dict(BPETokenizer())
            torch.save(payload, path)
            report = verify_checkpoint_against_freeze(path, self.freeze)
            self.assertFalse(report["verified"])
            self.assertFalse(report["checks"]["tokenizer_matches"])


if __name__ == "__main__":
    unittest.main()
