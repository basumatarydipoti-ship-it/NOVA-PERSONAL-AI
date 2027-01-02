"""V2.3 checkpoint lineage manifest tests."""
import json
import tempfile
import unittest
from pathlib import Path

import torch

from .model_v2 import NovaLanguageModelV2, NovaV2Config
from .tokenizer import ByteTokenizer, tokenizer_to_dict
from .checkpoint_lineage import (
    build_checkpoint_manifest, write_checkpoint_manifest,
    validate_checkpoint_manifest, verify_checkpoint_manifest,
)


class CheckpointLineageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        config = NovaV2Config(vocab_size=260, max_sequence_length=32, width=16, layers=1, heads=2)
        model = NovaLanguageModelV2(config)
        self.checkpoint = self.root / "candidate.pt"
        payload = model.checkpoint_payload()
        payload["tokenizer"] = tokenizer_to_dict(ByteTokenizer())
        torch.save(payload, self.checkpoint)
        self.parent = self.root / "parent.pt"
        torch.save(payload, self.parent)
        self.dataset = self.root / "dataset.jsonl"
        self.dataset.write_text('{"approved_for_training":true}\n', encoding="utf-8")
        self.manifest_path = self.root / "candidate.manifest.json"

    def tearDown(self):
        self.tmp.cleanup()

    def build(self):
        return build_checkpoint_manifest(
            self.checkpoint, self.dataset, stage="conversation",
            training_config={"epochs": 2, "seed": 11},
            metrics={"heldout_loss": 1.25},
            parent_checkpoint_path=self.parent,
        )

    def test_manifest_binds_exact_artifacts_and_parent(self):
        manifest = self.build()
        self.assertEqual(manifest["checkpoint"]["sha256"], __import__("hashlib").sha256(self.checkpoint.read_bytes()).hexdigest())
        self.assertEqual(manifest["dataset"]["sha256"], __import__("hashlib").sha256(self.dataset.read_bytes()).hexdigest())
        self.assertIsNotNone(manifest["parent_checkpoint_sha256"])
        self.assertTrue(validate_checkpoint_manifest(manifest)["valid"])

    def test_write_and_verify_round_trip(self):
        manifest = self.build()
        result = write_checkpoint_manifest(self.manifest_path, manifest)
        self.assertTrue(result["written"])
        verified = verify_checkpoint_manifest(self.manifest_path, self.checkpoint, self.dataset, parent_checkpoint_path=self.parent)
        self.assertTrue(verified["verified"])
        self.assertTrue(all(verified["checks"].values()))

    def test_tampered_checkpoint_and_dataset_are_detected(self):
        write_checkpoint_manifest(self.manifest_path, self.build())
        self.dataset.write_text("changed dataset bytes", encoding="utf-8")
        result = verify_checkpoint_manifest(self.manifest_path, self.checkpoint, self.dataset, parent_checkpoint_path=self.parent)
        self.assertFalse(result["verified"])
        self.assertFalse(result["checks"]["dataset_matches"])

    def test_wrong_parent_is_detected(self):
        write_checkpoint_manifest(self.manifest_path, self.build())
        wrong = self.root / "wrong-parent.pt"
        wrong.write_bytes(b"not the parent")
        result = verify_checkpoint_manifest(self.manifest_path, self.checkpoint, self.dataset, parent_checkpoint_path=wrong)
        self.assertFalse(result["checks"]["parent_matches"])

    def test_schema_rejects_missing_or_extra_fields(self):
        manifest = self.build()
        with self.assertRaises(ValueError):
            validate_checkpoint_manifest({**manifest, "unexpected": True})
        with self.assertRaises(ValueError):
            validate_checkpoint_manifest({k: v for k, v in manifest.items() if k != "metrics"})

    def test_invalid_metrics_and_overwrite_are_rejected(self):
        with self.assertRaises(ValueError):
            build_checkpoint_manifest(self.checkpoint, self.dataset, stage="pretrain", training_config={}, metrics={"loss": float("nan")})
        write_checkpoint_manifest(self.manifest_path, self.build())
        with self.assertRaises(FileExistsError):
            write_checkpoint_manifest(self.manifest_path, self.build())


if __name__ == "__main__":
    unittest.main()
