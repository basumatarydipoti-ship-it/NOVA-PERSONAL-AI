import unittest
import tempfile
from pathlib import Path

import torch

from .semantic_memory import SemanticPair
from .semantic_multiview import (
    MultiViewConfig, MultiViewSemanticEncoder, extract_multiview_features,
    multiview_vector,
)


class MultiViewFeatureTests(unittest.TestCase):
    def test_extracts_three_independent_views(self):
        features = extract_multiview_features("Solar panels नहीं work, लेकिन sunlight helps!")
        self.assertEqual(set(features), {"lexical", "character", "structural"})
        self.assertIn("u:solar", features["lexical"])
        self.assertTrue(any(value.startswith("c3:") for value in features["character"]))
        self.assertIn("negation_present", features["structural"])
        self.assertIn("contrast_present", features["structural"])

    def test_hindi_english_code_switch_is_detected(self):
        features = extract_multiview_features("Solar ऊर्जा is useful")
        self.assertIn("code_switch:mixed", features["structural"])
        self.assertIn("script:dev", features["structural"])
        self.assertIn("script:lat", features["structural"])

    def test_numeric_question_and_url_structure(self):
        features = extract_multiview_features("Why is 5MW useful? https://example.com")
        self.assertIn("has_number:1", features["structural"])
        self.assertIn("has_url:1", features["structural"])
        self.assertIn("questions:1", features["structural"])

    def test_features_are_deterministic_and_unicode_safe(self):
        first = extract_multiview_features("क्यों नहीं? Café")
        second = extract_multiview_features("क्यों नहीं? Cafe\u0301")
        self.assertEqual(first, second)

    def test_multiview_vectors_are_finite_and_normalized(self):
        vectors = multiview_vector("Solar panels ऊर्जा", 128)
        self.assertEqual(len(vectors), 3)
        for vector in vectors:
            self.assertTrue(torch.isfinite(vector).all())
            self.assertAlmostEqual(float(vector.norm()), 1.0, places=5)

    def test_empty_feature_view_can_be_zero(self):
        vectors = multiview_vector("!!!", 128)
        self.assertTrue(all(torch.isfinite(vector).all() for vector in vectors))

    def test_vector_size_validation(self):
        for size in (True, 7, 0):
            with self.subTest(size=size):
                with self.assertRaises(ValueError):
                    multiview_vector("solar", size)

    def test_blank_text_rejected(self):
        with self.assertRaises(ValueError):
            extract_multiview_features("  ")


class MultiViewEncoderTests(unittest.TestCase):
    def setUp(self):
        self.train = [
            SemanticPair("solar panels generate electricity", "photovoltaic modules make power", True, True, "reviewed"),
            SemanticPair("wind turbines generate power", "wind energy produces electricity", True, True, "reviewed"),
            SemanticPair("solar energy from sunlight", "photovoltaic power from the sun", True, True, "reviewed"),
            SemanticPair("piano music performance", "classical keyboard concert", False, True, "reviewed"),
            SemanticPair("ocean tide cycles", "moon gravity and sea levels", False, True, "reviewed"),
            SemanticPair("cooking rice dinner", "prepare a meal in kitchen", False, True, "reviewed"),
        ]
        self.validation = [
            SemanticPair("sunlight electricity generation", "solar photovoltaic power", True, True, "validation"),
            SemanticPair("orchestra classical concert", "keyboard music performance", False, True, "validation"),
        ]
        self.config = MultiViewConfig(view_dim=64, embedding_dim=16, hidden_dim=32,
                                      epochs=4, batch_size=3, learning_rate=0.01, patience=3)

    def test_training_is_deterministic(self):
        first = MultiViewSemanticEncoder(self.config)
        second = MultiViewSemanticEncoder(self.config)
        first.fit(self.train)
        second.fit(self.train)
        self.assertEqual(first.fingerprint(), second.fingerprint())
        self.assertAlmostEqual(first.similarity("solar power", "photovoltaic energy"),
                               second.similarity("solar power", "photovoltaic energy"), places=6)

    def test_training_learns_three_view_weights(self):
        encoder = MultiViewSemanticEncoder(self.config)
        losses = encoder.fit(self.train)
        self.assertTrue(encoder.is_trained)
        self.assertGreaterEqual(len(losses), 1)
        weights = encoder.view_weights()
        self.assertEqual(set(weights), {"lexical", "character", "structural"})
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=6)
        self.assertTrue(all(value > 0 for value in weights.values()))

    def test_validation_selects_checkpoint_and_reports_metrics(self):
        encoder = MultiViewSemanticEncoder(self.config)
        encoder.fit(self.train, validation_pairs=self.validation)
        report = encoder.last_training_report
        self.assertEqual(report["validation_pairs"], 2)
        self.assertEqual(report["selection_metric"], "validation_loss")
        self.assertEqual(len(report["validation_losses"]), report["epochs_completed"])

    def test_train_validation_text_overlap_rejected(self):
        validation = [
            SemanticPair("solar panels generate electricity", "new solar text", True, True, "validation"),
            SemanticPair("other music", "another concert", False, True, "validation"),
        ]
        with self.assertRaisesRegex(ValueError, "overlap"):
            MultiViewSemanticEncoder(self.config).fit(self.train, validation_pairs=validation)

    def test_unapproved_and_unbalanced_training_rejected(self):
        with self.assertRaisesRegex(ValueError, "unapproved"):
            MultiViewSemanticEncoder(self.config).fit([
                SemanticPair("a", "b", True, False, "pending")
            ])
        with self.assertRaisesRegex(ValueError, "positive and negative"):
            MultiViewSemanticEncoder(self.config).fit([
                SemanticPair("a", "b", True, True, "reviewed")
            ])

    def test_fit_is_transactional_on_validation_error(self):
        encoder = MultiViewSemanticEncoder(self.config)
        encoder.fit(self.train)
        before = encoder.fingerprint()
        with self.assertRaises(ValueError):
            encoder.fit(self.train, validation_pairs=self.train)
        self.assertEqual(before, encoder.fingerprint())

    def test_evaluation_reports_confusion_and_class_metrics(self):
        encoder = MultiViewSemanticEncoder(self.config)
        encoder.fit(self.train)
        metrics = encoder.evaluate_pairs(self.validation, threshold=0.0)
        self.assertEqual(metrics["count"], 2)
        self.assertEqual(metrics["tp"] + metrics["tn"] + metrics["fp"] + metrics["fn"], 2)
        self.assertGreaterEqual(metrics["f1"], 0.0)
        self.assertLessEqual(metrics["f1"], 1.0)

    def test_evaluation_requires_training_and_valid_threshold(self):
        encoder = MultiViewSemanticEncoder(self.config)
        with self.assertRaises(RuntimeError):
            encoder.evaluate_pairs(self.validation)
        encoder.fit(self.train)
        with self.assertRaises(ValueError):
            encoder.evaluate_pairs(self.validation, threshold=float("nan"))

    def test_encode_many_matches_single_encoding(self):
        encoder = MultiViewSemanticEncoder(self.config)
        encoder.fit(self.train)
        texts = ["solar energy", "classical music", "wind power"]
        batch = encoder.encode_many(texts)
        self.assertEqual(tuple(batch.shape), (3, self.config.embedding_dim))
        for index, text in enumerate(texts):
            self.assertTrue(torch.allclose(batch[index], encoder.encode(text), atol=1e-6))

    def test_rank_is_stable_and_returns_original_indices(self):
        encoder = MultiViewSemanticEncoder(self.config)
        encoder.fit(self.train)
        candidates = ["classical music", "solar photovoltaic power", "wind electricity"]
        ranked = encoder.rank("solar panels", candidates, limit=2)
        self.assertEqual(len(ranked), 2)
        self.assertEqual(ranked, encoder.rank("solar panels", candidates, limit=2))
        self.assertTrue(all(0 <= index < len(candidates) for index, _ in ranked))

    def test_triplet_evaluation_reports_margin_and_violations(self):
        encoder = MultiViewSemanticEncoder(self.config)
        encoder.fit(self.train)
        metrics = encoder.evaluate_triplets([
            ("solar panels", "photovoltaic energy", "piano concert"),
            ("wind electricity", "wind power", "ocean tide"),
        ], margin=0.1)
        self.assertEqual(metrics["count"], 2)
        self.assertGreaterEqual(metrics["accuracy"], 0.0)
        self.assertLessEqual(metrics["accuracy"], 1.0)
        self.assertIn("margin_violation_rate", metrics)

    def test_triplet_evaluation_validates_inputs(self):
        encoder = MultiViewSemanticEncoder(self.config)
        with self.assertRaises(RuntimeError):
            encoder.evaluate_triplets([("a", "b", "c")])
        encoder.fit(self.train)
        with self.assertRaises(ValueError):
            encoder.evaluate_triplets([("a", "b")])
        with self.assertRaises(ValueError):
            encoder.evaluate_triplets([("a", "b", "c")], margin=float("nan"))

    def test_checkpoint_round_trip_preserves_fingerprint_and_output(self):
        encoder = MultiViewSemanticEncoder(self.config)
        encoder.fit(self.train)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "multi-view.pt"
            encoder.save(path)
            restored = MultiViewSemanticEncoder.load(path)
            self.assertEqual(restored.fingerprint(), encoder.fingerprint())
            self.assertTrue(torch.allclose(restored.encode("solar energy"),
                                           encoder.encode("solar energy"), atol=1e-6))
            self.assertEqual(restored.last_training_report, encoder.last_training_report)

    def test_checkpoint_rejects_modified_weights(self):
        encoder = MultiViewSemanticEncoder(self.config)
        encoder.fit(self.train)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "multi-view.pt"
            encoder.save(path)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            first = next(iter(payload["state_dict"]))
            payload["state_dict"][first].view(-1)[0] += 0.5
            torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, "checksum"):
                MultiViewSemanticEncoder.load(path)

    def test_checkpoint_rejects_unknown_format(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.pt"
            torch.save({"format_version": 999}, path)
            with self.assertRaisesRegex(ValueError, "format"):
                MultiViewSemanticEncoder.load(path)

    def test_fingerprint_changes_after_training(self):
        encoder = MultiViewSemanticEncoder(self.config)
        before = encoder.fingerprint()
        encoder.fit(self.train)
        self.assertNotEqual(before, encoder.fingerprint())

    def test_config_rejects_invalid_values(self):
        for kwargs in ({"view_dim": 4}, {"epochs": True}, {"learning_rate": float("nan")},
                       {"patience": -1}, {"margin": 3.0}, {"max_grad_norm": 0}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    MultiViewConfig(**kwargs)


if __name__ == "__main__":
    unittest.main()
