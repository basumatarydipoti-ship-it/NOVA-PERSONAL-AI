import tempfile
import unittest
from pathlib import Path

import torch

from .semantic_memory import SemanticPair
from .semantic_interaction import PairInteractionConfig, PairInteractionModel, pair_interaction_features


class PairInteractionFeatureTests(unittest.TestCase):
    def test_returns_twenty_bounded_deterministic_features(self):
        first = pair_interaction_features("Solar panels do not work at 5MW?", "Solar panels work at 5MW")
        second = pair_interaction_features("Solar panels do not work at 5MW?", "Solar panels work at 5MW")
        self.assertEqual(len(first), 20)
        self.assertEqual(first, second)
        self.assertTrue(all(0.0 <= value <= 1.0 for value in first))

    def test_negation_conflict_is_detected(self):
        values = pair_interaction_features("solar panels do not work", "solar panels work")
        self.assertEqual(values[12], 0.0)  # negation agreement is false
        self.assertEqual(values[13], 1.0)  # negation conflict is present

    def test_hindi_unicode_and_code_switch_are_supported(self):
        values = pair_interaction_features("सौर ऊर्जा useful है", "solar energy useful है")
        self.assertEqual(len(values), 20)
        self.assertTrue(all(torch.isfinite(torch.tensor(values))))

    def test_numbers_and_character_variants_are_accounted_for(self):
        same = pair_interaction_features("Solar 5MW", "solar 5MW")
        different = pair_interaction_features("Solar 5MW", "solar 10MW")
        self.assertGreater(same[14], different[14])
        self.assertGreaterEqual(same[9], different[9])

    def test_empty_text_rejected(self):
        with self.assertRaises(ValueError):
            pair_interaction_features("", "valid text")


class PairInteractionModelTests(unittest.TestCase):
    def setUp(self):
        self.train = [
            SemanticPair("solar panels generate electricity", "photovoltaic panels make power", True, True, "reviewed"),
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
        self.config = PairInteractionConfig(hidden_dim=12, epochs=5, batch_size=3, patience=3, learning_rate=0.01)

    def test_training_and_probability(self):
        model = PairInteractionModel(self.config)
        losses = model.fit(self.train, validation_pairs=self.validation)
        self.assertTrue(model.is_trained)
        self.assertGreaterEqual(len(losses), 1)
        self.assertGreaterEqual(model.predict_proba("solar energy", "photovoltaic power"), 0.0)
        self.assertLessEqual(model.predict_proba("solar energy", "photovoltaic power"), 1.0)
        self.assertEqual(model.training_report["selection_metric"], "validation_loss")

    def test_training_is_deterministic(self):
        first, second = PairInteractionModel(self.config), PairInteractionModel(self.config)
        first.fit(self.train)
        second.fit(self.train)
        self.assertEqual(first.fingerprint(), second.fingerprint())

    def test_requires_approved_balanced_pairs(self):
        with self.assertRaisesRegex(ValueError, "unapproved"):
            PairInteractionModel(self.config).fit([SemanticPair("a", "b", True, False, "pending")])
        with self.assertRaisesRegex(ValueError, "positive and negative"):
            PairInteractionModel(self.config).fit([SemanticPair("a", "b", True, True, "reviewed")])

    def test_validation_overlap_rejected(self):
        validation = [SemanticPair("solar panels generate electricity", "new text", True, True, "validation"),
                      SemanticPair("other piano", "different music", False, True, "validation")]
        with self.assertRaisesRegex(ValueError, "overlap"):
            PairInteractionModel(self.config).fit(self.train, validation_pairs=validation)

    def test_predict_requires_training(self):
        with self.assertRaises(RuntimeError):
            PairInteractionModel(self.config).predict_proba("a", "b")

    def test_rank_is_stable(self):
        model = PairInteractionModel(self.config)
        model.fit(self.train)
        candidates = ["piano concert", "solar photovoltaic power", "wind electricity"]
        self.assertEqual(model.rank("solar panels", candidates), model.rank("solar panels", candidates))
        self.assertEqual(len(model.rank("solar panels", candidates, limit=2)), 2)

    def test_evaluation_metrics(self):
        model = PairInteractionModel(self.config)
        model.fit(self.train)
        metrics = model.evaluate(self.validation)
        self.assertEqual(metrics["count"], 2)
        self.assertEqual(metrics["tp"] + metrics["tn"] + metrics["fp"] + metrics["fn"], 2)

    def test_checkpoint_round_trip_and_tamper_detection(self):
        model = PairInteractionModel(self.config)
        model.fit(self.train)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "interaction.pt"
            model.save(path)
            restored = PairInteractionModel.load(path)
            self.assertEqual(model.fingerprint(), restored.fingerprint())
            self.assertAlmostEqual(model.predict_proba("solar energy", "photovoltaic power"),
                                   restored.predict_proba("solar energy", "photovoltaic power"), places=6)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            key = next(iter(payload["state_dict"]))
            payload["state_dict"][key].view(-1)[0] += 1
            torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, "checksum"):
                PairInteractionModel.load(path)

    def test_invalid_config_rejected(self):
        with self.assertRaises(ValueError):
            PairInteractionConfig(epochs=0)
        with self.assertRaises(ValueError):
            PairInteractionConfig(learning_rate=float("nan"))


if __name__ == "__main__":
    unittest.main()
