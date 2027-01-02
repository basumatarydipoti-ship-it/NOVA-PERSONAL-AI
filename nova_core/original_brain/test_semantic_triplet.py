import unittest
from .semantic_memory import SemanticMemoryEncoder, SemanticTriplet, SemanticTrainingConfig
from .semantic_triplet_dataset import (
    SemanticTripletDataset, build_semantic_triplet_dataset,
    semantic_triplet_digest, validate_semantic_triplet_dataset,
)

class SemanticTripletTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            SemanticTriplet("solar panels", "photovoltaic modules", "piano sonata", True, "reviewed"),
            SemanticTriplet("wind turbines", "wind power generation", "ocean tides", True, "reviewed"),
            SemanticTriplet("battery storage", "grid energy storage", "classical orchestra", True, "reviewed"),
            SemanticTriplet("hydropower station", "water electricity generation", "keyboard music", True, "reviewed"),
        ]

    def test_triplet_validation_rejects_empty_and_duplicate_text(self):
        with self.assertRaises(ValueError):
            SemanticTriplet("same", " SAME ", "negative", True, "source")
        with self.assertRaises(ValueError):
            SemanticTriplet("anchor", "positive", "negative", True, "")

    def test_triplet_training_produces_finite_losses(self):
        encoder = SemanticMemoryEncoder(SemanticTrainingConfig(input_dim=256, embedding_dim=24, epochs=5, batch_size=2, seed=5))
        losses = encoder.fit_triplets(self.rows[:2])
        self.assertTrue(encoder.is_trained)
        self.assertEqual(len(losses), 5)
        self.assertTrue(all(loss >= 0 for loss in losses))
        self.assertEqual(encoder.last_training_report["training_triplets"], 2)

    def test_triplet_training_is_deterministic(self):
        config = SemanticTrainingConfig(input_dim=128, embedding_dim=16, epochs=3, batch_size=2, seed=11)
        left, right = SemanticMemoryEncoder(config), SemanticMemoryEncoder(config)
        self.assertEqual(left.fit_triplets(self.rows[:2]), right.fit_triplets(self.rows[:2]))

    def test_triplet_training_rejects_pending_data(self):
        pending = [SemanticTriplet("a", "b", "c", False, "pending")]
        with self.assertRaisesRegex(ValueError, "unapproved"):
            SemanticMemoryEncoder().fit_triplets(pending)

    def test_triplet_training_rejects_text_leakage(self):
        train = self.rows[:1]
        validation = [SemanticTriplet("new anchor", "new positive", "piano sonata", True, "validation")]
        with self.assertRaisesRegex(ValueError, "overlap"):
            SemanticMemoryEncoder().fit_triplets(train, validation_triplets=validation)

    def test_triplet_training_is_transactional(self):
        encoder = SemanticMemoryEncoder(SemanticTrainingConfig(input_dim=128, embedding_dim=16, epochs=2))
        encoder.fit_triplets(self.rows[:2])
        before = encoder.similarity("solar panels", "photovoltaic modules")
        encoder.fit_triplets(self.rows[:2])
        self.assertAlmostEqual(before, encoder.similarity("solar panels", "photovoltaic modules"), places=6)

    def test_dataset_split_is_leakage_free(self):
        dataset = build_semantic_triplet_dataset(self.rows, seed=4)
        validate_semantic_triplet_dataset(dataset)
        train_texts = {x for row in dataset.train for x in (row.anchor, row.positive, row.negative)}
        eval_texts = {x for row in dataset.evaluation for x in (row.anchor, row.positive, row.negative)}
        self.assertFalse(train_texts & eval_texts)

    def test_dataset_digest_is_stable(self):
        self.assertEqual(semantic_triplet_digest(self.rows), semantic_triplet_digest(list(reversed(self.rows))))

    def test_dataset_validator_detects_tampering(self):
        dataset = build_semantic_triplet_dataset(self.rows, seed=4)
        forged = SemanticTripletDataset(dataset.train, dataset.evaluation, "0" * 64)
        with self.assertRaisesRegex(ValueError, "checksum"):
            validate_semantic_triplet_dataset(forged)

    def test_unapproved_triplet_cannot_enter_dataset(self):
        with self.assertRaisesRegex(ValueError, "unapproved"):
            build_semantic_triplet_dataset(self.rows + [SemanticTriplet("a", "b", "c", False, "pending")])

if __name__ == "__main__":
    unittest.main()
