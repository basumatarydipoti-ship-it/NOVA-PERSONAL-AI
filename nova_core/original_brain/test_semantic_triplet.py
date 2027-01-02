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
        validation_texts = {x for row in dataset.validation for x in (row.anchor, row.positive, row.negative)}
        eval_texts = {x for row in dataset.evaluation for x in (row.anchor, row.positive, row.negative)}
        self.assertFalse(train_texts & validation_texts)
        self.assertFalse(train_texts & eval_texts)
        self.assertFalse(validation_texts & eval_texts)
        self.assertTrue(dataset.validation)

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


    def test_triplet_evaluation_reports_ranking_metrics(self):
        encoder = SemanticMemoryEncoder(SemanticTrainingConfig(input_dim=128, embedding_dim=16, epochs=3))
        encoder.fit_triplets(self.rows[:2])
        metrics = encoder.evaluate_triplets(self.rows[2:])
        self.assertEqual(metrics["count"], 2)
        self.assertGreaterEqual(metrics["accuracy"], 0.0)
        self.assertLessEqual(metrics["accuracy"], 1.0)
        self.assertIn("margin_violation_rate", metrics)

    def test_triplet_evaluation_rejects_unapproved_records(self):
        encoder = SemanticMemoryEncoder(SemanticTrainingConfig(input_dim=128, embedding_dim=16, epochs=2))
        encoder.fit_triplets(self.rows[:2])
        pending = SemanticTriplet("new anchor", "new positive", "new negative", False, "pending")
        with self.assertRaisesRegex(ValueError, "approved"):
            encoder.evaluate_triplets([pending])

    def test_triplet_evaluation_requires_trained_encoder(self):
        with self.assertRaisesRegex(ValueError, "trained"):
            SemanticMemoryEncoder().evaluate_triplets(self.rows[:1])

    def test_triplet_candidate_training_requires_approval_and_saves_evaluation(self):
        import tempfile
        from pathlib import Path
        from .semantic_triplet_training import train_semantic_triplet_candidate
        dataset = build_semantic_triplet_dataset(self.rows, seed=4)
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "triplet.pt"
            with self.assertRaises(PermissionError):
                train_semantic_triplet_candidate(dataset, target)
            report = train_semantic_triplet_candidate(
                dataset, target, approved=True,
                config=SemanticTrainingConfig(input_dim=128, embedding_dim=16, epochs=2, batch_size=2),
            )
            self.assertTrue(target.exists())
            self.assertEqual(report.train_triplets, len(dataset.train))
            self.assertEqual(report.evaluation_metrics["count"], len(dataset.evaluation))
            self.assertEqual(report.validation_metrics["count"], len(dataset.validation))
            self.assertEqual(report.validation_triplets, len(dataset.validation))

    def test_triplet_candidate_training_refuses_overwrite(self):
        import tempfile
        from pathlib import Path
        from .semantic_triplet_training import train_semantic_triplet_candidate
        dataset = build_semantic_triplet_dataset(self.rows, seed=4)
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "triplet.pt"
            target.write_text("existing")
            with self.assertRaises(FileExistsError):
                train_semantic_triplet_candidate(dataset, target, approved=True)


    def test_triplet_validation_loss_is_recorded_for_early_stopping(self):
        encoder = SemanticMemoryEncoder(SemanticTrainingConfig(
            input_dim=128, embedding_dim=16, epochs=5, batch_size=2,
            validation_patience=2, validation_min_delta=0.00001,
        ))
        encoder.fit_triplets(self.rows[:2], validation_triplets=self.rows[2:3])
        report = encoder.last_training_report
        self.assertEqual(len(report["validation_losses"]), report["epochs_completed"])
        self.assertEqual(report["selection_metric"], "validation_triplet_loss")

    def test_triplet_validation_split_is_deterministic(self):
        first = build_semantic_triplet_dataset(self.rows, seed=22)
        second = build_semantic_triplet_dataset(self.rows, seed=22)
        self.assertEqual(first, second)

    def test_triplet_dataset_requires_three_independent_components(self):
        with self.assertRaisesRegex(ValueError, "three"):
            build_semantic_triplet_dataset(self.rows[:2])

    def test_triplet_fraction_sum_must_be_below_one(self):
        with self.assertRaisesRegex(ValueError, "sum"):
            build_semantic_triplet_dataset(self.rows, evaluation_fraction=0.5, validation_fraction=0.5)
\n
    def test_dataset_validator_rejects_mutable_partition_container(self):
        dataset = build_semantic_triplet_dataset(self.rows, seed=4)
        forged = SemanticTripletDataset(list(dataset.train), dataset.evaluation, dataset.dataset_sha256, dataset.validation)
        with self.assertRaisesRegex(TypeError, "tuples"):
            validate_semantic_triplet_dataset(forged)

    def test_dataset_validator_rejects_malformed_digest(self):
        dataset = build_semantic_triplet_dataset(self.rows, seed=4)
        forged = SemanticTripletDataset(dataset.train, dataset.evaluation, "not-a-digest", dataset.validation)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            validate_semantic_triplet_dataset(forged)
\nif __name__ == "__main__":
    unittest.main()
