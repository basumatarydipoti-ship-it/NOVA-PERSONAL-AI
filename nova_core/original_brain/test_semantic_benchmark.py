import unittest
from .semantic_memory import SemanticMemoryEncoder, SemanticPair, SemanticTrainingConfig
from .semantic_benchmark import SemanticBenchmarkCase, semantic_benchmark_digest, evaluate_semantic_benchmark

class SemanticBenchmarkTests(unittest.TestCase):
    def setUp(self):
        pairs = [
            SemanticPair("solar photovoltaic panels", "solar electricity generation", True, True, "reviewed"),
            SemanticPair("wind turbine power", "wind electricity production", True, True, "reviewed"),
            SemanticPair("classical piano music", "orchestral composition", True, True, "reviewed"),
            SemanticPair("solar photovoltaic panels", "classical piano music", False, True, "reviewed"),
            SemanticPair("wind turbine power", "orchestral composition", False, True, "reviewed"),
        ]
        self.encoder = SemanticMemoryEncoder(SemanticTrainingConfig(input_dim=256, embedding_dim=24, epochs=5, seed=9))
        self.encoder.fit(pairs)
        self.cases = [
            SemanticBenchmarkCase("solar photovoltaic", ("piano music", "solar electricity generation"), frozenset({1}), "en", True, "reviewed-benchmark"),
            SemanticBenchmarkCase("wind turbines", ("orchestral music", "wind electricity production"), frozenset({1}), "en", True, "reviewed-benchmark"),
            SemanticBenchmarkCase("सौर ऊर्जा", ("शास्त्रीय संगीत", "सौर बिजली उत्पादन"), frozenset({1}), "hi", True, "reviewed-benchmark"),
        ]

    def test_overall_and_group_metrics_are_returned(self):
        report = evaluate_semantic_benchmark(self.encoder, self.cases, k=2)
        self.assertEqual(report["cases"], 3)
        self.assertEqual(report["overall"]["queries_evaluated"], 3)
        self.assertEqual(set(report["groups"]), {"en", "hi"})
        self.assertFalse(report["training_performed"])

    def test_group_aggregates_are_deterministic(self):
        self.assertEqual(
            evaluate_semantic_benchmark(self.encoder, self.cases),
            evaluate_semantic_benchmark(self.encoder, self.cases),
        )

    def test_benchmark_digest_is_stable(self):
        self.assertEqual(semantic_benchmark_digest(self.cases), semantic_benchmark_digest(self.cases))

    def test_unapproved_case_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "approved"):
            SemanticBenchmarkCase("query", ("a", "b"), frozenset({0}), "en", False, "source")

    def test_duplicate_candidates_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            SemanticBenchmarkCase("query", ("Solar", " solar "), frozenset({0}), "en", True, "source")

    def test_invalid_relevance_index_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "out of range"):
            SemanticBenchmarkCase("query", ("a", "b"), frozenset({2}), "en", True, "source")

    def test_empty_relevance_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "non-empty"):
            SemanticBenchmarkCase("query", ("a", "b"), frozenset(), "en", True, "source")

    def test_untrained_encoder_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "trained"):
            evaluate_semantic_benchmark(SemanticMemoryEncoder(), self.cases)

    def test_boolean_k_is_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_semantic_benchmark(self.encoder, self.cases, k=True)

    def test_invalid_case_sequence_is_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_semantic_benchmark(self.encoder, [])

if __name__ == "__main__":
    unittest.main()
