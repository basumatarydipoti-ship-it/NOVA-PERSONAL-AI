import unittest
from .semantic_memory import SemanticMemoryEncoder, SemanticPair, SemanticTrainingConfig
from .semantic_mining import mine_hard_negatives, to_unapproved_pairs

class SemanticMiningTests(unittest.TestCase):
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

    def test_mining_returns_review_only_candidates(self):
        results = mine_hard_negatives(self.encoder, ["solar photovoltaic panels"], [
            "solar electricity generation", "wind turbine power", "classical piano music"
        ], minimum_similarity=-1.0)
        self.assertTrue(results)
        self.assertTrue(all(not item.approved and item.review_required for item in results))

    def test_known_positive_pair_is_never_suggested_as_negative(self):
        results = mine_hard_negatives(self.encoder, ["solar photovoltaic panels"], [
            "solar electricity generation", "classical piano music"
        ], known_positive_pairs=[("solar photovoltaic panels", "solar electricity generation")])
        self.assertNotIn("solar electricity generation", [item.candidate for item in results])

    def test_anchor_itself_is_skipped(self):
        results = mine_hard_negatives(self.encoder, ["solar photovoltaic panels"], [
            "solar photovoltaic panels", "classical piano music"
        ])
        self.assertNotIn("solar photovoltaic panels", [item.candidate for item in results])

    def test_limit_is_applied_per_anchor(self):
        results = mine_hard_negatives(self.encoder, ["solar photovoltaic panels"], [
            "classical piano music", "wind turbine power", "orchestral composition"
        ], limit_per_anchor=1)
        self.assertLessEqual(len(results), 1)

    def test_mining_requires_trained_encoder(self):
        with self.assertRaisesRegex(ValueError, "trained"):
            mine_hard_negatives(SemanticMemoryEncoder(), ["solar"], ["wind"])

    def test_pending_pair_conversion_does_not_approve(self):
        results = mine_hard_negatives(self.encoder, ["solar photovoltaic panels"], [
            "classical piano music"
        ])
        pairs = to_unapproved_pairs(results)
        self.assertTrue(pairs)
        self.assertTrue(all(pair.approved is False and pair.related is False for pair in pairs))

    def test_mining_is_deterministic(self):
        args = (self.encoder, ["solar photovoltaic panels"], ["classical piano music", "wind turbine power"])
        self.assertEqual(mine_hard_negatives(*args), mine_hard_negatives(*args))

    def test_invalid_similarity_threshold_is_rejected(self):
        with self.assertRaises(ValueError):
            mine_hard_negatives(self.encoder, ["solar"], ["wind"], minimum_similarity=2.0)

    def test_invalid_limit_is_rejected(self):
        with self.assertRaises(ValueError):
            mine_hard_negatives(self.encoder, ["solar"], ["wind"], limit_per_anchor=True)

    def test_empty_and_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            mine_hard_negatives(self.encoder, [], ["wind"])
        with self.assertRaises(ValueError):
            mine_hard_negatives(self.encoder, ["solar"], [" "])

if __name__ == "__main__":
    unittest.main()
