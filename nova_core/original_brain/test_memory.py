"""Tests for persistent memory storage, retrieval, correction and links."""
import tempfile
import unittest
from pathlib import Path

from .memory import MemoryStore
from .semantic_memory import SemanticMemoryEncoder, SemanticPair, SemanticTrainingConfig


class MemoryStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp.name) / "nova-memory.sqlite3"
        self.store = MemoryStore(self.db_path)

    def tearDown(self):
        self.temp.cleanup()

    def test_add_rejects_boolean_or_non_integer_importance(self):
        for value in (True, False, 2.5, "3"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.store.add("Invalid importance.", importance=value)

    def test_add_rejects_non_text_metadata_and_malformed_tags(self):
        with self.assertRaises(ValueError):
            self.store.add("Invalid category.", category=7)
        with self.assertRaises(ValueError):
            self.store.add("Invalid source.", source=None)
        with self.assertRaises(ValueError):
            self.store.add("Tags must be a collection.", tags="not-a-tag-list")
        with self.assertRaises(ValueError):
            self.store.add("Tags must be text.", tags=["valid", 9])

    def test_memory_persists_across_store_instances(self):
        saved = self.store.add("NOVA uses Hindi and English.", category="identity", importance=5)
        reopened = MemoryStore(self.db_path)
        loaded = reopened.get(saved.memory_id)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.content, saved.content)

    def test_retrieval_ranks_relevant_important_memory(self):
        relevant = self.store.add("Solar farm project targets five megawatts.", importance=5, tags=["solar"])
        self.store.add("Favourite music is classical piano.", importance=1)
        matches = self.store.retrieve("solar farm capacity")
        self.assertEqual(matches[0].memory.memory_id, relevant.memory_id)
        self.assertIn("solar", matches[0].matched_terms)

    def test_bm25_downweights_common_terms_and_ranks_rare_match(self):
        common = self.store.add(
            "NOVA memory architecture and model training notes.", importance=5
        )
        rare = self.store.add(
            "NOVA tokenizer byte pair encoding vocabulary experiment.", importance=3
        )
        matches = self.store.retrieve("NOVA tokenizer vocabulary")
        self.assertEqual(matches[0].memory.memory_id, rare.memory_id)
        self.assertIn("tokenizer", matches[0].matched_terms)
        self.assertNotIn(common.memory_id, [item.memory.memory_id for item in matches[:1]])

    def test_bm25_retrieval_handles_unicode_hindi_terms(self):
        saved = self.store.add("NOVA हिंदी और English भाषा अभ्यास.", importance=5)
        matches = self.store.retrieve("हिंदी भाषा")
        self.assertTrue(matches)
        self.assertEqual(matches[0].memory.memory_id, saved.memory_id)
        self.assertIn("हिंदी", matches[0].matched_terms)

    def test_correction_updates_content_and_tags(self):
        saved = self.store.add("NOVA supports English only.", tags=["language"])
        corrected = self.store.correct(
            saved.memory_id, "NOVA supports Hindi and English.",
            category="product", importance=5, tags=["language", "hindi"],
        )
        self.assertEqual(corrected.content, "NOVA supports Hindi and English.")
        self.assertEqual(corrected.importance, 5)
        self.assertEqual(corrected.tags, ("hindi", "language"))
        self.assertGreater(corrected.updated_at, saved.updated_at)

    def test_archive_hides_memory_from_default_retrieval(self):
        saved = self.store.add("Old project detail.")
        self.store.archive(saved.memory_id)
        self.assertEqual(self.store.retrieve("project detail"), [])
        self.assertEqual(self.store.list(include_archived=True)[0].status, "archived")

    def test_related_memory_suggestions_and_explicit_links(self):
        first = self.store.add("NOVA neural model training pipeline", tags=["nova", "training"])
        second = self.store.add("NOVA training dataset evaluation", tags=["nova", "training"])
        unrelated = self.store.add("Garden plants and watering schedule")
        suggestions = self.store.suggest_links(first.memory_id, minimum_overlap=2)
        self.assertEqual(suggestions[0].memory.memory_id, second.memory_id)
        self.assertNotIn(unrelated.memory_id, [item.memory.memory_id for item in suggestions])
        link = self.store.link(first.memory_id, second.memory_id, relation="supports")
        self.assertEqual(link.relation, "supports")
        self.assertEqual(len(self.store.links(first.memory_id)), 1)

    def test_retrieve_many_combines_current_request_with_context_queries(self):
        solar = self.store.add("Solar farm capacity target is five megawatts.", importance=5)
        logistics = self.store.add("Logistics property project focuses on highway warehouses.", importance=4)
        matches = self.store.retrieve_many(["what about the target?", "solar farm capacity"])
        self.assertEqual(matches[0].memory.memory_id, solar.memory_id)
        self.assertNotEqual(matches[0].memory.memory_id, logistics.memory_id)

    def test_retrieve_many_deduplicates_queries_and_memories(self):
        saved = self.store.add("NOVA original brain memory retrieval.", importance=5)
        matches = self.store.retrieve_many(["NOVA memory", "NOVA memory", "memory retrieval"])
        self.assertEqual(sum(item.memory.memory_id == saved.memory_id for item in matches), 1)

    def test_retrieve_many_rejects_invalid_limit(self):
        with self.assertRaises(ValueError):
            self.store.retrieve_many(["NOVA"], limit=0)

    def test_related_concepts_recall_memory_with_different_wording(self):
        bridge = self.store.add(
            "Renewable power can be generated by solar photovoltaic panels.",
            importance=4,
        )
        target = self.store.add(
            "Photovoltaic modules convert sunlight into electricity.",
            importance=5,
        )
        unrelated = self.store.add(
            "Classical piano music and orchestral composition.",
            importance=3,
        )
        matches = self.store.retrieve_related_concepts(
            "renewable power", limit=5
        )
        ids = [item.memory.memory_id for item in matches]
        self.assertIn(bridge.memory_id, ids)
        self.assertIn(target.memory_id, ids)
        self.assertNotIn(unrelated.memory_id, ids)
        target_match = next(item for item in matches if item.memory.memory_id == target.memory_id)
        self.assertTrue(any(term.startswith("related:") for term in target_match.matched_terms))

    def test_related_concept_retrieval_validates_limits_and_weight(self):
        with self.assertRaises(ValueError):
            self.store.retrieve_related_concepts("NOVA", limit=0)
        with self.assertRaises(ValueError):
            self.store.retrieve_related_concepts("NOVA", association_weight=float("nan"))

    def test_related_concept_retrieval_falls_back_without_expansion(self):
        saved = self.store.add("NOVA private assistant architecture.")
        matches = self.store.retrieve_related_concepts("NOVA private assistant")
        self.assertEqual(matches[0].memory.memory_id, saved.memory_id)

    def test_associative_recall_adds_directly_linked_memory(self):
        seed = self.store.add("NOVA neural brain architecture.", importance=5)
        linked = self.store.add("NOVA training uses approved conversation examples.", importance=4)
        unrelated = self.store.add("Favourite garden flowers.", importance=5)
        self.store.link(seed.memory_id, linked.memory_id, relation="training_detail")
        matches = self.store.retrieve_associated(["NOVA neural brain"], limit=5)
        ids = [item.memory.memory_id for item in matches]
        self.assertIn(seed.memory_id, ids)
        self.assertIn(linked.memory_id, ids)
        self.assertNotIn(unrelated.memory_id, ids)
        linked_match = next(item for item in matches if item.memory.memory_id == linked.memory_id)
        self.assertIn("linked:training_detail", linked_match.matched_terms)
        self.assertLess(linked_match.score, next(item.score for item in matches if item.memory.memory_id == seed.memory_id))

    def test_associative_recall_is_one_hop_only(self):
        first = self.store.add("NOVA neural architecture.", importance=5)
        second = self.store.add("Model training details.", importance=4)
        third = self.store.add("Evaluation checklist and benchmark results.", importance=3)
        self.store.link(first.memory_id, second.memory_id)
        self.store.link(second.memory_id, third.memory_id)
        matches = self.store.retrieve_associated(["NOVA neural architecture"], limit=5, max_depth=1)
        ids = [item.memory.memory_id for item in matches]
        self.assertIn(second.memory_id, ids)
        self.assertNotIn(third.memory_id, ids)


    def test_associative_recall_traverses_two_hops_with_decay(self):
        first = self.store.add("NOVA neural architecture.", importance=5)
        second = self.store.add("Training pipeline details.", importance=4)
        third = self.store.add("Evaluation benchmark results.", importance=3)
        self.store.link(first.memory_id, second.memory_id, relation="training")
        self.store.link(second.memory_id, third.memory_id, relation="evaluation")
        matches = self.store.retrieve_associated(
            ["NOVA neural architecture"], limit=5, max_depth=2
        )
        by_id = {item.memory.memory_id: item for item in matches}
        self.assertIn(third.memory_id, by_id)
        self.assertIn("depth:2", by_id[third.memory_id].matched_terms)
        self.assertLess(by_id[third.memory_id].score, by_id[second.memory_id].score)

    def test_associative_recall_handles_cycles_without_duplicates(self):
        first = self.store.add("NOVA neural architecture.", importance=5)
        second = self.store.add("Training pipeline details.", importance=4)
        third = self.store.add("Evaluation benchmark results.", importance=3)
        self.store.link(first.memory_id, second.memory_id)
        self.store.link(second.memory_id, third.memory_id)
        self.store.link(third.memory_id, first.memory_id)
        matches = self.store.retrieve_associated(
            ["NOVA neural architecture"], limit=10, max_depth=5
        )
        ids = [item.memory.memory_id for item in matches]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {first.memory_id, second.memory_id, third.memory_id})

    def test_associative_recall_respects_expansion_budget(self):
        seed = self.store.add("NOVA neural architecture.", importance=5)
        linked = [
            self.store.add(f"Related memory item {index} details.", importance=3)
            for index in range(5)
        ]
        for item in linked:
            self.store.link(seed.memory_id, item.memory_id)
        matches = self.store.retrieve_associated(
            ["NOVA neural architecture"], limit=10, max_depth=2, max_expansions=1
        )
        self.assertLessEqual(len(matches), 2)

    def test_associative_recall_validates_traversal_bounds(self):
        with self.assertRaises(ValueError):
            self.store.retrieve_associated(["NOVA"], max_depth=-1)
        with self.assertRaises(ValueError):
            self.store.retrieve_associated(["NOVA"], max_expansions=0)

    def test_associative_recall_validates_weight(self):
        with self.assertRaises(ValueError):
            self.store.retrieve_associated(["NOVA"], association_weight=1.5)

    def _trained_semantic_encoder(self):
        config = SemanticTrainingConfig(input_dim=256, embedding_dim=32, epochs=8, learning_rate=.02, seed=7)
        pairs = [
            SemanticPair("solar photovoltaic panels", "sunlight converted into electricity", True, True, "reviewed-link"),
            SemanticPair("renewable energy farm", "photovoltaic power generation", True, True, "reviewed-link"),
            SemanticPair("classical piano composition", "orchestral music performance", True, True, "reviewed-link"),
            SemanticPair("solar photovoltaic panels", "classical piano composition", False, True, "reviewed-negative"),
            SemanticPair("renewable energy farm", "orchestral music performance", False, True, "reviewed-negative"),
        ]
        encoder = SemanticMemoryEncoder(config)
        encoder.fit(pairs)
        return encoder

    def test_semantic_retrieval_requires_trained_encoder(self):
        self.store.add("Photovoltaic panels convert sunlight into electricity.")
        encoder = SemanticMemoryEncoder(SemanticTrainingConfig(input_dim=64, embedding_dim=8, epochs=1))
        with self.assertRaisesRegex(ValueError, "trained"):
            self.store.retrieve_semantic("solar power", encoder)

    def test_semantic_retrieval_ranks_memories_and_applies_threshold(self):
        target = self.store.add("Photovoltaic power generation from sunlight.", importance=5)
        self.store.add("Classical piano and orchestral music.", importance=3)
        encoder = self._trained_semantic_encoder()
        matches = self.store.retrieve_semantic("solar photovoltaic", encoder, limit=2)
        self.assertEqual(matches[0].memory.memory_id, target.memory_id)
        self.assertIn("semantic:encoder", matches[0].matched_terms)
        filtered = self.store.retrieve_semantic("solar photovoltaic", encoder, minimum_score=1.0)
        self.assertEqual(filtered, [])

    def test_hybrid_retrieval_combines_lexical_and_semantic_provenance(self):
        target = self.store.add("Photovoltaic power generation from sunlight.", importance=5)
        self.store.add("Classical piano and orchestral music.", importance=3)
        encoder = self._trained_semantic_encoder()
        matches = self.store.retrieve_hybrid("solar photovoltaic", encoder, limit=2)
        self.assertEqual(matches[0].memory.memory_id, target.memory_id)
        self.assertIn("semantic:encoder", matches[0].matched_terms)

    def test_hybrid_retrieval_validates_weights(self):
        encoder = self._trained_semantic_encoder()
        with self.assertRaises(ValueError):
            self.store.retrieve_hybrid("solar", encoder, lexical_weight=float("nan"))
        with self.assertRaises(ValueError):
            self.store.retrieve_hybrid("solar", encoder, lexical_weight=0, semantic_weight=0)

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            self.store.add(" ", importance=3)
        with self.assertRaises(ValueError):
            self.store.add("fact", importance=6)
        with self.assertRaises(ValueError):
            self.store.retrieve("   ")


if __name__ == "__main__":
    unittest.main()
