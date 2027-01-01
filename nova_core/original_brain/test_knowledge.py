"""Tests for NOVA's structured knowledge graph."""
import tempfile
import unittest
from pathlib import Path

from .knowledge import KnowledgeStore


class KnowledgeStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = KnowledgeStore(Path(self.temp.name) / "knowledge.sqlite3")

    def tearDown(self):
        self.temp.cleanup()

    def add_approved(self, subject, predicate, obj, **kwargs):
        fact = self.store.add_fact(subject, predicate, obj, source="reviewed source", **kwargs)
        return self.store.review(fact.fact_id, approve=True)

    def test_new_facts_are_pending_and_hidden_from_retrieval(self):
        fact = self.store.add_fact("NOVA", "supports", "Hindi and English", source="user statement")
        self.assertEqual(fact.status, "pending")
        self.assertEqual(self.store.retrieve("NOVA Hindi"), [])

    def test_approval_enables_retrieval_with_provenance(self):
        fact = self.add_approved("NOVA", "supports", "Hindi and English", confidence=0.95)
        match = self.store.retrieve("Which languages does NOVA support?")[0]
        self.assertEqual(match.fact.fact_id, fact.fact_id)
        self.assertEqual(match.fact.source, "reviewed source")
        self.assertEqual(match.fact.confidence, 0.95)

    def test_rejection_and_review_once(self):
        fact = self.store.add_fact("NOVA", "has", "memory", source="unverified")
        self.store.review(fact.fact_id, approve=False)
        self.assertEqual(self.store.retrieve("NOVA memory"), [])
        with self.assertRaises(ValueError):
            self.store.review(fact.fact_id, approve=True)

    def test_traversal_follows_approved_relationships(self):
        self.add_approved("NOVA", "created_by", "DIPOTI")
        self.add_approved("DIPOTI", "prefers_address", "Master")
        pending = self.store.add_fact("NOVA", "uses", "unverified system", source="unknown")
        paths = self.store.traverse("NOVA", depth=2)
        self.assertEqual({p.end_entity for p in paths}, {"DIPOTI", "Master"})
        self.assertNotIn(pending.fact_id, {f.fact_id for p in paths for f in p.path})

    def test_archive_removes_fact_from_active_graph(self):
        fact = self.add_approved("NOVA", "has", "knowledge graph")
        self.store.archive(fact.fact_id)
        self.assertEqual(self.store.retrieve("NOVA knowledge"), [])
        self.assertEqual(self.store.get(fact.fact_id).status, "archived")

    def test_runtime_includes_retrieved_knowledge(self):
        from .runtime import CognitiveRuntime

        self.add_approved("NOVA", "supports", "Hindi and English")
        result = CognitiveRuntime(knowledge_store=self.store).process(
            "Which languages does NOVA support?"
        )
        self.assertEqual(len(result.retrieved_knowledge), 1)
        self.assertTrue(any("Knowledge: NOVA supports Hindi and English" in item.content
                            for item in result.context.messages))

    def test_validation(self):
        with self.assertRaises(ValueError):
            self.store.add_fact("NOVA", "supports", "Hindi", source="x", confidence=1.1)
        with self.assertRaises(ValueError):
            self.store.traverse("NOVA", depth=4)


if __name__ == "__main__":
    unittest.main()
