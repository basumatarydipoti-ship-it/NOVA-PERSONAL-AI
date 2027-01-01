"""Tests for NOVA's deterministic cognitive scaffolding."""
import unittest
import tempfile
from pathlib import Path

from .context import ContextMessage, assemble_context, resolve_reference
from .intent import Intent, classify_intent
from .planner import create_plan
from .runtime import CognitiveRuntime
from .memory import MemoryStore
from .semantic_memory import SemanticMemoryEncoder, SemanticPair, SemanticTrainingConfig
from .semantic_index import SemanticMemoryIndex


class ContextAssemblyTests(unittest.TestCase):
    def test_current_request_is_preserved_and_budget_respected(self):
        context = assemble_context(
            "solar project next step",
            history=[ContextMessage("user", "old discussion " * 20)],
            memories=["solar target is five MW", "unrelated music preference"],
            max_characters=180,
        )
        self.assertEqual(context.messages[-1].source, "current_request")
        self.assertTrue(any(item.source == "supplied_memory" for item in context.messages))
        self.assertLessEqual(context.used_characters, 180)

    def test_current_request_too_large_is_rejected(self):
        with self.assertRaises(ValueError):
            assemble_context("long request", max_characters=2)

    def test_invalid_history_type_is_rejected(self):
        with self.assertRaises(TypeError):
            assemble_context("hello", history=["not a message"])

    def test_history_is_a_contiguous_recent_suffix(self):
        history = [
            ContextMessage("user", "older short turn"),
            ContextMessage("assistant", "middle " * 60),
            ContextMessage("user", "latest short turn"),
        ]
        context = assemble_context("follow up", history=history, max_characters=100)
        contents = [item.content for item in context.messages]
        self.assertIn("latest short turn", contents)
        self.assertNotIn("older short turn", contents)
        self.assertNotIn("middle " * 60, contents)
        self.assertEqual(context.omitted_history, 2)

    def test_recent_history_order_is_preserved(self):
        history = [
            ContextMessage("user", "first"),
            ContextMessage("assistant", "second"),
            ContextMessage("user", "third"),
        ]
        context = assemble_context("fourth", history=history, max_characters=300)
        conversation = [item.content for item in context.messages if item.source == "conversation"]
        self.assertEqual(conversation, ["first", "second", "third"])

    def test_budget_includes_rendering_labels(self):
        context = assemble_context("hello", max_characters=100)
        self.assertGreater(context.used_characters, len("hello"))
        self.assertLessEqual(context.used_characters, 100)

    def test_what_did_i_say_resolves_to_latest_user_turn(self):
        history = [
            ContextMessage("user", "My preferred option is the blue design."),
            ContextMessage("assistant", "We can compare the blue and black designs."),
            ContextMessage("user", "I also mentioned a budget of 500."),
        ]
        reference = resolve_reference("What did I say earlier?", history)
        self.assertIsNotNone(reference)
        self.assertIn("I also mentioned a budget of 500.", reference.content)

    def test_previous_version_resolves_to_latest_assistant_turn(self):
        history = [
            ContextMessage("assistant", "Version one used a simple memory store."),
            ContextMessage("user", "Can we improve it?"),
            ContextMessage("assistant", "Version two added reviewed retrieval."),
        ]
        reference = resolve_reference("Go back to the previous version.", history)
        self.assertIsNotNone(reference)
        self.assertIn("Version two added reviewed retrieval.", reference.content)

    def test_reference_is_added_to_context_when_recent_turn_was_omitted(self):
        history = [
            ContextMessage("user", "The old project codename was BLUE COMET."),
            ContextMessage("assistant", "unrelated " * 80),
        ]
        context = assemble_context(
            "What did I say earlier?", history=history, max_characters=220
        )
        refs = [item for item in context.messages if item.source == "reference_resolution"]
        self.assertEqual(len(refs), 1)
        self.assertNotIn("unrelated", " ".join(item.content for item in context.messages))
        self.assertLessEqual(context.used_characters, 220)

    def test_no_reference_is_invented_without_a_matching_cue(self):
        self.assertIsNone(resolve_reference(
            "Tell me about memory systems.",
            [ContextMessage("user", "I like blue.")],
        ))


class IntentAndPlanningTests(unittest.TestCase):
    def test_hindi_and_english_troubleshooting_cues(self):
        self.assertEqual(classify_intent("The API is not working").intent, Intent.TROUBLESHOOT)
        self.assertEqual(classify_intent("ये काम नहीं कर रहा").intent, Intent.TROUBLESHOOT)

    def test_action_plan_requires_confirmation(self):
        result = classify_intent("Deploy this service")
        plan = create_plan(result, "Deploy this service")
        self.assertEqual(plan.intent, Intent.ACTION)
        self.assertTrue(plan.requires_user_confirmation)
        self.assertIn("Wait for explicit confirmation", plan.steps[-1])

    def test_question_routes_to_fact_checking_workflow(self):
        plan = create_plan(classify_intent("Why does this happen?"), "Why does this happen?")
        self.assertEqual(plan.intent, Intent.QUESTION)
        self.assertTrue(any("uncertainty" in step for step in plan.steps))


class CognitiveRuntimeTests(unittest.TestCase):
    def test_runtime_combines_context_intent_and_plan(self):
        runtime = CognitiveRuntime(max_context_characters=200)
        result = runtime.process(
            "Help me plan the next NOVA development steps",
            history=[ContextMessage("assistant", "We built a tokenizer.")],
            memories=["NOVA brain targets Hindi and English."],
        )
        self.assertEqual(result.intent.intent, Intent.PLAN)
        self.assertGreater(len(result.plan.steps), 0)
        self.assertLessEqual(result.context.used_characters, 200)

    def test_runtime_retrieves_persistent_memories_when_store_is_connected(self):
        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "memories.sqlite3")
            saved = store.add("NOVA brain uses Hindi and English.", importance=5)
            runtime = CognitiveRuntime(memory_store=store)
            result = runtime.process("NOVA brain languages")
            self.assertEqual(result.retrieved_memories[0].memory.memory_id, saved.memory_id)
            self.assertTrue(any(item.source == "supplied_memory" for item in result.context.messages))

    def test_runtime_uses_recent_user_turns_to_retrieve_older_memories(self):
        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "memories.sqlite3")
            saved = store.add("The solar project capacity target is five megawatts.", importance=5)
            runtime = CognitiveRuntime(memory_store=store)
            result = runtime.process(
                "What about its capacity?",
                history=[ContextMessage("user", "We were discussing the solar project.")],
            )
            self.assertTrue(any(match.memory.memory_id == saved.memory_id
                                for match in result.retrieved_memories))

    def test_runtime_includes_linked_memory_in_associative_recall(self):
        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "memories.sqlite3")
            seed = store.add("NOVA neural brain architecture.", importance=5)
            related = store.add("Approved training examples and evaluation process.", importance=4)
            store.link(seed.memory_id, related.memory_id, relation="implementation_detail")
            result = CognitiveRuntime(memory_store=store).process("NOVA neural brain architecture")
            self.assertTrue(any(item.memory.memory_id == related.memory_id
                                for item in result.retrieved_memories))
            self.assertTrue(any(
                item.evidence.evidence_type == "memory"
                for item in result.reasoning.evidence
            ))

    def test_runtime_returns_reasoning_assessment_from_retrieved_knowledge(self):
        from .knowledge import KnowledgeStore
        with tempfile.TemporaryDirectory() as directory:
            store = KnowledgeStore(Path(directory) / "knowledge.sqlite3")
            fact = store.add_fact(
                "NOVA", "supports languages", "Hindi and English",
                source="founder-confirmed project record", confidence=0.95,
            )
            store.review(fact.fact_id, approve=True)
            result = CognitiveRuntime(knowledge_store=store).process(
                "Which languages does NOVA support?"
            )
            self.assertEqual(result.reasoning.status, "supported")
            self.assertEqual(result.reasoning.evidence[0].evidence.source,
                             "founder-confirmed project record")
            self.assertEqual(result.reasoning.evidence[0].evidence.evidence_type,
                             "knowledge")
            self.assertTrue(result.reasoning.reasoning_steps)

    def _semantic_encoder(self):
        pairs = [
            SemanticPair("solar photovoltaic panels", "sunlight converted into electricity", True, True, "reviewed"),
            SemanticPair("renewable energy farm", "photovoltaic power generation", True, True, "reviewed"),
            SemanticPair("classical piano composition", "orchestral music performance", True, True, "reviewed"),
            SemanticPair("solar photovoltaic panels", "classical piano composition", False, True, "reviewed"),
        ]
        encoder = SemanticMemoryEncoder(SemanticTrainingConfig(input_dim=256, embedding_dim=32, epochs=6, learning_rate=.02))
        encoder.fit(pairs)
        return encoder

    def test_runtime_can_use_opt_in_semantic_memory_retrieval(self):
        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "memories.sqlite3")
            saved = store.add("Photovoltaic power generation from sunlight.", importance=5)
            store.add("Classical piano and orchestral music.")
            result = CognitiveRuntime(memory_store=store, memory_retrieval_mode="semantic", semantic_encoder=self._semantic_encoder()).process("solar photovoltaic")
            self.assertEqual(result.retrieved_memories[0].memory.memory_id, saved.memory_id)
            self.assertTrue(any(item.evidence.evidence_type == "memory" for item in result.reasoning.evidence))

    def test_runtime_can_use_hybrid_memory_retrieval(self):
        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "memories.sqlite3")
            saved = store.add("Photovoltaic power generation from sunlight.", importance=5)
            store.add("Classical piano and orchestral music.")
            result = CognitiveRuntime(memory_store=store, memory_retrieval_mode="hybrid", semantic_encoder=self._semantic_encoder()).process("solar photovoltaic")
            self.assertEqual(result.retrieved_memories[0].memory.memory_id, saved.memory_id)
            self.assertIn("semantic:encoder", result.retrieved_memories[0].matched_terms)

    def test_runtime_can_use_prebuilt_semantic_index(self):
        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "memories.sqlite3")
            saved = store.add("Photovoltaic power generation from sunlight.", importance=5)
            encoder = self._semantic_encoder()
            index = SemanticMemoryIndex.build(store, encoder)
            result = CognitiveRuntime(memory_store=store, memory_retrieval_mode="semantic", semantic_encoder=encoder, semantic_index=index).process("solar photovoltaic")
            self.assertEqual(result.retrieved_memories[0].memory.memory_id, saved.memory_id)
            self.assertIn("semantic:index", result.retrieved_memories[0].matched_terms)

    def test_runtime_requires_trained_encoder_for_semantic_modes(self):
        with self.assertRaisesRegex(ValueError, "memory_store"):
            CognitiveRuntime(memory_retrieval_mode="semantic", semantic_encoder=self._semantic_encoder())
        with self.assertRaisesRegex(ValueError, "trained semantic encoder"):
            CognitiveRuntime(memory_retrieval_mode="semantic")
        with self.assertRaisesRegex(ValueError, "must be trained"):
            CognitiveRuntime(memory_retrieval_mode="semantic", semantic_encoder=SemanticMemoryEncoder())
    def test_runtime_without_store_stays_isolated(self):
        result = CognitiveRuntime().process("What is NOVA?")
        self.assertEqual(result.retrieved_memories, ())

    def test_runtime_does_not_claim_to_execute_actions(self):
        result = CognitiveRuntime().process("Delete this file")
        self.assertTrue(result.plan.requires_user_confirmation)
        self.assertIn("wait", result.plan.steps[-1].casefold())


if __name__ == "__main__":
    unittest.main()
