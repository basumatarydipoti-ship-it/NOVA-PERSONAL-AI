"""Tests for the cognitive-to-neural response orchestration bridge."""
import unittest

from .assistant import CognitiveAssistant, format_cognitive_prompt
from .context import ContextMessage
from .intent import Intent
from .runtime import CognitiveRuntime


class FakeGenerator:
    def __init__(self):
        self.prompt = None
        self.options = None

    def generate(self, prompt, **options):
        self.prompt = prompt
        self.options = options
        return {"text": "Hello from the test model", "generated_tokens": 5}


class CognitiveAssistantTests(unittest.TestCase):
    def test_runtime_context_and_plan_reach_generator(self):
        generator = FakeGenerator()
        assistant = CognitiveAssistant(generator, CognitiveRuntime())
        result = assistant.respond(
            "Help me plan the next step",
            history=[ContextMessage("assistant", "We built the tokenizer.")],
            memories=["NOVA targets Hindi and English."],
            max_new_tokens=12,
        )
        self.assertEqual(result.response, "Hello from the test model")
        self.assertEqual(result.cognitive.intent.intent, Intent.PLAN)
        self.assertIn("We built the tokenizer.", generator.prompt)
        self.assertIn("NOVA targets Hindi and English.", generator.prompt)
        self.assertIn("[PROPOSED PLAN]", generator.prompt)
        self.assertEqual(generator.options["max_new_tokens"], 12)
        self.assertEqual(result.reflection.status, "insufficient")
        self.assertIn("hello", result.reflection.unsupported_terms)

    def test_current_request_is_last_context_item_before_response(self):
        result = CognitiveRuntime().process(
            "Keep this exact request at the end",
            history=[ContextMessage("assistant", "Older context must come first.")],
            memories=["A relevant stored memory."],
        )
        prompt = format_cognitive_prompt(result)
        request_position = prompt.rfind("Keep this exact request at the end")
        self.assertGreater(request_position, prompt.rfind("[CURRENT REQUEST]"))
        self.assertGreater(prompt.rfind("[RESPONSE]"), request_position)
        self.assertTrue(prompt.endswith("[RESPONSE]\n"))

    def test_prompt_contains_evidence_status_when_available(self):
        from .knowledge import KnowledgeStore
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            store = KnowledgeStore(Path(directory) / "knowledge.sqlite3")
            fact = store.add_fact(
                "NOVA", "supports languages", "Hindi and English",
                source="reviewed project record", confidence=0.9,
            )
            store.review(fact.fact_id, approve=True)
            runtime = CognitiveRuntime(knowledge_store=store)
            result = runtime.process("Which languages does NOVA support?")
            prompt = format_cognitive_prompt(result)
            self.assertIn("[EVIDENCE STATUS]", prompt)
            self.assertIn("reviewed project record", prompt)
            self.assertIn("Which languages does NOVA support?", prompt)


    def test_approved_library_documents_are_retrieved_into_prompt(self):
        from .knowledge_library import KnowledgeLibrary
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            library = KnowledgeLibrary(Path(directory) / "library.sqlite3")
            document = library.add_document(
                "Python functions",
                "Python functions are defined with the def keyword. Functions group reusable statements and can accept parameters.",
                source_url="https://docs.example.org/python/functions",
                license_name="CC-BY-4.0",
                license_url="https://creativecommons.org/licenses/by/4.0/",
                language="en",
                category="programming",
            )
            # Pending material must not leak into NOVA's prompt.
            pending_generator = FakeGenerator()
            CognitiveAssistant(
                pending_generator, knowledge_library=library
            ).respond("How do Python functions work?")
            self.assertNotIn("Python functions are defined", pending_generator.prompt)

            library.review(document.document_id, approve=True)
            generator = FakeGenerator()
            result = CognitiveAssistant(
                generator, knowledge_library=library
            ).respond("How do Python functions work?")
            self.assertIn("[APPROVED KNOWLEDGE LIBRARY", generator.prompt)
            self.assertIn("Python functions are defined", generator.prompt)
            self.assertIn("https://docs.example.org/python/functions", generator.prompt)
            self.assertEqual(result.response, "Hello from the test model")

    def test_invalid_generator_is_rejected(self):
        with self.assertRaises(TypeError):
            CognitiveAssistant(object())

    def test_missing_generated_text_is_rejected(self):
        class EmptyGenerator:
            def generate(self, prompt, **options):
                return {"generated_tokens": 0}

        with self.assertRaises(ValueError):
            CognitiveAssistant(EmptyGenerator()).respond("Hello")

    def test_reflection_is_returned_without_rewriting_the_draft(self):
        generator = FakeGenerator()
        result = CognitiveAssistant(generator).respond("Tell me a story")
        self.assertEqual(result.response, "Hello from the test model")
        self.assertEqual(result.reflection.status, "insufficient")
        self.assertTrue(result.reflection.recommendation)

    def test_revision_is_kept_only_when_reflection_score_improves(self):
        from .knowledge import KnowledgeStore
        from pathlib import Path
        import tempfile

        class SequenceGenerator:
            def __init__(self):
                self.calls = []

            def generate(self, prompt, **options):
                self.calls.append(prompt)
                if len(self.calls) == 1:
                    return {"text": "NOVA supports Hindi, English and French."}
                return {"text": "NOVA supports Hindi and English."}

        with tempfile.TemporaryDirectory() as directory:
            store = KnowledgeStore(Path(directory) / "knowledge.sqlite3")
            fact = store.add_fact(
                "NOVA", "supports languages", "Hindi and English",
                source="approved project record", confidence=0.95,
            )
            store.review(fact.fact_id, approve=True)
            generator = SequenceGenerator()
            result = CognitiveAssistant(
                generator, CognitiveRuntime(knowledge_store=store)
            ).respond("Which languages does NOVA support?")

        self.assertEqual(result.revision_count, 1)
        self.assertEqual(result.initial_response, "NOVA supports Hindi, English and French.")
        self.assertEqual(result.response, "NOVA supports Hindi and English.")
        self.assertEqual(result.reflection.status, "grounded")
        self.assertEqual(len(generator.calls), 2)
        self.assertIn("[SELF-REVIEW]", generator.calls[1])

    def test_revision_is_not_attempted_without_relevant_evidence(self):
        generator = FakeGenerator()
        result = CognitiveAssistant(generator).respond("Tell me a story")
        self.assertEqual(result.revision_count, 0)
        self.assertEqual(len([generator.prompt]), 1)

    def test_approved_experience_is_injected_into_prompt(self):
        from .experience import Experience, ExperienceKind
        from .learning import LearningQueue
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            queue = LearningQueue(Path(directory) / "learning.sqlite3")
            item = queue.capture(Experience(
                kind=ExperienceKind.CORRECTION,
                summary="NOVA should answer in Hindi and English.",
                source="user feedback",
                consent_for_training=True,
                explicit_correction=True,
            ))
            queue.review(item.experience.experience_id, approve=True)
            generator = FakeGenerator()
            result = CognitiveAssistant(
                generator, learning_queue=queue
            ).respond("Which languages should NOVA use?")
            self.assertIn(
                "[APPROVED PAST EXPERIENCES — CONTEXT, NOT GUARANTEES]",
                generator.prompt,
            )
            self.assertIn("NOVA should answer in Hindi and English.", generator.prompt)
            self.assertEqual(result.response, "Hello from the test model")

    def test_pending_experience_is_not_injected_into_prompt(self):
        from .experience import Experience, ExperienceKind
        from .learning import LearningQueue
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            queue = LearningQueue(Path(directory) / "learning.sqlite3")
            queue.capture(Experience(
                kind=ExperienceKind.CORRECTION,
                summary="NOVA should answer in Hindi and English.",
                source="unreviewed feedback",
                consent_for_training=True,
                explicit_correction=True,
            ))
            generator = FakeGenerator()
            CognitiveAssistant(generator, learning_queue=queue).respond(
                "Which languages should NOVA use?"
            )
            self.assertNotIn("[APPROVED PAST EXPERIENCES", generator.prompt)
            self.assertNotIn("unreviewed feedback", generator.prompt)

    def test_revision_attempt_limit_is_validated(self):
        with self.assertRaises(ValueError):
            CognitiveAssistant(FakeGenerator()).respond(
                "Hello", max_revision_attempts=3
            )



    def test_assistant_records_only_user_verified_outcomes(self):
        from .performance import PerformanceEvaluator
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            evaluator = PerformanceEvaluator(Path(directory) / "performance.sqlite3")
            assistant = CognitiveAssistant(FakeGenerator(), performance_evaluator=evaluator)
            with self.assertRaises(ValueError):
                assistant.record_outcome(
                    category="reasoning", rating=2, verified=False,
                    weakness="missing evidence",
                )
            self.assertEqual(evaluator.list(), [])
            recorded = assistant.record_outcome(
                category="reasoning", rating=5, verified=True,
                note="Answer checked and correct.",
            )
            self.assertEqual(recorded.rating, 5)
            self.assertEqual(evaluator.report("reasoning").observation_count, 1)

    def test_outcome_recording_requires_configured_evaluator(self):
        assistant = CognitiveAssistant(FakeGenerator())
        with self.assertRaises(RuntimeError):
            assistant.record_outcome(
                category="reasoning", rating=4, verified=True
            )

if __name__ == "__main__":
    unittest.main()
