"""Tests for NOVA's deterministic cognitive scaffolding."""
import unittest

from .context import ContextMessage, assemble_context
from .intent import Intent, classify_intent
from .planner import create_plan
from .runtime import CognitiveRuntime


class ContextAssemblyTests(unittest.TestCase):
    def test_current_request_is_preserved_and_budget_respected(self):
        context = assemble_context(
            "solar project next step",
            history=[ContextMessage("user", "old discussion " * 20)],
            memories=["solar target is five MW", "unrelated music preference"],
            max_characters=90,
        )
        self.assertEqual(context.messages[-1].source, "current_request")
        self.assertTrue(any(item.source == "supplied_memory" for item in context.messages))
        self.assertLessEqual(context.used_characters, 90)

    def test_current_request_too_large_is_rejected(self):
        with self.assertRaises(ValueError):
            assemble_context("long request", max_characters=2)

    def test_invalid_history_type_is_rejected(self):
        with self.assertRaises(TypeError):
            assemble_context("hello", history=["not a message"])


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

    def test_runtime_does_not_claim_to_execute_actions(self):
        result = CognitiveRuntime().process("Delete this file")
        self.assertTrue(result.plan.requires_user_confirmation)
        self.assertIn("wait", result.plan.steps[-1].casefold())


if __name__ == "__main__":
    unittest.main()
