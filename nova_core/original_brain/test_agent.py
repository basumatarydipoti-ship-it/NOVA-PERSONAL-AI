"""Tests for NOVA's bounded independent goal-directed agent loop."""
import unittest

from .agent import (
    AgentPlan, AgentStep, AgentTool, AgentToolRegistry, GoalDirectedAgent,
)


class GoalDirectedAgentTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.registry = AgentToolRegistry([
            AgentTool("lookup", lambda args: self.calls.append(("lookup", args)) or {"value": 7}),
            AgentTool("summarize", lambda args: self.calls.append(("summarize", args)) or "done"),
        ])
        self.agent = GoalDirectedAgent(self.registry)

    def test_replans_after_each_observation_and_completes(self):
        def planner(goal, observations):
            if not observations:
                return AgentPlan(goal, (AgentStep("s1", "lookup", {"query": "x"}),))
            if len(observations) == 1:
                self.assertEqual(observations[0].output, {"value": 7})
                return AgentPlan(goal, (AgentStep("s2", "summarize", {"value": 7}),))
            return AgentPlan(goal, complete=True, summary="research complete")
        result = self.agent.run("research x", planner, max_iterations=3)
        self.assertEqual(result.status, "completed")
        self.assertEqual([item[0] for item in self.calls], ["lookup", "summarize"])

    def test_planner_can_declare_completion(self):
        result = self.agent.run("finish", lambda goal, obs: AgentPlan(goal, complete=True, summary="finished"))
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.summary, "finished")

    def test_confirmation_gate_prevents_side_effect(self):
        result = self.agent.run(
            "publish", lambda goal, obs: AgentPlan(
                goal, (AgentStep("publish-1", "lookup", requires_confirmation=True),)
            ),
        )
        self.assertEqual(result.status, "awaiting_confirmation")
        self.assertEqual(result.pending_step.step_id, "publish-1")
        self.assertEqual(self.calls, [])

    def test_explicit_confirmation_allows_tool(self):
        result = self.agent.run(
            "lookup", lambda goal, obs: (
                AgentPlan(goal, complete=True) if obs
                else AgentPlan(goal, (AgentStep("lookup-1", "lookup", requires_confirmation=True),))
            ),
            confirmed_step_ids={"lookup-1"},
            max_iterations=2,
        )
        self.assertEqual(result.status, "completed")
        self.assertEqual(len(self.calls), 1)

    def test_unknown_tool_fails_closed(self):
        result = self.agent.run(
            "unknown", lambda goal, obs: AgentPlan(goal, (AgentStep("x", "not-allowed"),))
        )
        self.assertEqual(result.status, "failed")
        self.assertIn("not registered", result.summary)

    def test_tool_exception_is_recorded(self):
        registry = AgentToolRegistry([AgentTool("bad", lambda args: 1 / 0)])
        result = GoalDirectedAgent(registry).run(
            "fail", lambda goal, obs: AgentPlan(goal, (AgentStep("bad-1", "bad"),))
        )
        self.assertEqual(result.status, "failed")
        self.assertIn("ZeroDivisionError", result.observations[0].error)

    def test_iteration_budget_is_enforced(self):
        result = self.agent.run(
            "repeat", lambda goal, obs: AgentPlan(
                goal, (AgentStep(f"step-{len(obs)}", "lookup"),)
            ),
            max_iterations=2,
        )
        self.assertEqual(result.status, "iteration_limit")
        self.assertEqual(result.iterations, 2)
        self.assertEqual(len(self.calls), 2)

    def test_repeated_step_is_not_executed_twice(self):
        result = self.agent.run(
            "repeat", lambda goal, obs: AgentPlan(goal, (AgentStep("same", "lookup"),)),
            max_iterations=3,
        )
        self.assertEqual(result.status, "blocked")
        self.assertEqual(len(self.calls), 1)

    def test_duplicate_tool_registration_rejected(self):
        with self.assertRaises(ValueError):
            self.registry.register(AgentTool("lookup", lambda args: None))

    def test_invalid_limits_and_plan_rejected(self):
        with self.assertRaises(ValueError):
            self.agent.run("x", lambda goal, obs: AgentPlan(goal), max_iterations=0)
        with self.assertRaises(ValueError):
            AgentPlan("x", (AgentStep("a", "lookup"), AgentStep("a", "lookup")))

    def test_planner_cannot_change_goal(self):
        with self.assertRaises(ValueError):
            self.agent.run("original", lambda goal, obs: AgentPlan("different"))


if __name__ == "__main__":
    unittest.main()
