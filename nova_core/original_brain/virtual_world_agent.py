"""Adapter between NOVA's bounded agent loop and the toy solar simulator.

Only simulator-local tools are registered. This adapter cannot access plant hardware,
network services, credentials, files, or production systems.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .agent import AgentPlan, AgentStep, AgentTool, AgentToolRegistry, GoalDirectedAgent
from .virtual_world_environment import ACTIONS, SolarSiteEnvironment
from .virtual_world_q_learning import TabularSolarQLearner


@dataclass(frozen=True)
class SolarWorldAgentResult:
    status: str
    agent_summary: str
    actions: tuple[str, ...]
    total_reward: float
    report: dict[str, Any]


def build_solar_world_registry(environment: SolarSiteEnvironment) -> AgentToolRegistry:
    """Create a fresh allowlist containing only tools bound to this simulator."""
    if not isinstance(environment, SolarSiteEnvironment):
        raise TypeError("environment must be a SolarSiteEnvironment")

    def step_tool(arguments: dict[str, Any]) -> dict[str, Any]:
        action = arguments.get("action")
        if action not in ACTIONS:
            raise ValueError("action must be one of the simulator's supported actions")
        return environment.step(action)

    def observe_tool(arguments: dict[str, Any]) -> dict[str, Any]:
        if arguments:
            raise ValueError("observe accepts no arguments")
        return environment.observe()

    def report_tool(arguments: dict[str, Any]) -> dict[str, Any]:
        if arguments:
            raise ValueError("report accepts no arguments")
        return environment.report()

    return AgentToolRegistry([
        AgentTool("solar_world_observe", observe_tool,
                  "Read the public observation from the isolated toy simulator."),
        AgentTool("solar_world_step", step_tool,
                  "Apply one supported action to the isolated toy simulator."),
        AgentTool("solar_world_report", report_tool,
                  "Read the final report from the isolated toy simulator."),
    ])


def run_solar_world_episode(
    policy: TabularSolarQLearner, *, seed: int, difficulty: int = 2,
) -> SolarWorldAgentResult:
    """Run the learned policy through GoalDirectedAgent with simulator-only tools."""
    if not isinstance(policy, TabularSolarQLearner):
        raise TypeError("policy must be a TabularSolarQLearner")
    environment = SolarSiteEnvironment(seed=seed, difficulty=difficulty)
    registry = build_solar_world_registry(environment)
    agent = GoalDirectedAgent(registry)
    initial_observation = environment.observe()

    def planner(goal: str, history: tuple[Any, ...]) -> AgentPlan:
        if history:
            latest = history[-1]
            if latest.status != "success" or not isinstance(latest.output, dict):
                return AgentPlan(goal, complete=True, summary="Simulator tool failed.")
            output = latest.output
            observation = output.get("observation")
            if isinstance(observation, dict):
                current = observation
            elif output.get("ended") is True:
                current = output
            else:
                current = environment.observe()
        else:
            current = initial_observation

        if current.get("ended"):
            return AgentPlan(goal, complete=True, summary="Simulator episode ended.")
        action = policy.choose(current)
        return AgentPlan(
            goal=goal,
            steps=(AgentStep(
                step_id=f"solar-action-{len(history) + 1}",
                tool_name="solar_world_step",
                arguments={"action": action},
                rationale="Action selected by the learned policy from public simulator observation.",
            ),),
        )

    run = agent.run(
        "Complete one isolated simulated solar-site operations episode.",
        planner,
        max_iterations=5,
    )
    actions = tuple(
        item.output["action"] for item in run.observations
        if item.status == "success" and isinstance(item.output, dict)
        and "action" in item.output
    )
    total_reward = round(sum(
        float(item.output.get("reward", 0.0)) for item in run.observations
        if item.status == "success" and isinstance(item.output, dict)
    ), 5)
    return SolarWorldAgentResult(
        status=run.status,
        agent_summary=run.summary,
        actions=actions,
        total_reward=total_reward,
        report=environment.report(),
    )


__all__ = ["SolarWorldAgentResult", "build_solar_world_registry", "run_solar_world_episode"]
