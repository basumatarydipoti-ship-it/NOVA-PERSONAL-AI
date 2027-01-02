"""Bounded goal-directed agent loop for NOVA's independent brain.

A caller supplies a planner and an explicit tool registry. The runner replans
after every observation, enforces an iteration budget, and never invokes a
tool that requires confirmation unless its step ID was explicitly approved.
It does not grant tools ambient access to files, networks, or credentials.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping


@dataclass(frozen=True)
class AgentStep:
    step_id: str
    tool_name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    rationale: str = ""
    requires_confirmation: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.step_id, str) or not self.step_id.strip():
            raise ValueError("step_id must be a non-empty string")
        if not isinstance(self.tool_name, str) or not self.tool_name.strip():
            raise ValueError("tool_name must be a non-empty string")
        if not isinstance(self.arguments, Mapping):
            raise TypeError("arguments must be a mapping")
        if not isinstance(self.requires_confirmation, bool):
            raise TypeError("requires_confirmation must be a boolean")


@dataclass(frozen=True)
class AgentPlan:
    goal: str
    steps: tuple[AgentStep, ...] = ()
    complete: bool = False
    summary: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.goal, str) or not self.goal.strip():
            raise ValueError("goal must be a non-empty string")
        if not isinstance(self.complete, bool):
            raise TypeError("complete must be a boolean")
        ids = [step.step_id for step in self.steps]
        if len(ids) != len(set(ids)):
            raise ValueError("plan step IDs must be unique")


@dataclass(frozen=True)
class AgentObservation:
    step_id: str
    tool_name: str
    status: str
    output: Any = None
    error: str = ""


@dataclass(frozen=True)
class AgentRun:
    goal: str
    status: str
    observations: tuple[AgentObservation, ...]
    iterations: int
    pending_step: AgentStep | None = None
    summary: str = ""


@dataclass(frozen=True)
class AgentTool:
    name: str
    handler: Callable[[Mapping[str, Any]], Any]
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("tool name must be a non-empty string")
        if not callable(self.handler):
            raise TypeError("tool handler must be callable")


class AgentToolRegistry:
    """Explicit allowlist of capabilities available to one agent run."""

    def __init__(self, tools: tuple[AgentTool, ...] | list[AgentTool] = ()) -> None:
        self._tools: dict[str, AgentTool] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: AgentTool) -> None:
        if not isinstance(tool, AgentTool):
            raise TypeError("tool must be an AgentTool")
        if tool.name in self._tools:
            raise ValueError(f"tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> AgentTool | None:
        return self._tools.get(name)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._tools))


class GoalDirectedAgent:
    """Replan after each tool observation, with explicit limits and approvals.

    The planner receives the original goal and the immutable observation history.
    It must return an AgentPlan for that same goal. A plan with complete=True
    ends the run. At most one tool is executed per planning iteration, allowing
    the planner to adapt to the latest result rather than blindly running a
    stale multi-step plan.
    """

    def __init__(self, tools: AgentToolRegistry) -> None:
        if not isinstance(tools, AgentToolRegistry):
            raise TypeError("tools must be an AgentToolRegistry")
        self.tools = tools

    def run(
        self,
        goal: str,
        planner: Callable[[str, tuple[AgentObservation, ...]], AgentPlan],
        *,
        max_iterations: int = 8,
        confirmed_step_ids: frozenset[str] | set[str] = frozenset(),
    ) -> AgentRun:
        if not isinstance(goal, str) or not goal.strip():
            raise ValueError("goal must be a non-empty string")
        if not callable(planner):
            raise TypeError("planner must be callable")
        if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer")
        if not isinstance(confirmed_step_ids, (set, frozenset)):
            raise TypeError("confirmed_step_ids must be a set or frozenset")
        if any(not isinstance(item, str) or not item.strip() for item in confirmed_step_ids):
            raise ValueError("confirmed step IDs must be non-empty strings")

        observations: list[AgentObservation] = []
        attempted: set[str] = set()
        for iteration in range(1, max_iterations + 1):
            plan = planner(goal, tuple(observations))
            if not isinstance(plan, AgentPlan):
                raise TypeError("planner must return an AgentPlan")
            if plan.goal.strip() != goal.strip():
                raise ValueError("planner returned a plan for a different goal")
            if plan.complete:
                return AgentRun(goal, "completed", tuple(observations), iteration, summary=plan.summary)

            step = next((item for item in plan.steps if item.step_id not in attempted), None)
            if step is None:
                return AgentRun(
                    goal, "blocked", tuple(observations), iteration,
                    summary="Planner supplied no new executable step.",
                )
            attempted.add(step.step_id)

            if step.requires_confirmation and step.step_id not in confirmed_step_ids:
                return AgentRun(
                    goal, "awaiting_confirmation", tuple(observations), iteration,
                    pending_step=step,
                    summary="Explicit confirmation is required before this tool can run.",
                )

            tool = self.tools.get(step.tool_name)
            if tool is None:
                observation = AgentObservation(
                    step.step_id, step.tool_name, "failed",
                    error=f"Tool is not registered: {step.tool_name}",
                )
                observations.append(observation)
                return AgentRun(goal, "failed", tuple(observations), iteration, summary=observation.error)

            try:
                output = tool.handler(dict(step.arguments))
            except Exception as exc:
                observation = AgentObservation(
                    step.step_id, step.tool_name, "failed",
                    error=f"{type(exc).__name__}: {exc}",
                )
                observations.append(observation)
                return AgentRun(goal, "failed", tuple(observations), iteration, summary=observation.error)

            observations.append(AgentObservation(step.step_id, step.tool_name, "success", output=output))

        return AgentRun(
            goal, "iteration_limit", tuple(observations), max_iterations,
            summary="Iteration budget reached before the planner declared completion.",
        )


__all__ = [
    "AgentObservation", "AgentPlan", "AgentRun", "AgentStep", "AgentTool",
    "AgentToolRegistry", "GoalDirectedAgent",
]
