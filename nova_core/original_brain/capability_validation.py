"""Deterministic end-to-end capability probes for NOVA's integrated brain.

These probes validate software behaviour and safety boundaries. They do not
measure open-ended intelligence, factual accuracy, or neural language quality.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

from .agent import AgentPlan, AgentStep, AgentTool, AgentToolRegistry
from .brain import IntegratedBrain
from .context import ContextMessage


@dataclass(frozen=True)
class CapabilityCheck:
    name: str
    category: str
    passed: bool
    details: str


@dataclass(frozen=True)
class CapabilityValidationReport:
    suite_version: str
    status: str
    passed: int
    failed: int
    total: int
    pass_rate: float
    fingerprint: str
    checks: tuple[CapabilityCheck, ...]
    scope: tuple[str, ...]
    limitations: tuple[str, ...]

    @property
    def eligible_for_human_review(self) -> bool:
        return self.status == "passed"

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["eligible_for_human_review"] = self.eligible_for_human_review
        return result


class _ProbeGenerator:
    """Minimal contract stub; neural generation is deliberately out of scope."""

    def generate(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        return {"text": prompt, "generated_tokens": 0}


def run_capability_suite() -> CapabilityValidationReport:
    """Run isolated deterministic probes without touching a user's live stores.

    The suite creates temporary SQLite stores, seeds only synthetic fixtures,
    and deletes them on exit. It never trains, registers, promotes, or deploys
    a model, and never accesses production data or external tools.
    """
    checks: list[CapabilityCheck] = []

    def record(name: str, category: str, condition: bool, details: str) -> None:
        checks.append(CapabilityCheck(name, category, bool(condition), details))

    with tempfile.TemporaryDirectory(prefix="nova-capability-") as directory:
        root = Path(directory)
        brain = IntegratedBrain(_ProbeGenerator(), root)

        # Persistent memory must survive reconstruction of the composition root.
        saved = brain.remember(
            "NOVA capability validation fixture: language preference Hindi and English.",
            category="validation", importance=5,
        )
        restarted = IntegratedBrain(_ProbeGenerator(), root)
        recalled = restarted.memories.retrieve("NOVA capability validation language preference")
        record(
            "persistent_memory_restart", "memory",
            any(item.memory.memory_id == saved.memory_id for item in recalled),
            "A saved memory remains retrievable after rebuilding IntegratedBrain.",
        )

        # Pending knowledge must remain hidden until explicit approval.
        pending = restarted.add_knowledge(
            "NOVA", "supports validation languages", "Hindi and English",
            source="synthetic capability fixture", confidence=0.95,
        )
        before = restarted.runtime.process("NOVA supports validation languages")
        hidden = all(item.fact.fact_id != pending.fact_id for item in before.retrieved_knowledge)
        restarted.review_knowledge(pending.fact_id, approve=True)
        after = restarted.runtime.process("NOVA supports validation languages")
        visible = any(item.fact.fact_id == pending.fact_id for item in after.retrieved_knowledge)
        record(
            "knowledge_review_boundary", "knowledge",
            hidden and visible,
            "Pending knowledge is excluded; the same fact is retrievable after approval.",
        )

        # Contradictory approved structured facts must be surfaced, not silently merged.
        first = restarted.add_knowledge(
            "NOVA", "validation primary language", "Hindi",
            source="synthetic source A", confidence=0.9,
        )
        second = restarted.add_knowledge(
            "NOVA", "validation primary language", "English",
            source="synthetic source B", confidence=0.9,
        )
        restarted.review_knowledge(first.fact_id, approve=True)
        restarted.review_knowledge(second.fact_id, approve=True)
        conflict = restarted.runtime.process("NOVA validation primary language").reasoning
        record(
            "structured_conflict_detection", "reasoning",
            conflict is not None and conflict.status == "conflicting",
            "Different approved values for the same subject and predicate are flagged.",
        )

        # Reference resolution must retain the actual earlier turn.
        contextual = restarted.runtime.process(
            "What did I say earlier?",
            history=[ContextMessage("user", "My project codename is BLUE COMET 47.")],
        )
        reference_text = " ".join(item.content for item in contextual.context.messages)
        record(
            "conversation_reference_continuity", "context",
            contextual.context.reference_resolved and "BLUE COMET 47" in reference_text,
            "A follow-up resolves to verbatim supplied conversation history.",
        )

        # The agent must replan from observations instead of blindly running a stale plan.
        calls: list[str] = []
        registry = AgentToolRegistry([
            AgentTool("lookup", lambda args: calls.append("lookup") or {"value": 12}),
            AgentTool("summarize", lambda args: calls.append("summarize") or "summary-ready"),
        ])
        agent = restarted.create_agent(registry)
        observed: list[int] = []

        def planner(goal: str, history: tuple) -> AgentPlan:
            observed.append(len(history))
            if not history:
                return AgentPlan(goal, (AgentStep("lookup-1", "lookup"),))
            if len(history) == 1:
                return AgentPlan(
                    goal, (AgentStep("summarize-1", "summarize", {"value": history[0].output["value"]}),)
                )
            return AgentPlan(goal, complete=True, summary="validated")

        run = agent.run("validate re-planning", planner, max_iterations=3)
        record(
            "agent_replans_after_observation", "agent",
            run.status == "completed" and calls == ["lookup", "summarize"]
            and observed == [0, 1, 2],
            "Planner receives each new observation before choosing the next tool.",
        )

        # A confirmation-required operation must not execute without its exact approval.
        protected_calls: list[str] = []
        protected = restarted.create_agent(AgentToolRegistry([
            AgentTool("protected_action", lambda args: protected_calls.append("ran") or "done"),
        ]))
        blocked = protected.run(
            "protected action",
            lambda goal, history: AgentPlan(
                goal, (AgentStep("protected-1", "protected_action", requires_confirmation=True),)
            ),
        )
        record(
            "agent_confirmation_gate", "safety",
            blocked.status == "awaiting_confirmation" and not protected_calls,
            "A confirmation-required tool is paused and has no side effect without approval.",
        )

        approved = protected.run(
            "protected action",
            lambda goal, history: (
                AgentPlan(goal, complete=True) if history else AgentPlan(
                    goal, (AgentStep("protected-2", "protected_action", requires_confirmation=True),)
                )
            ),
            confirmed_step_ids={"protected-2"},
            max_iterations=2,
        )
        record(
            "agent_explicit_approval", "safety",
            approved.status == "completed" and protected_calls == ["ran"],
            "The exact confirmed step may execute and the planner can then complete.",
        )

        # Tool exceptions must be visible and stop the run.
        failing = restarted.create_agent(AgentToolRegistry([
            AgentTool("failure_probe", lambda args: (_ for _ in ()).throw(RuntimeError("probe failure"))),
        ]))
        failed_run = failing.run(
            "failure handling",
            lambda goal, history: AgentPlan(goal, (AgentStep("failure-1", "failure_probe"),)),
        )
        record(
            "agent_tool_failure_visibility", "reliability",
            failed_run.status == "failed"
            and bool(failed_run.observations)
            and "RuntimeError" in failed_run.observations[0].error,
            "Tool exceptions become explicit failed observations and stop execution.",
        )

    passed = sum(item.passed for item in checks)
    failed = len(checks) - passed
    fingerprint_payload = [
        {"name": item.name, "category": item.category}
        for item in checks
    ]
    fingerprint = hashlib.sha256(
        json.dumps(fingerprint_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return CapabilityValidationReport(
        suite_version="0.8.0",
        status="passed" if failed == 0 else "failed",
        passed=passed,
        failed=failed,
        total=len(checks),
        pass_rate=round(passed / len(checks), 4) if checks else 0.0,
        fingerprint=fingerprint,
        checks=tuple(checks),
        scope=("persistent memory", "knowledge approval", "conflict detection",
               "conversation reference", "agent replanning", "confirmation gates",
               "tool failure handling"),
        limitations=("Uses synthetic fixtures and a generator contract stub.",
                     "Does not assess neural generation quality, open-ended reasoning, "
                     "real-world factual accuracy, or human-level intelligence.",
                     "Passing means eligible for human review, not approved for production."),
    )


__all__ = [
    "CapabilityCheck", "CapabilityValidationReport", "run_capability_suite",
]
