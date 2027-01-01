"""Small deterministic task planner; it proposes steps but executes nothing."""
from __future__ import annotations

from dataclasses import dataclass

from .intent import Intent, IntentResult


@dataclass(frozen=True)
class CognitivePlan:
    intent: Intent
    steps: tuple[str, ...]
    needs_clarification: bool
    clarification: str | None
    requires_user_confirmation: bool
    explanation: str


def create_plan(intent_result: IntentResult, user_message: str) -> CognitivePlan:
    """Turn a routed request into an inspectable, non-executing plan."""
    if not user_message.strip():
        raise ValueError("user_message must not be empty")

    intent = intent_result.intent
    if intent is Intent.TROUBLESHOOT:
        steps = ("Identify the expected and actual behaviour.", "Collect the exact error and relevant environment details.", "Trace the smallest likely cause.", "Propose a minimal fix and a verification test.")
    elif intent is Intent.PLAN:
        steps = ("Extract the desired outcome and constraints.", "Break the outcome into ordered milestones.", "Identify dependencies, risks and unknowns.", "Return the next practical step.")
    elif intent is Intent.CREATE:
        steps = ("Identify the requested deliverable and format.", "Extract required content and constraints.", "Produce a first complete version.", "Check it against the request.")
    elif intent is Intent.ACTION:
        steps = ("Identify the requested external action and target.", "Check required details and permissions.", "Present the exact proposed action.", "Wait for explicit confirmation before any consequential execution.")
    elif intent is Intent.QUESTION:
        steps = ("Identify the exact question.", "Use only relevant supplied context and reliable knowledge.", "Separate established facts from uncertainty.", "Answer directly and cite sources when applicable.")
    else:
        steps = ("Identify the user's likely goal from the message.", "Use supplied context without inventing missing facts.", "Respond directly or ask one focused clarification if essential.")
    needs_clarification = intent is Intent.ACTION and not any(
        marker in user_message.casefold() for marker in (" to ", " for ", "the ", "this ")
    )
    clarification = "What exact target should the action apply to?" if needs_clarification else None
    return CognitivePlan(
        intent=intent,
        steps=steps,
        needs_clarification=needs_clarification,
        clarification=clarification,
        requires_user_confirmation=intent is Intent.ACTION,
        explanation=f"Selected {intent.value} workflow using {intent_result.method}.",
    )
