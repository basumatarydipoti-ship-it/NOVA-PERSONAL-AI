"""Connect NOVA's cognitive runtime to her checkpoint-backed language model.

The response pipeline includes an evidence-bounded reflection pass. Reflection
reports grounding concerns; it does not silently rewrite or suppress a generated
answer, because lexical overlap is not semantic verification.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Protocol

from .context import ContextMessage
from .reflection import ReflectionResult, SelfReflection
from .runtime import CognitiveResult, CognitiveRuntime


class TextGenerator(Protocol):
    """Minimal interface required from a checkpoint-backed text generator."""

    def generate(self, prompt: str, **options: Any) -> dict[str, Any]: ...


@dataclass(frozen=True)
class AssistantResponse:
    cognitive: CognitiveResult
    prompt: str
    response: str
    generation: dict[str, Any]
    reflection: ReflectionResult


def format_cognitive_prompt(result: CognitiveResult) -> str:
    """Render context and cognitive signals while preserving the latest request."""
    sections = ["You are NOVA. Respond to the current request using the context below."]
    sections.append("\n[CONVERSATION AND RETRIEVED CONTEXT]")
    current_request = ""
    for message in result.context.messages:
        if message.source == "current_request":
            current_request = message.content
            continue
        role = message.role.upper()
        sections.append(f"{role} ({message.source}): {message.content}")
    sections.append(f"\n[INTENT]\n{result.intent.intent.value}")
    sections.append("\n[PROPOSED PLAN]")
    sections.extend(f"{index}. {step}" for index, step in enumerate(result.plan.steps, 1))
    if result.reasoning is not None:
        sections.append(
            "\n[EVIDENCE STATUS]\n"
            f"{result.reasoning.status}: {result.reasoning.explanation}"
        )
        if result.reasoning.suggested_next_step:
            sections.append(f"Suggested next step: {result.reasoning.suggested_next_step}")
        for ranked in result.reasoning.evidence:
            item = ranked.evidence
            sections.append(
                f"Evidence ({item.source}; confidence={item.confidence:.2f}): {item.content}"
            )
    sections.append("\n[CURRENT REQUEST]")
    sections.append(current_request)
    sections.append("\n[RESPONSE]\n")
    return "\n".join(sections)


class CognitiveAssistant:
    """Prepare context, generate a draft, then assess its evidence grounding."""

    def __init__(
        self,
        generator: TextGenerator,
        runtime: CognitiveRuntime | None = None,
        reflection: SelfReflection | None = None,
    ) -> None:
        if not callable(getattr(generator, "generate", None)):
            raise TypeError("generator must provide generate()")
        self.generator = generator
        self.runtime = runtime or CognitiveRuntime()
        self.reflection = reflection or SelfReflection()

    def respond(
        self,
        user_message: str,
        *,
        history: Iterable[ContextMessage] = (),
        memories: Iterable[str] = (),
        max_new_tokens: int = 80,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.95,
        repetition_penalty: float = 1.05,
    ) -> AssistantResponse:
        cognitive = self.runtime.process(
            user_message,
            history=history,
            memories=memories,
        )
        prompt = format_cognitive_prompt(cognitive)
        generation = self.generator.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )
        response = generation.get("text")
        if not isinstance(response, str) or not response.strip():
            raise ValueError("generator response must contain non-empty text")
        if cognitive.reasoning is None:
            raise RuntimeError("cognitive runtime did not produce a reasoning assessment")
        reflection = self.reflection.evaluate(response, cognitive.reasoning)
        return AssistantResponse(cognitive, prompt, response, generation, reflection)


__all__ = [
    "AssistantResponse",
    "CognitiveAssistant",
    "TextGenerator",
    "format_cognitive_prompt",
]
