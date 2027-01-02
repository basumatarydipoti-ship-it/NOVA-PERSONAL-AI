"""Deterministic virtual practice world for NOVA's isolated original brain.

The world creates reproducible tasks with independently computed answer keys.
It can grade candidate answers and export only verified reference lessons.
It does not call Gemini, execute model-generated code, alter checkpoints, or
promote/deploy anything. Neural training is a separate, explicit step.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


DOMAINS = ("math", "solar_engineering", "reasoning")
LANGUAGES = ("en", "hi")


@dataclass(frozen=True)
class WorldTask:
    task_id: str
    domain: str
    language: str
    level: int
    prompt: str
    expected_answer: str
    explanation: str
    grading_mode: str = "exact_normalized"


def _task_id(seed: int, domain: str, index: int, language: str) -> str:
    raw = f"nova-world-v1:{seed}:{domain}:{index}:{language}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def _render(language: str, en: str, hi: str) -> str:
    return en if language == "en" else hi


def make_task(domain: str, *, seed: int, index: int, language: str = "en",
              level: int = 1) -> WorldTask:
    """Create one deterministic task; answer key is calculated, never guessed."""
    if domain not in DOMAINS:
        raise ValueError(f"unsupported domain: {domain}")
    if language not in LANGUAGES:
        raise ValueError(f"unsupported language: {language}")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    if not isinstance(index, int) or isinstance(index, bool) or index < 0:
        raise ValueError("index must be a non-negative integer")
    if not isinstance(level, int) or isinstance(level, bool) or not 1 <= level <= 5:
        raise ValueError("level must be between 1 and 5")

    rng = random.Random(f"{seed}:{domain}:{index}:{language}:{level}")
    if domain == "math":
        a, b = rng.randint(2, 12 * level), rng.randint(2, 12 * level)
        operation = index % 3
        if operation == 0:
            answer, symbol = a + b, "+"
        elif operation == 1:
            a, b = max(a, b), min(a, b)
            answer, symbol = a - b, "-"
        else:
            answer, symbol = a * b, "×"
        prompt = _render(language,
            f"Problem {index + 1}: solve and show the steps: {a} {symbol} {b} = ?",
            f"प्रश्न {index + 1}: हल कीजिए और चरण दिखाइए: {a} {symbol} {b} = ?")
        explanation = f"{a} {symbol} {b} = {answer}. Verify the arithmetic independently."
    elif domain == "solar_engineering":
        kw = rng.randint(10, 100 * level)
        hours = rng.randint(3, 7)
        days = rng.randint(1, 30)
        # Simplified ideal energy exercise; explicitly excludes real-world losses.
        answer = kw * hours * days
        prompt = _render(language,
            f"Scenario {index + 1}: a {kw} kW solar system produces at an assumed full-power equivalent of {hours} hours/day for {days} days. Calculate ideal energy in kWh. Ignore losses for this exercise.",
            f"परिदृश्य {index + 1}: {kw} kW का सौर सिस्टम इस अभ्यास में प्रतिदिन {hours} घंटे के बराबर पूरी शक्ति पर {days} दिन चलता है। आदर्श ऊर्जा kWh में निकालें। इस अभ्यास में हानियाँ न मानें।")
        explanation = (f"Ideal energy = power × equivalent full-power hours/day × days "
                       f"= {kw} × {hours} × {days} = {answer} kWh. "
                       "This is a simplified exercise, not a real production forecast.")
    else:
        correct = rng.choice(("evidence", "assumption", "uncertainty"))
        choices = {
            "evidence": ("A measured inverter log", "A confident sales promise", "A guess"),
            "assumption": ("A value treated as true without verification", "A verified meter reading", "A signed test result"),
            "uncertainty": ("A fact already proven", "A missing detail that could change the conclusion", "A guaranteed outcome"),
        }
        labels = ("A", "B", "C")
        correct_index = {"evidence": 0, "assumption": 0, "uncertainty": 1}[correct]
        prompt = _render(language,
            f"Case {index + 1}: choose the best definition of {correct}: " + "; ".join(f"{labels[i]}) {v}" for i, v in enumerate(choices[correct])),
            f"मामला {index + 1}: {correct} की सबसे सही परिभाषा चुनें: " + "; ".join(f"{labels[i]}) {v}" for i, v in enumerate(choices[correct])))
        answer = labels[correct_index]
        explanation = f"The correct choice is {answer}: {choices[correct][correct_index]}."
    return WorldTask(_task_id(seed, domain, index, language), domain, language,
                     level, prompt, str(answer), explanation)


def build_world(*, seed: int = 20270102, tasks_per_cell: int = 20,
                level: int = 1) -> list[WorldTask]:
    """Build balanced deterministic tasks across domains and both languages."""
    if not isinstance(tasks_per_cell, int) or isinstance(tasks_per_cell, bool) or not 1 <= tasks_per_cell <= 10000:
        raise ValueError("tasks_per_cell must be between 1 and 10000")
    tasks = []
    for domain in DOMAINS:
        for language in LANGUAGES:
            for index in range(tasks_per_cell):
                tasks.append(make_task(domain, seed=seed, index=index,
                                       language=language, level=level))
    return tasks


def normalize_answer(answer: str) -> str:
    if not isinstance(answer, str):
        raise ValueError("answer must be text")
    return " ".join(answer.strip().casefold().replace(",", "").split())


def grade_answer(task: WorldTask, answer: str) -> dict[str, Any]:
    predicted = normalize_answer(answer)
    expected = normalize_answer(task.expected_answer)
    passed = predicted == expected
    return {
        "task_id": task.task_id, "domain": task.domain, "language": task.language,
        "passed": passed, "predicted": answer.strip(), "expected": task.expected_answer,
        "feedback": task.explanation if not passed else "Correct. " + task.explanation,
        "training_eligible": passed,
    }


def export_reference_lessons(tasks: list[WorldTask], path: str | Path) -> dict:
    """Export deterministic reference pairs with provenance; no owner approval implied."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for task in tasks:
        rows.append({
            "id": task.task_id,
            "domain": task.domain,
            "language": task.language,
            "stage": "virtual_world_reference",
            "prompt": task.prompt,
            "response": task.expected_answer + "\n" + task.explanation,
            "source": "NOVA deterministic virtual world v1",
            "approved_for_training": False,
            "approved_for_evaluation": False,
            "owner_review_required": True,
        })
    with target.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    return {"records": len(rows), "sha256": digest, "path": str(target),
            "approved_for_training": False, "checkpoint_changed": False,
            "production_changed": False}


def world_report(tasks: list[WorldTask]) -> dict:
    counts = {domain: sum(t.domain == domain for t in tasks) for domain in DOMAINS}
    languages = {lang: sum(t.language == lang for t in tasks) for lang in LANGUAGES}
    return {
        "world": "NOVA Virtual Practice World v1",
        "task_count": len(tasks), "domain_counts": counts,
        "language_counts": languages,
        "deterministic": True, "external_teacher_calls": 0,
        "model_training_performed": False, "model_promotion_performed": False,
        "production_changed": False,
        "limitations": [
            "Arithmetic and scenario answer keys are deterministic, but tasks are narrow.",
            "Correct answers are practice evidence, not proof of broad intelligence.",
            "Generated reference lessons require owner review before neural training.",
        ],
    }


__all__ = ["WorldTask", "make_task", "build_world", "grade_answer",
           "export_reference_lessons", "world_report"]
