"""Isolated teacher/student study cycle for NOVA's original brain.

Gemini access is opt-in at runtime and never reuses production credentials.
Teacher-produced examples remain pending; this module never approves data,
trains weights, promotes checkpoints, or accesses production.
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from .inference_v2 import V2InferenceEngine


class Teacher(Protocol):
    def ask(self, prompt: str) -> str: ...


class GeminiTeacher:
    """Minimal Gemini REST client; constructed only after explicit CLI opt-in."""

    def __init__(self, api_key: str, model: str, timeout: int = 45) -> None:
        if not api_key or not model:
            raise ValueError("Gemini API key and model are required")
        self.api_key, self.model, self.timeout = api_key, model, timeout

    def ask(self, prompt: str) -> str:
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            + self.model + ":generateContent?key=" + self.api_key
        )
        body = json.dumps({
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1200},
        }).encode("utf-8")
        request = urllib.request.Request(
            url, data=body, headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError("isolated teacher request failed") from exc
        try:
            return payload["candidates"][0]["content"]["parts"][0]["text"].strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("teacher returned an unexpected response") from exc


def _json_object(text: str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    value = json.loads(cleaned)
    if not isinstance(value, dict):
        raise ValueError("teacher response must be a JSON object")
    return value


def run_cycle(
    *, checkpoint: str | Path, materials_path: str | Path, output_path: str | Path,
    teacher: Teacher, device: str = "cpu", max_materials: int = 3,
    max_retries: int = 1,
) -> dict:
    """Quiz the V2 student, critique its answer, and run a bounded revision attempt."""
    if not 1 <= max_materials <= 20:
        raise ValueError("max_materials must be between 1 and 20")
    if not 0 <= max_retries <= 2:
        raise ValueError("max_retries must be between 0 and 2")
    engine = V2InferenceEngine(checkpoint, device=device)
    materials = []
    for line_no, line in enumerate(Path(materials_path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        required = ("material_id", "title", "text", "source_url", "license", "language")
        if not isinstance(row, dict) or row.get("approved_for_study") is not True:
            continue
        if any(not row.get(key) for key in required):
            continue
        if row["language"] not in {"en", "hi", "mixed"} or not str(row["source_url"]).startswith("https://"):
            continue
        if row["license"] not in {"Public Domain", "CC0-1.0", "CC-BY-4.0", "CC-BY-SA-4.0"}:
            continue
        materials.append(row)
        if len(materials) >= max_materials:
            break

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for material in materials:
        quiz = _json_object(teacher.ask(
            "You are a rigorous Hindi-English tutor. Use ONLY the source passage below. "
            "Create one challenging but answerable question. Return JSON with keys "
            "question and reference_answer. Do not add unsupported facts.\n"
            f"Title: {material['title']}\nPassage: {material['text'][:5000]}"
        ))
        question, reference = quiz.get("question"), quiz.get("reference_answer")
        if not isinstance(question, str) or not question.strip() or not isinstance(reference, str) or not reference.strip():
            raise ValueError("teacher quiz must include non-empty question and reference_answer")
        student = engine.generate(question, max_new_tokens=160, temperature=0.65)["text"].strip()

        def evaluate(answer: str) -> dict:
            result = _json_object(teacher.ask(
                "Evaluate this student's answer against the source and reference answer. "
                "Return JSON with integer score from 0 to 100, feedback, and key_missing. "
                "Do not reward unsupported claims.\\n"
                f"Source: {material['text'][:5000]}\\nQuestion: {question}\\n"
                f"Reference answer: {reference}\\nStudent answer: {answer}"
            ))
            score_value = result.get("score")
            if not isinstance(score_value, int) or isinstance(score_value, bool) or not 0 <= score_value <= 100:
                raise ValueError("teacher score must be an integer from 0 to 100")
            if not isinstance(result.get("feedback"), str):
                raise ValueError("teacher feedback must be text")
            return result

        initial_critique = evaluate(student)
        attempts = [{"answer": student, "evaluation": initial_critique}]
        current_answer, current_critique = student, initial_critique
        for _ in range(max_retries):
            revision_prompt = (
                "Revise your previous answer using the tutor feedback. Use only the source. "
                "Correct missing concepts and avoid unsupported claims.\\n"
                f"Source: {material['text'][:5000]}\\nQuestion: {question}\\n"
                f"Previous answer: {current_answer}\\n"
                f"Tutor feedback: {current_critique['feedback']}\\n"
                f"Missing concepts: {current_critique.get('key_missing', [])}"
            )
            revised = engine.generate(revision_prompt, max_new_tokens=160, temperature=0.45)["text"].strip()
            if not revised or revised == current_answer:
                break
            revised_critique = evaluate(revised)
            attempts.append({"answer": revised, "evaluation": revised_critique})
            current_answer, current_critique = revised, revised_critique

        records.append({
            "record_id": f"teacher-cycle:{material['material_id']}",
            "prompt": question,
            "response": reference,
            "student_response": student,
            "revision_response": current_answer if len(attempts) > 1 else None,
            "attempts": attempts,
            "initial_score": initial_critique["score"],
            "final_score": current_critique["score"],
            "score_change": current_critique["score"] - initial_critique["score"],
            "teacher_evaluation": current_critique,
            "training_stage": "instruction",
            "split": "train",
            "approved_for_training": False,
            "review_status": "pending_owner_review",
            "source": {
                "material_id": material["material_id"],
                "source_url": material["source_url"],
                "license": material["license"],
                "language": material["language"],
            },
        })
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "teacher": "gemini_opt_in",
        "student_checkpoint": Path(checkpoint).name,
        "records": records,
        "summary": {
            "materials_processed": len(records),
            "mean_teacher_score": round(sum(r["final_score"] for r in records) / len(records), 2) if records else None,
            "mean_score_change": round(sum(r["score_change"] for r in records) / len(records), 2) if records else None,
            "revision_attempts": sum(max(0, len(r["attempts"]) - 1) for r in records),
            "training_started": False,
            "owner_review_required": True,
            "model_promoted": False,
            "production_changed": False,
        },
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload["summary"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one isolated NOVA teacher/student study cycle")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--materials", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-materials", type=int, default=3)
    parser.add_argument("--enable-gemini-teacher", action="store_true",
                        help="explicitly enable external Gemini tutor requests")
    args = parser.parse_args()
    if not args.enable_gemini_teacher:
        parser.error("Gemini is disabled by default; pass --enable-gemini-teacher to opt in")
    key = os.environ.get("NOVA_ORIGINAL_BRAIN_GEMINI_API_KEY")
    model = os.environ.get("NOVA_ORIGINAL_BRAIN_GEMINI_MODEL")
    if not key or not model:
        parser.error("set isolated NOVA_ORIGINAL_BRAIN_GEMINI_API_KEY and NOVA_ORIGINAL_BRAIN_GEMINI_MODEL")
    teacher = GeminiTeacher(key, model)
    print(json.dumps(run_cycle(
        checkpoint=args.checkpoint, materials_path=args.materials,
        output_path=args.output, teacher=teacher, device=args.device,
        max_materials=args.max_materials,
    ), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
