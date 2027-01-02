"""Deterministic objective graders for held-out tasks.

Never executes model-generated code. Coding tasks can be graded by supplying
fixed input/output cases and asking the model to predict outputs or trace logic.
"""
from __future__ import annotations

import math
import re
from typing import Any


_NUMBER = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


def extract_number(answer: str) -> float:
    if not isinstance(answer, str):
        raise ValueError("answer must be text")
    match = _NUMBER.search(answer.replace(",", ""))
    if not match:
        raise ValueError("answer contains no parseable number")
    value = float(match.group(0))
    if not math.isfinite(value):
        raise ValueError("answer number must be finite")
    return value


def grade_numeric(answer: str, expected: float, *, absolute_tolerance: float = 1e-6,
                  relative_tolerance: float = 1e-6) -> dict:
    if not isinstance(expected, (int, float)) or isinstance(expected, bool) or not math.isfinite(expected):
        raise ValueError("expected must be a finite number")
    for name, value in (("absolute_tolerance", absolute_tolerance),
                        ("relative_tolerance", relative_tolerance)):
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite non-negative number")
    predicted = extract_number(answer)
    passed = math.isclose(predicted, float(expected), rel_tol=relative_tolerance,
                          abs_tol=absolute_tolerance)
    return {"passed": passed, "predicted": predicted, "expected": float(expected),
            "absolute_error": abs(predicted - float(expected)),
            "absolute_tolerance": float(absolute_tolerance),
            "relative_tolerance": float(relative_tolerance)}


def grade_multiple_choice(answer: str, expected_option: str,
                          options: list[str]) -> dict:
    if not isinstance(answer, str) or not isinstance(expected_option, str):
        raise ValueError("answer and expected_option must be text")
    if not isinstance(options, list) or len(options) < 2 or any(
        not isinstance(option, str) or not option.strip() for option in options
    ):
        raise ValueError("options must contain at least two non-empty strings")
    labels = [chr(ord("A") + index) for index in range(len(options))]
    if len(labels) > 26:
        raise ValueError("at most 26 options are supported")
    expected = expected_option.strip().upper()
    if expected not in labels:
        raise ValueError("expected_option must be a valid option label")
    match = re.search(r"(?i)(?:^|\b)(?:option\s*)?([A-Z])(?:\b|$)", answer.strip())
    predicted = (match.group(1) or match.group(2)).upper() if match else None
    passed = predicted == expected
    return {"passed": passed, "predicted_option": predicted,
            "expected_option": expected, "option_count": len(options)}


def grade_io_cases(answer: str, cases: list[dict]) -> dict:
    """Grade predicted outputs, not source code; no generated code is executed."""
    if not isinstance(answer, str):
        raise ValueError("answer must be text")
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases must be a non-empty list")
    expected_outputs = []
    for index, case in enumerate(cases):
        if not isinstance(case, dict) or not isinstance(case.get("expected_output"), str):
            raise ValueError(f"case {index}: expected_output must be text")
        expected_outputs.append(case["expected_output"].strip())
    lines = [line.strip() for line in answer.splitlines() if line.strip()]
    # A simple explicit output format: one output per line, or JSON list.
    import json
    if answer.strip().startswith("["):
        try:
            values = json.loads(answer)
        except json.JSONDecodeError:
            values = None
        if isinstance(values, list) and all(isinstance(item, (str, int, float)) for item in values):
            lines = [str(item).strip() for item in values]
    matches = [index for index, expected in enumerate(expected_outputs)
               if index < len(lines) and lines[index] == expected]
    return {"passed": len(matches) == len(expected_outputs) and len(lines) == len(expected_outputs),
            "case_count": len(expected_outputs), "matched_cases": matches,
            "passed_cases": len(matches), "case_accuracy": len(matches) / len(expected_outputs),
            "execution_performed": False}


def grade_objective_row(row: dict, answer: str) -> dict:
    mode = row.get("grading_mode")
    if mode == "numeric_tolerance":
        result = grade_numeric(
            answer, row.get("expected_numeric"),
            absolute_tolerance=row.get("absolute_tolerance", 1e-6),
            relative_tolerance=row.get("relative_tolerance", 1e-6),
        )
    elif mode == "multiple_choice":
        result = grade_multiple_choice(answer, row.get("expected_option"), row.get("options"))
    elif mode == "io_cases":
        result = grade_io_cases(answer, row.get("test_cases"))
    else:
        raise ValueError("unsupported objective grading mode")
    result["grading_mode"] = mode
    return result


__all__ = ["extract_number", "grade_numeric", "grade_multiple_choice",
           "grade_io_cases", "grade_objective_row"]
