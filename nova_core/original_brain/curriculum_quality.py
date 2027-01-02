"""Quality and split-integrity audit for approved NOVA curriculum JSONL.

The audit is deliberately conservative: it detects structural risks and obvious
unfinished prompts, but does not claim to judge factual correctness or teaching
quality. It never changes records or approves material for training.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

SPLITS = ("train", "validation", "eval")
LANGUAGES = ("en", "hi")


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records = []
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_no}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"record on line {line_no} must be an object")
            records.append(row)
    return records


def _normalise(value: str) -> str:
    return re.sub(r"\\s+", " ", value.casefold()).strip()


def audit_curriculum_records(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(records)
    findings: list[dict[str, str]] = []

    def add(severity: str, code: str, message: str) -> None:
        findings.append({"severity": severity, "code": code, "message": message})

    if not rows:
        add("error", "empty_dataset", "No curriculum records were supplied.")
        return {"passed": False, "record_count": 0, "findings": findings}

    approved = [r for r in rows if r.get("approved_for_training") is True]
    domains = sorted({r.get("domain") for r in approved if isinstance(r.get("domain"), str)})
    counts = Counter()
    split_matrix = {
        split: {f"{domain}/{language}": 0 for domain in domains for language in LANGUAGES}
        for split in SPLITS
    }
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    prompts: Counter[str] = Counter()
    responses: Counter[str] = Counter()

    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            add("error", "invalid_record", f"Record {index} is not an object.")
            continue
        if row.get("approved_for_training") is not True:
            continue
        split = row.get("split")
        language = row.get("language")
        domain = row.get("domain")
        lesson_id = row.get("source_lesson_id")
        prompt = row.get("prompt")
        response = row.get("response")
        counts[(split, domain, language)] += 1

        if split not in SPLITS:
            add("error", "invalid_split", f"Record {index} has unsupported split {split!r}.")
        if language not in LANGUAGES:
            add("error", "invalid_language", f"Record {index} has unsupported language {language!r}.")
        if not isinstance(domain, str) or not domain.strip():
            add("error", "missing_domain", f"Record {index} has no domain.")
        if not isinstance(lesson_id, str) or not lesson_id.strip():
            add("error", "missing_lesson_group", f"Record {index} has no source_lesson_id.")
        else:
            groups[lesson_id].append(row)
        if not isinstance(prompt, str) or not prompt.strip():
            add("error", "empty_prompt", f"Record {index} has no prompt.")
        else:
            prompts[_normalise(prompt)] += 1
            if re.search(r"(?:[,;:]|\\b(?:and|or|if|because|with|to))\\s*$", prompt.strip(), re.IGNORECASE):
                add("error", "unfinished_prompt", f"Record {index} prompt appears to end mid-thought.")
        if not isinstance(response, str) or not response.strip():
            add("error", "empty_response", f"Record {index} has no response.")
        else:
            responses[_normalise(response)] += 1
            if len(response.strip()) < 55:
                add("warning", "short_response_review", f"Record {index} has a short response; review whether it teaches enough.")

        if split in SPLITS and language in LANGUAGES and isinstance(domain, str):
            split_matrix[split].setdefault(f"{domain}/{language}", 0)
            split_matrix[split][f"{domain}/{language}"] += 1

    for lesson_id, lesson_rows in groups.items():
        splits = {row.get("split") for row in lesson_rows}
        domains_in_group = {row.get("domain") for row in lesson_rows}
        languages_in_group = {row.get("language") for row in lesson_rows}
        if len(splits) != 1:
            add("error", "lesson_group_leakage", f"Lesson group {lesson_id!r} spans multiple splits.")
        if len(domains_in_group) != 1 or len(languages_in_group) != 1:
            add("error", "inconsistent_lesson_group", f"Lesson group {lesson_id!r} mixes domains or languages.")

    for split in SPLITS:
        for key, count in split_matrix[split].items():
            if count == 0:
                add("error", "missing_domain_language_split",
                    f"Split {split!r} has no approved records for {key}.")

    for prompt, count in prompts.items():
        if count > 1:
            add("warning", "duplicate_prompt", f"An exact normalised prompt appears {count} times.")
    for response, count in responses.items():
        if count > 1:
            add("warning", "duplicate_response", f"An exact normalised response appears {count} times.")

    summary = {
        "approved_record_count": len(approved),
        "domain_counts": dict(Counter(r.get("domain") for r in approved)),
        "language_counts": dict(Counter(r.get("language") for r in approved)),
        "split_counts": dict(Counter(r.get("split") for r in approved)),
        "lesson_group_count": len(groups),
        "split_domain_language_matrix": split_matrix,
        "error_count": sum(f["severity"] == "error" for f in findings),
        "warning_count": sum(f["severity"] == "warning" for f in findings),
    }
    return {"passed": summary["error_count"] == 0, "record_count": len(rows),
            "summary": summary, "findings": findings,
            "limitations": [
                "Structural audit only; it does not establish factual correctness.",
                "Short-response and duplicate findings are review signals, not automatic deletions.",
                "The audit never changes approval flags or edits training data.",
            ]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit_curriculum_records(load_jsonl(args.dataset))
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["load_jsonl", "audit_curriculum_records"]
