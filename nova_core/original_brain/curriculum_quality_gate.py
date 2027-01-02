"""Strict review gate for NOVA's pending bilingual curriculum batches.

This validator accepts the repository's pending_review JSONL schema. It never
approves, trains, changes splits, or promotes a model.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

DOMAINS = {
    "conversation", "reasoning", "maths", "coding", "science",
    "solar_operations", "business_finance", "land_legal", "safety_security",
}
LANGUAGES = {"en", "hi"}


def _normalise(value: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", value.casefold(), flags=re.UNICODE).split())


def validate_pending_batch(path: str | Path) -> dict:
    errors: list[str] = []
    warnings: list[str] = []
    ids: set[str] = set()
    prompts: dict[str, int] = {}
    domain_language = Counter()
    task_language = Counter()
    language_counts = Counter()
    difficulty_counts = Counter()
    records = 0

    with Path(path).open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            records += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                errors.append(f"line {line_no}: invalid JSON")
                continue
            if not isinstance(row, dict):
                errors.append(f"line {line_no}: record must be an object")
                continue

            required = ("id", "domain", "language", "script_style", "task_type",
                        "difficulty", "status", "approved_for_training", "split",
                        "provenance", "messages")
            missing = [key for key in required if key not in row or row[key] is None or row[key] == ""]
            if missing:
                errors.append(f"line {line_no}: missing {', '.join(missing)}")
                continue

            record_id = row["id"]
            if not isinstance(record_id, str) or not record_id.strip():
                errors.append(f"line {line_no}: id must be non-empty text")
            elif record_id in ids:
                errors.append(f"line {line_no}: duplicate id {record_id}")
            else:
                ids.add(record_id)

            domain, language = row["domain"], row["language"]
            valid_domain = isinstance(domain, str) and domain in DOMAINS
            valid_language = isinstance(language, str) and language in LANGUAGES
            if not valid_domain:
                errors.append(f"line {line_no}: unknown domain {domain}")
            if not valid_language:
                errors.append(f"line {line_no}: language must be en or hi")
            if not isinstance(row["script_style"], str) or not row["script_style"].strip():
                errors.append(f"line {line_no}: script_style must be non-empty text")
            if not isinstance(row["task_type"], str) or not row["task_type"].strip():
                errors.append(f"line {line_no}: task_type must be non-empty text")
            difficulty = row["difficulty"]
            valid_difficulty = isinstance(difficulty, str) and difficulty in {"easy", "medium", "hard"}
            if not valid_difficulty:
                errors.append(f"line {line_no}: difficulty must be easy, medium, or hard")
            if row["status"] != "pending_owner_review":
                errors.append(f"line {line_no}: status must be pending_owner_review")
            if row["approved_for_training"] is not False:
                errors.append(f"line {line_no}: pending records must remain unapproved")
            if row["split"] != "pending_review":
                errors.append(f"line {line_no}: pending records cannot enter a data split")
            provenance = row["provenance"]
            if (not isinstance(provenance, dict)
                    or not isinstance(provenance.get("origin"), str) or not provenance["origin"].strip()
                    or not isinstance(provenance.get("rights_status"), str) or not provenance["rights_status"].strip()):
                errors.append(f"line {line_no}: provenance must declare text origin and rights_status")

            messages = row["messages"]
            if not isinstance(messages, list) or len(messages) < 2:
                errors.append(f"line {line_no}: messages must contain at least user and assistant")
                continue
            if any(not isinstance(m, dict) or m.get("role") not in {"user", "assistant"} or
                   not isinstance(m.get("content"), str) or not m["content"].strip()
                   for m in messages):
                errors.append(f"line {line_no}: invalid or empty message")
                continue
            if messages[0]["role"] != "user" or messages[-1]["role"] != "assistant":
                errors.append(f"line {line_no}: messages must start with user and end with assistant")
                continue
            prompt = _normalise(messages[0]["content"])
            if prompt in prompts:
                errors.append(f"line {line_no}: duplicate normalized prompt (first line {prompts[prompt]})")
            else:
                prompts[prompt] = line_no

            if valid_language:
                language_counts[language] += 1
                if valid_domain:
                    domain_language[(domain, language)] += 1
                task_type = row["task_type"]
                if isinstance(task_type, str) and task_type.strip():
                    task_language[(task_type, language)] += 1
                if valid_difficulty:
                    difficulty_counts[(language, difficulty)] += 1

    for language in sorted(LANGUAGES):
        if language_counts[language] == 0:
            warnings.append(f"no {language} records in this batch")
    expected = {(domain, language) for domain in DOMAINS for language in LANGUAGES}
    missing_coverage = sorted(f"{domain}:{language}" for domain, language in expected
                              if domain_language[(domain, language)] == 0)
    if missing_coverage:
        warnings.append("missing domain/language coverage: " + ", ".join(missing_coverage))

    return {
        "records": records,
        "language_counts": dict(language_counts),
        "domain_language_counts": {f"{d}:{l}": n for (d, l), n in sorted(domain_language.items())},
        "task_language_counts": {f"{t}:{l}": n for (t, l), n in sorted(task_language.items())},
        "difficulty_language_counts": {f"{l}:{d}": n for (l, d), n in sorted(difficulty_counts.items())},
        "missing_domain_language_coverage": missing_coverage,
        "errors": errors,
        "warnings": warnings,
        "training_started": False,
        "approval_changed": False,
        "production_changed": False,
    }


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Validate a pending NOVA curriculum batch")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = validate_pending_batch(args.dataset)
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
