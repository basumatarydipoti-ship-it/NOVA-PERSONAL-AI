"""Strict review gate for NOVA's pending bilingual curriculum batches.

Pending examples are diagnostics only. This module never approves, trains,
changes splits, or promotes a model.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

DOMAINS = {
    "conversation", "reasoning", "maths", "coding", "science",
    "solar_operations", "business_finance", "land_legal", "safety_security",
}
TASK_TYPES = {
    "direct_explanation", "multi_step_problem", "scenario_decision",
    "multi_turn_followup", "adversarial_edge_case",
}
LANGUAGES = {"en", "hi"}


def _normalise(value: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", value.casefold(), flags=re.UNICODE).split())


def validate_pending_batch(path: str | Path) -> dict:
    """Validate structure, provenance declarations, balance and duplicates."""
    errors: list[str] = []
    warnings: list[str] = []
    seen_ids: set[str] = set()
    seen_prompts: dict[str, int] = {}
    counts = Counter()
    domain_language = Counter()
    task_language = Counter()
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

            required = (
                "record_id", "language", "script_style", "primary_domain",
                "task_type", "difficulty", "source_title", "source_url",
                "rights_status", "messages", "review_status",
                "approved_for_training",
            )
            missing = [key for key in required if row.get(key) is None or row.get(key) == ""]
            if missing:
                errors.append(f"line {line_no}: missing {', '.join(missing)}")
                continue

            record_id = row["record_id"]
            if not isinstance(record_id, str) or not record_id.strip():
                errors.append(f"line {line_no}: record_id must be non-empty text")
            elif record_id in seen_ids:
                errors.append(f"line {line_no}: duplicate record_id {record_id}")
            else:
                seen_ids.add(record_id)

            language = row["language"]
            domain = row["primary_domain"]
            task_type = row["task_type"]
            if language not in LANGUAGES:
                errors.append(f"line {line_no}: language must be en or hi")
            if domain not in DOMAINS:
                errors.append(f"line {line_no}: unknown primary_domain {domain}")
            if task_type not in TASK_TYPES:
                errors.append(f"line {line_no}: unknown task_type {task_type}")
            if isinstance(row["difficulty"], bool) or not isinstance(row["difficulty"], int) or not 1 <= row["difficulty"] <= 5:
                errors.append(f"line {line_no}: difficulty must be an integer from 1 to 5")

            parsed = urlparse(str(row["source_url"]))
            if parsed.scheme != "https" or not parsed.netloc:
                errors.append(f"line {line_no}: source_url must be HTTPS")
            if row["rights_status"] not in {"owner_authored_pending_review", "verified_license"}:
                errors.append(f"line {line_no}: rights_status is not recognised")
            if row["approved_for_training"] is not False:
                errors.append(f"line {line_no}: pending records must remain unapproved")
            if row["review_status"] != "pending_owner_review":
                errors.append(f"line {line_no}: review_status must be pending_owner_review")
            if row.get("split") not in (None, "pending_review"):
                errors.append(f"line {line_no}: pending records cannot have a training/eval split")
            if row.get("license") or row.get("license_url"):
                if not row.get("license") or not row.get("license_url"):
                    errors.append(f"line {line_no}: license and license_url must be supplied together")
                elif urlparse(str(row["license_url"])).scheme != "https":
                    errors.append(f"line {line_no}: license_url must be HTTPS")
            else:
                warnings.append(f"line {line_no}: rights basis still needs owner review")

            messages = row["messages"]
            if not isinstance(messages, list) or len(messages) < 2:
                errors.append(f"line {line_no}: messages must contain at least user and assistant")
                continue
            if messages[0].get("role") != "user" or messages[-1].get("role") != "assistant":
                errors.append(f"line {line_no}: messages must start with user and end with assistant")
                continue
            if any(not isinstance(m, dict) or m.get("role") not in {"user", "assistant"} or
                   not isinstance(m.get("content"), str) or not m["content"].strip()
                   for m in messages):
                errors.append(f"line {line_no}: invalid or empty message")
                continue
            prompt = _normalise(messages[0]["content"])
            if prompt in seen_prompts:
                errors.append(f"line {line_no}: duplicate normalized prompt (first line {seen_prompts[prompt]})")
            else:
                seen_prompts[prompt] = line_no

            counts[language] += 1
            domain_language[(domain, language)] += 1
            task_language[(task_type, language)] += 1

    for language in sorted(LANGUAGES):
        if counts[language] == 0:
            warnings.append(f"no {language} records in this batch")
    return {
        "records": records,
        "language_counts": dict(counts),
        "domain_language_counts": {
            f"{domain}:{language}": count
            for (domain, language), count in sorted(domain_language.items())
        },
        "task_language_counts": {
            f"{task}:{language}": count
            for (task, language), count in sorted(task_language.items())
        },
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
