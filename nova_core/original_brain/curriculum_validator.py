"""Validate teacher-authored curriculum files without approving them for training."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

REQUIRED = ("lesson_id", "batch", "domain", "language", "concept_explanation", "worked_example", "practice_prompt", "reference_answer")
DOMAINS = {"math", "reasoning", "coding", "science", "solar_engineering", "conversation", "language", "business"}

def has_devanagari(value: str) -> bool:
    return any(0x0900 <= ord(char) <= 0x097F for char in value)

def validate_files(paths: list[str | Path]) -> dict:
    errors: list[str] = []
    seen: set[str] = set()
    count = 0
    languages: dict[str, int] = {}
    domains: dict[str, int] = {}
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_file():
            errors.append(f"{path}: file not found")
            continue
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                errors.append(f"{path}:{line_number}: blank JSONL line")
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"{path}:{line_number}: invalid JSON: {exc}")
                continue
            count += 1
            where = f"{path}:{line_number}"
            if not isinstance(row, dict):
                errors.append(f"{where}: record must be an object")
                continue
            for key in REQUIRED:
                if not isinstance(row.get(key), str) or not row[key].strip():
                    errors.append(f"{where}: missing or empty {key}")
            lesson_id = row.get("lesson_id")
            if isinstance(lesson_id, str):
                if lesson_id in seen:
                    errors.append(f"{where}: duplicate lesson_id {lesson_id}")
                seen.add(lesson_id)
            if row.get("domain") not in DOMAINS:
                errors.append(f"{where}: unsupported domain {row.get('domain')!r}")
            language = row.get("language")
            if language not in {"en", "hi"}:
                errors.append(f"{where}: language must be en or hi")
            else:
                languages[language] = languages.get(language, 0) + 1
                text = " ".join(str(row.get(k, "")) for k in ("title", "concept_explanation", "worked_example", "practice_prompt", "reference_answer"))
                if language == "hi":
                    # Check each required lesson field independently: Hindi in
                    # one field must not mask an English-only field elsewhere.
                    for field in ("concept_explanation", "worked_example", "practice_prompt", "reference_answer"):
                        value = row.get(field, "")
                        if isinstance(value, str) and value.strip() and not has_devanagari(value):
                            errors.append(f"{where}: Hindi field {field} contains no Devanagari script")
                if language == "en" and has_devanagari(text):
                    errors.append(f"{where}: English record unexpectedly contains Devanagari script")
            domains[row.get("domain", "unknown")] = domains.get(row.get("domain", "unknown"), 0) + 1
            if row.get("split") != "curriculum":
                errors.append(f"{where}: split must remain curriculum")
            if row.get("approved_for_training") is not False:
                errors.append(f"{where}: approved_for_training must remain false")
            if row.get("approved_for_evaluation") is not False:
                errors.append(f"{where}: approved_for_evaluation must remain false")
            if row.get("owner_review_required") is not True:
                errors.append(f"{where}: owner_review_required must be true")
    return {"valid": not errors, "records": count, "languages": languages, "domains": domains, "errors": errors}

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args(argv)
    result = validate_files(args.paths)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["valid"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
