"""V1.6: reproducible audit of approved training corpora; read-only."""
from __future__ import annotations
import hashlib, json
from collections import Counter
from pathlib import Path
from .corpus import validate_corpus, _normalise_text

def audit_training_corpus(path: str | Path) -> dict:
    source = Path(path)
    raw = source.read_bytes()
    validation = validate_corpus(source)
    counts = {key: Counter() for key in ("split", "language", "stage", "license", "source")}
    duplicates = []
    seen = {}
    total_chars = total_bytes = 0
    with source.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip(): continue
            row = json.loads(line)
            if not isinstance(row, dict): continue
            text = row.get("text")
            if not isinstance(text, str): continue
            normalized = _normalise_text(text)
            if normalized in seen:
                duplicates.append({"line": line_no, "first_line": seen[normalized]})
            else: seen[normalized] = line_no
            total_chars += len(text); total_bytes += len(text.encode("utf-8"))
            for key, field in (("split","split"),("language","language"),("stage","training_stage"),("license","license"),("source","source_url")):
                value = row.get(field, "unassigned")
                counts[key][str(value)] += 1
    records = sum(counts["split"].values())
    return {
        "schema_version": 1,
        "corpus_sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw), "records": records,
        "characters": total_chars, "utf8_text_bytes": total_bytes,
        "validation_passed": not validation["errors"],
        "validation_errors": list(validation["errors"]),
        "duplicates": duplicates,
        "distributions": {key: dict(sorted(counter.items())) for key, counter in counts.items()},
        "ready_for_training_review": not validation["errors"] and not duplicates,
        "approval_performed": False, "training_performed": False,
        "note": "Audit only. It does not certify factual quality, language correctness, licensing, or rights."
    }

__all__ = ["audit_training_corpus"]
