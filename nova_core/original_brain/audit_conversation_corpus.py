"""Audit NOVA's bilingual conversation corpus without changing training eligibility.

Domain labels are heuristic diagnostics only. They never approve records, alter
splits, or feed the model.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

SOURCE = Path(__file__).with_name("seed_conversations.jsonl")
OUT = Path("candidate/corpus-audit.json")
DOMAIN_TERMS = {
    "conversation_identity": ("who are you", "tum kaun", "master", "private ai", "nova"),
    "reasoning": ("because", "therefore", "compare", "evidence", "assumption", "kyonki", "tulna"),
    "maths": ("calculate", "percentage", "multiply", "divide", "equation", "गणना", "प्रतिशत", "जोड़"),
    "coding": ("python", "javascript", "function", "debug", "code", "api", "database", "कोड"),
    "science": ("energy", "voltage", "current", "power", "force", "gravity", "वोल्टेज", "ऊर्जा"),
    "solar_operations": ("solar", "inverter", "panel", "grid", "kwh", "megawatt", "सोलर", "इन्वर्टर"),
    "business_finance": ("cash flow", "investor", "loan", "profit", "budget", "spv", "revenue", "निवेश"),
    "land_legal": ("title", "ownership", "deed", "lease", "dispute", "registry", "जमीन", "पट्टा"),
    "safety_security": ("permission", "credential", "privacy", "backup", "rollback", "authorize", "सुरक्षा"),
}

def classify(text: str) -> list[str]:
    value = text.casefold()
    hits = []
    for domain, terms in DOMAIN_TERMS.items():
        if any(term in value for term in terms):
            hits.append(domain)
    return hits or ["unclassified"]

def main() -> None:
    rows = [json.loads(line) for line in SOURCE.read_text(encoding="utf-8").splitlines() if line.strip()]
    counts = Counter()
    language_domain = defaultdict(Counter)
    split_domain = defaultdict(Counter)
    duplicate_text = Counter()
    short_answers = 0
    long_answers = 0
    malformed = []
    for index, row in enumerate(rows, 1):
        messages = row.get("messages", [])
        if len(messages) < 2 or messages[-1].get("role") != "assistant":
            malformed.append(index)
            continue
        prompt = str(messages[0].get("content", ""))
        answer = str(messages[-1].get("content", ""))
        domains = classify(prompt + " " + answer)
        for domain in domains:
            counts[domain] += 1
            language_domain[row.get("language", "unknown")][domain] += 1
            split_domain[row.get("split", "unknown")][domain] += 1
        duplicate_text[re.sub(r"\\s+", " ", (prompt + " " + answer).casefold()).strip()] += 1
        short_answers += len(answer.split()) < 12
        long_answers += len(answer.split()) > 180
    report = {
        "records": len(rows),
        "language_counts": dict(Counter(r.get("language", "unknown") for r in rows)),
        "split_counts": dict(Counter(r.get("split", "unknown") for r in rows)),
        "heuristic_domain_counts": dict(counts),
        "language_domain_counts": {k: dict(v) for k, v in language_domain.items()},
        "split_domain_counts": {k: dict(v) for k, v in split_domain.items()},
        "duplicate_prompt_answer_pairs": sum(n - 1 for n in duplicate_text.values() if n > 1),
        "answers_under_12_words": short_answers,
        "answers_over_180_words": long_answers,
        "malformed_record_lines": malformed,
        "important_note": "Heuristic labels are approximate diagnostics, not verified semantic labels or training approvals.",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
