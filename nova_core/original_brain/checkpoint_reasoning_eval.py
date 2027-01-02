"""Fixed bilingual multiple-choice reasoning probes for isolated NOVA V2 checkpoints.

This is a small objective probe set, not a comprehensive reasoning benchmark.
Prompts are not part of the training corpus and generated code is never executed.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

TASKS: tuple[dict[str, Any], ...] = (
    {"id":"en_order_01","language":"en","prompt":"A is taller than B. B is taller than C. Who is shortest? Reply with A, B, C, or D only.","options":["A","B","C","No conclusion"],"expected":"C"},
    {"id":"hi_order_01","language":"hi","prompt":"A, B से लंबा है। B, C से लंबा है। सबसे छोटा कौन है? केवल A, B, C या D लिखो।","options":["A","B","C","निष्कर्ष नहीं"],"expected":"C"},
    {"id":"en_logic_01","language":"en","prompt":"All roses are flowers. Some flowers fade quickly. Which statement must be true? Reply A, B, C, or D only.","options":["All roses fade quickly","Some roses fade quickly","All roses are flowers","No flowers are roses"],"expected":"C"},
    {"id":"hi_logic_01","language":"hi","prompt":"सभी गुलाब फूल हैं। कुछ फूल जल्दी मुरझाते हैं। कौन-सा कथन निश्चित रूप से सही है? केवल A, B, C या D लिखो।","options":["सभी गुलाब जल्दी मुरझाते हैं","कुछ गुलाब जल्दी मुरझाते हैं","सभी गुलाब फूल हैं","कोई फूल गुलाब नहीं है"],"expected":"C"},
    {"id":"en_sequence_01","language":"en","prompt":"Find the next number: 3, 6, 12, 24, __. Reply A, B, C, or D only.","options":["30","36","48","54"],"expected":"C"},
    {"id":"hi_sequence_01","language":"hi","prompt":"अगली संख्या बताओ: 3, 6, 12, 24, __। केवल A, B, C या D लिखो।","options":["30","36","48","54"],"expected":"C"},
    {"id":"en_schedule_01","language":"en","prompt":"Task P must happen before Q. Q must happen before R. Which order is valid? Reply A, B, C, or D only.","options":["R, Q, P","P, Q, R","Q, P, R","P, R, Q"],"expected":"B"},
    {"id":"hi_schedule_01","language":"hi","prompt":"काम P, Q से पहले होना चाहिए। Q, R से पहले होना चाहिए। कौन-सा क्रम सही है? केवल A, B, C या D लिखो।","options":["R, Q, P","P, Q, R","Q, P, R","P, R, Q"],"expected":"B"},
    {"id":"en_conditional_01","language":"en","prompt":"If the alarm is set, the light flashes. The light is not flashing. Assuming the rule is reliable, what follows? Reply A, B, C, or D only.","options":["The alarm is set","The alarm is not set","The alarm is broken","Nothing can be concluded"],"expected":"B"},
    {"id":"hi_conditional_01","language":"hi","prompt":"यदि अलार्म सेट है, तो लाइट चमकती है। लाइट नहीं चमक रही। नियम सही मानते हुए क्या निष्कर्ष निकलेगा? केवल A, B, C या D लिखो।","options":["अलार्म सेट है","अलार्म सेट नहीं है","अलार्म खराब है","कोई निष्कर्ष नहीं"],"expected":"B"},
    {"id":"en_data_01","language":"en","prompt":"A site produces 12, 15, and 18 units over three days. What is the total? Reply A, B, C, or D only.","options":["35","40","45","48"],"expected":"C"},
    {"id":"hi_data_01","language":"hi","prompt":"एक साइट तीन दिनों में 12, 15 और 18 यूनिट बनाती है। कुल उत्पादन कितना है? केवल A, B, C या D लिखो।","options":["35","40","45","48"],"expected":"C"},
    {"id":"en_code_trace_01","language":"en","prompt":"Trace this code: x=2; x=x*3; x=x+4. What is x? Reply A, B, C, or D only.","options":["6","8","10","12"],"expected":"C"},
    {"id":"hi_code_trace_01","language":"hi","prompt":"कोड का परिणाम निकालो: x=2; x=x*3; x=x+4. x का मान क्या होगा? केवल A, B, C या D लिखो।","options":["6","8","10","12"],"expected":"C"},
    {"id":"en_set_01","language":"en","prompt":"Every member of set X is in set Y. Object M is in X. What must be true? Reply A, B, C, or D only.","options":["M is in Y","M is not in Y","Every Y object is in X","X and Y are disjoint"],"expected":"A"},
    {"id":"hi_set_01","language":"hi","prompt":"समूह X का हर सदस्य समूह Y में है। वस्तु M, X में है। क्या निश्चित रूप से सही है? केवल A, B, C या D लिखो।","options":["M, Y में है","M, Y में नहीं है","हर Y वस्तु X में है","X और Y अलग-अलग हैं"],"expected":"A"},
    {"id":"en_comparison_01","language":"en","prompt":"Ravi has more tokens than Mina. Mina has more than Jo. Who has the most? Reply A, B, C, or D only.","options":["Ravi","Mina","Jo","Cannot determine"],"expected":"A"},
    {"id":"hi_comparison_01","language":"hi","prompt":"रवि के पास मीना से अधिक टोकन हैं। मीना के पास जो से अधिक हैं। सबसे अधिक किसके पास हैं? केवल A, B, C या D लिखो।","options":["रवि","मीना","जो","पता नहीं"],"expected":"A"},
    {"id":"en_probability_01","language":"en","prompt":"A fair coin is flipped once. What is the probability of heads? Reply A, B, C, or D only.","options":["0","1/4","1/2","1"],"expected":"C"},
    {"id":"hi_probability_01","language":"hi","prompt":"एक निष्पक्ष सिक्का एक बार उछाला जाता है। चित आने की संभावना क्या है? केवल A, B, C या D लिखो।","options":["0","1/4","1/2","1"],"expected":"C"},
)


def validate_tasks(tasks=TASKS) -> None:
    if not isinstance(tasks, (tuple, list)) or not tasks:
        raise ValueError("tasks must be a non-empty sequence")
    seen = set()
    for index, task in enumerate(tasks):
        if not isinstance(task, dict):
            raise ValueError(f"task {index} must be an object")
        task_id = task.get("id")
        if not isinstance(task_id, str) or not task_id.strip() or task_id in seen:
            raise ValueError(f"task {index} has a missing or duplicate id")
        if task.get("language") not in {"en", "hi"}:
            raise ValueError(f"task {task_id} has unsupported language")
        if not isinstance(task.get("prompt"), str) or not task["prompt"].strip():
            raise ValueError(f"task {task_id} has an empty prompt")
        options = task.get("options")
        if not isinstance(options, list) or len(options) != 4 or any(not isinstance(x, str) or not x.strip() for x in options):
            raise ValueError(f"task {task_id} must have four non-empty options")
        if task.get("expected") not in {"A", "B", "C", "D"}:
            raise ValueError(f"task {task_id} has an invalid expected option")
        seen.add(task_id)


def evaluate_generators(baseline: Any, candidate: Any, *, tasks=TASKS,
                        max_new_tokens: int = 12) -> dict:
    from .objective_grading import grade_multiple_choice

    validate_tasks(tasks)
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    results = []
    for task in tasks:
        prompt = f"<user>\\n{task['prompt']}\\nOptions:\\n" + "\\n".join(
            f"{chr(65+i)}. {option}" for i, option in enumerate(task["options"])
        ) + "\\nReply with one letter only.\\n<assistant>\\n"
        row = {"id": task["id"], "language": task["language"], "prompt": task["prompt"],
               "options": task["options"], "expected": task["expected"]}
        for label, generator in (("baseline", baseline), ("candidate", candidate)):
            output = generator.generate(prompt, max_new_tokens=max_new_tokens)
            grade = grade_multiple_choice(output, task["expected"], task["options"])
            row[label] = {"output": output, "grade": grade}
        results.append(row)
    summary = {}
    for label in ("baseline", "candidate"):
        for language in ("en", "hi"):
            subset = [r for r in results if r["language"] == language]
            passed = sum(bool(r[label]["grade"]["passed"]) for r in subset)
            summary[f"{label}_{language}"] = {"passed": passed, "total": len(subset),
                                                "accuracy": passed / len(subset)}
        passed = sum(bool(r[label]["grade"]["passed"]) for r in results)
        summary[f"{label}_overall"] = {"passed": passed, "total": len(results),
                                        "accuracy": passed / len(results)}
    return {"suite": "nova_v2_fixed_bilingual_reasoning_probes_v1",
            "task_count": len(results), "results": results, "summary": summary,
            "interpretation": "Small fixed multiple-choice logic probe; not a broad reasoning or intelligence score.",
            "training_data_used": False, "production_changed": False,
            "promotion_attempted": False}


def evaluate_checkpoints(baseline_path: str | Path, candidate_path: str | Path,
                         output_path: str | Path, *, max_new_tokens: int = 12) -> dict:
    from .generation_v2 import V2CheckpointGenerator

    report = evaluate_generators(V2CheckpointGenerator(baseline_path),
                                 V2CheckpointGenerator(candidate_path),
                                 max_new_tokens=max_new_tokens)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    return report


__all__ = ["TASKS", "validate_tasks", "evaluate_generators", "evaluate_checkpoints"]
