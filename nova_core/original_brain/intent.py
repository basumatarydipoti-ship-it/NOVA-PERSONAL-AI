"""Transparent rule-based intent routing for early NOVA experiments.

This is a routing scaffold, not a learned semantic classifier.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re


class Intent(str, Enum):
    QUESTION = "question"
    PLAN = "plan"
    CREATE = "create"
    TROUBLESHOOT = "troubleshoot"
    ACTION = "action"
    GENERAL = "general"


@dataclass(frozen=True)
class IntentResult:
    intent: Intent
    confidence: float
    matched_cues: tuple[str, ...]
    method: str = "transparent_keyword_rules"


_CUES = {
    Intent.TROUBLESHOOT: ("error", "bug", "broken", "not working", "failed", "fix", "issue", "problem", "काम नहीं", "एरर", "ठीक करो"),
    Intent.ACTION: ("send", "delete", "publish", "buy", "book", "deploy", "transfer", "भेजो", "डिलीट", "खरीदो", "बुक करो"),
    Intent.PLAN: ("plan", "steps", "roadmap", "how do i", "how can i", "strategy", "योजना", "कैसे करूं", "कदम"),
    Intent.CREATE: ("write", "draft", "build", "create", "design", "make", "बनाओ", "लिखो", "तैयार करो"),
    Intent.QUESTION: ("what", "why", "when", "where", "who", "which", "explain", "क्या", "क्यों", "कब", "कहाँ", "समझाओ"),
}


def classify_intent(message: str) -> IntentResult:
    if not isinstance(message, str) or not message.strip():
        raise ValueError("message must be a non-empty string")
    normalized = re.sub(r"\s+", " ", message.casefold()).strip()
    for intent in (Intent.TROUBLESHOOT, Intent.ACTION, Intent.PLAN, Intent.CREATE, Intent.QUESTION):
        matches = tuple(cue for cue in _CUES[intent] if cue in normalized)
        if matches:
            confidence = min(0.95, 0.55 + 0.1 * (len(matches) - 1))
            return IntentResult(intent, confidence, matches)
    return IntentResult(Intent.GENERAL, 0.35, ())
