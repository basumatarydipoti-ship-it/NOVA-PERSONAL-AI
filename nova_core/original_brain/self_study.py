"""Autonomous self-study planning for NOVA.

The planner can diagnose supplied evaluation gaps, choose study objectives,
and discover Hindi/English OER metadata without waiting for a person to write
each search query. Discovery results remain untrusted leads: this module does
not download arbitrary pages, approve licences, export training data, train,
promote, or deploy a model.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from .curriculum import CURRICULUM_STAGES

_VALID_STAGES = {name for name, _ in CURRICULUM_STAGES}


class DiscoveryProvider(Protocol):
    def search(self, query: str, *, language: str | None = None, limit: int = 10):
        ...


@dataclass(frozen=True)
class SkillGap:
    skill: str
    stage: str
    score: float
    target_score: float = 0.8
    evidence: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.skill, str) or not self.skill.strip():
            raise ValueError("skill must be non-empty text")
        if self.stage not in _VALID_STAGES:
            raise ValueError("unknown curriculum stage")
        for name, value in (("score", self.score), ("target_score", self.target_score)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if not isinstance(self.evidence, str):
            raise ValueError("evidence must be text")


@dataclass(frozen=True)
class StudyObjective:
    skill: str
    stage: str
    current_score: float
    target_score: float
    priority: float
    practice_tasks: tuple[str, ...]


def _resource_dict(item) -> dict:
    return {
        "title": item.title,
        "resource_url": item.resource_url,
        "description": item.description,
        "language": item.language,
        "license_name": item.license_name,
        "license_url": item.license_url,
        "provider": item.provider,
        "record_id": item.record_id,
    }


class AutonomousStudyPlanner:
    """Turn evaluation gaps into a prioritised plan and discover source leads."""

    def __init__(self, discovery: DiscoveryProvider) -> None:
        self.discovery = discovery

    def build_plan(
        self,
        gaps: list[SkillGap] | tuple[SkillGap, ...],
        *,
        resources_per_language: int = 3,
    ) -> dict:
        if not isinstance(resources_per_language, int) or isinstance(resources_per_language, bool) or not 1 <= resources_per_language <= 10:
            raise ValueError("resources_per_language must be between 1 and 10")
        if not gaps:
            raise ValueError("at least one evaluated skill gap is required")
        if any(not isinstance(gap, SkillGap) for gap in gaps):
            raise TypeError("gaps must contain SkillGap records")

        ordered = sorted(
            gaps,
            key=lambda gap: (gap.target_score - gap.score, gap.skill.casefold()),
            reverse=True,
        )
        objectives = []
        resources = []
        seen_urls: set[str] = set()
        discovery_errors = []
        for gap in ordered:
            deficit = max(0.0, gap.target_score - gap.score)
            objectives.append(StudyObjective(
                skill=gap.skill,
                stage=gap.stage,
                current_score=gap.score,
                target_score=gap.target_score,
                priority=round(deficit, 4),
                practice_tasks=(
                    f"Study the core ideas behind {gap.skill} using a Hindi explanation.",
                    f"Study the same skill, {gap.skill}, using an English explanation.",
                    f"Solve three new {gap.skill} problems without looking at examples.",
                    "Check each answer against an independent source and record uncertainty.",
                    "Retest with a fresh problem and compare the result with the previous score.",
                ),
            ))
            for language in ("hi", "en"):
                query = f"{gap.skill} {gap.stage}"
                try:
                    found = self.discovery.search(
                        query, language=language, limit=resources_per_language
                    )
                except Exception as exc:
                    discovery_errors.append({
                        "skill": gap.skill,
                        "language": language,
                        "error": f"{type(exc).__name__}: {exc}",
                    })
                    continue
                for item in found:
                    record = _resource_dict(item)
                    url = record.get("resource_url")
                    key = url or f"{record.get('record_id')}:{record.get('title')}"
                    if key in seen_urls:
                        continue
                    seen_urls.add(key)
                    record["requested_skill"] = gap.skill
                    record["requested_stage"] = gap.stage
                    record["requested_language"] = language
                    record["review_status"] = "unreviewed_candidate"
                    resources.append(record)

        return {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "mode": "autonomous_study_planning",
            "objectives": [asdict(item) for item in objectives],
            "resource_candidates": resources,
            "discovery_errors": discovery_errors,
            "required_next_steps": [
                "Review each resource's actual content, provenance and exact licence.",
                "Keep unverified or unsuitable resources out of the training corpus.",
                "Create fresh held-out exercises that do not reuse study material.",
                "Train an isolated candidate only from approved training-split data.",
                "Compare against held-out baselines before considering owner review.",
            ],
            "training_started": False,
            "model_promoted": False,
            "production_changed": False,
        }

    @staticmethod
    def save_plan(plan: dict, destination: str | Path) -> Path:
        target = Path(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=target.name, suffix=".tmp", dir=str(target.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(plan, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return target


__all__ = ["AutonomousStudyPlanner", "SkillGap", "StudyObjective"]
