"""Explicit review-and-correction loop for the isolated solar learning simulator.

This is an educational policy experiment, not a real plant controller.
"""
from __future__ import annotations

from collections import Counter
from typing import Any

from .virtual_world_campaign_learning import (
    ACTIONS,
    MultiDaySolarQLearner,
    campaign_state_key,
)
from .virtual_world_multiday import MultiDaySolarWorld


def _context_key(observation: dict[str, Any]) -> str:
    # Exclude day so lessons can transfer across days in the same visible condition.
    return "|".join(campaign_state_key(observation).split("|")[1:])


def mistake_reason(feedback: str) -> str | None:
    text = feedback.lower()
    rules = (
        ("inspection_required", "inspection is required before export"),
        ("grid_unavailable", "grid unavailable"),
        ("inverter_blocks_export", "inverter condition prevents export"),
        ("unnecessary_cleaning", "cleaning had little value"),
        ("unnecessary_repair", "preventive repair was unnecessary"),
        ("recurring_inverter_fault", "recurring inverter fault returned after repair"),
    )
    for reason, phrase in rules:
        if phrase in text:
            return reason
    return None


class MistakeMemory:
    """Stores explicit simulator feedback and penalizes repeated known-bad choices."""

    def __init__(self, records: dict[str, int] | None = None) -> None:
        self.records = Counter({str(k): int(v) for k, v in (records or {}).items()})
        self.reason_counts: Counter[str] = Counter()

    @staticmethod
    def _key(context: str, action: str, reason: str) -> str:
        return f"{context}::{action}::{reason}"

    def record(self, observation: dict[str, Any], action: str, feedback: str) -> str | None:
        reason = mistake_reason(feedback)
        if reason is None:
            return None
        key = self._key(_context_key(observation), action, reason)
        self.records[key] += 1
        self.reason_counts[reason] += 1
        return reason

    def penalty(self, observation: dict[str, Any], action: str) -> float:
        context = _context_key(observation)
        count = sum(
            value for key, value in self.records.items()
            if key.startswith(f"{context}::{action}::")
        )
        # Feedback is weak evidence, not a hard prohibition. A repeated
        # simulator mistake must not erase a useful action learned from other
        # valid contexts (for example, repairing a genuinely failed inverter).
        return min(0.03, 0.01 * count)

    def to_dict(self) -> dict[str, int]:
        return dict(self.records)


class ReflectiveSolarQLearner(MultiDaySolarQLearner):
    """Q learner that reviews simulator feedback and remembers avoidable mistakes."""

    def __init__(self, *, seed: int = 0, q_values: dict[str, dict[str, float]] | None = None,
                 mistake_records: dict[str, int] | None = None):
        super().__init__(seed=seed, q_values=q_values)
        self.mistakes = MistakeMemory(mistake_records)
        self.reflections = 0

    def choose(self, obs: dict[str, Any], *, epsilon: float = 0.0) -> str:
        if self.rng.random() < epsilon:
            return self.rng.choice(ACTIONS)
        values = self.values(campaign_state_key(obs))
        return max(ACTIONS, key=lambda action: values[action] - self.mistakes.penalty(obs, action))

    def train(self, *, episodes: int = 50000, seed: int = 20270110,
              difficulty: int = 2, alpha: float = 0.16, gamma: float = 0.94,
              stress_profiles: tuple[str, ...] = ("baseline",)) -> dict[str, Any]:
        if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 1:
            raise ValueError("episodes must be a positive integer")
        if not 0 < alpha <= 1 or not 0 <= gamma <= 1:
            raise ValueError("invalid learning rate or discount")
        if not 1 <= difficulty <= 5:
            raise ValueError("difficulty must be between 1 and 5")
        allowed_profiles = {"baseline", "severe_weather", "prolonged_grid_outage", "repeated_inverter_faults", "compound_stress"}
        if not stress_profiles or any(profile not in allowed_profiles for profile in stress_profiles):
            raise ValueError("stress_profiles must contain supported simulator profiles")
        self.rng.seed(seed)
        rewards: list[float] = []
        new_mistakes = 0
        profile_counts = {profile: 0 for profile in stress_profiles}
        for episode in range(episodes):
            epsilon = max(0.04, 1.0 - 0.96 * episode / max(1, episodes - 1))
            profile = self.rng.choice(stress_profiles)
            profile_counts[profile] += 1
            world = MultiDaySolarWorld(seed=seed + episode, difficulty=difficulty,
                                       stress_profile=profile)
            obs = world.observe()
            total = 0.0
            while not obs["ended"]:
                state = campaign_state_key(obs)
                action = self.choose(obs, epsilon=epsilon)
                result = world.step(action)
                reason = self.mistakes.record(obs, action, str(result["feedback"]))
                if reason is not None:
                    new_mistakes += 1
                    self.reflections += 1
                next_obs = result["observation"]
                next_state = campaign_state_key(next_obs)
                reward = float(result["reward"])
                future = 0.0 if result["episode_complete"] else max(self.values(next_state).values())
                q = self.values(state)
                q[action] += alpha * (reward + gamma * future - q[action])
                total += reward
                obs = next_obs
            rewards.append(total)
        return {
            "episodes": episodes,
            "states_learned": len(self.q),
            "mean_reward_last_100": round(sum(rewards[-100:]) / min(100, len(rewards)), 5),
            "new_mistakes_reviewed": new_mistakes,
            "total_mistake_records": sum(self.mistakes.records.values()),
            "unique_mistake_contexts": len(self.mistakes.records),
            "mistake_reasons": dict(self.mistakes.reason_counts),
            "difficulty": difficulty,
            "stress_profiles": list(stress_profiles),
            "training_profile_counts": profile_counts,
            "uses_hidden_state": False,
            "scope": "seven-day toy solar operations policy with explicit feedback review",
        }

    def to_dict(self) -> dict[str, Any]:
        payload = super().to_dict()
        payload["format"] = "nova-reflective-solar-q-v1"
        payload["mistake_records"] = self.mistakes.to_dict()
        payload["reflection_count"] = self.reflections
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any], *, seed: int = 0) -> "ReflectiveSolarQLearner":
        if payload.get("format") != "nova-reflective-solar-q-v1" or payload.get("actions") != list(ACTIONS):
            raise ValueError("unsupported reflective policy checkpoint")
        learner = cls(seed=seed, q_values=payload.get("q_values", {}),
                      mistake_records=payload.get("mistake_records", {}))
        learner.reflections = int(payload.get("reflection_count", 0))
        return learner


def train_reflective_and_compare(*, episodes: int = 50000, train_seed: int = 20270111,
                                 eval_seed: int = 20279910, eval_episodes: int = 1000,
                                 difficulty: int = 2, output: str | None = None) -> dict[str, Any]:
    learner = ReflectiveSolarQLearner(seed=train_seed)
    profiles = ("baseline", "severe_weather", "prolonged_grid_outage", "repeated_inverter_faults", "compound_stress")
    training = learner.train(episodes=episodes, seed=train_seed, difficulty=difficulty,
                             stress_profiles=profiles)
    seeds = [eval_seed + i for i in range(eval_episodes)]
    learned = evaluate_reflective(learner, seeds=seeds, difficulty=difficulty)
    plain = MultiDaySolarQLearner(seed=train_seed)
    plain.train(episodes=episodes, seed=train_seed, difficulty=difficulty,
                stress_profiles=profiles)
    comparison = evaluate_reflective(plain, seeds=seeds, difficulty=difficulty)
    result = {
        "training": training,
        "heldout_reflective_policy": learned,
        "heldout_plain_q_policy": comparison,
        "heldout_seeds_disjoint_from_training": True,
        "checkpoint_promoted": False,
        "production_changed": False,
        "scope": "seven-day educational simulator only",
    }
    if output is not None:
        import json
        from pathlib import Path
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
        target.with_name("solar_reflective_q_table.json").write_text(
            json.dumps(learner.to_dict(), indent=2, sort_keys=True) + "\\n", encoding="utf-8"
        )
    return result


def evaluate_reflective(policy: MultiDaySolarQLearner, *, seeds: list[int],
                        difficulty: int = 2) -> dict[str, Any]:
    from .virtual_world_campaign_learning import evaluate_campaign
    return evaluate_campaign(policy, seeds=seeds, difficulty=difficulty)


__all__ = ["mistake_reason", "MistakeMemory", "ReflectiveSolarQLearner",
           "train_reflective_and_compare", "evaluate_reflective"]
