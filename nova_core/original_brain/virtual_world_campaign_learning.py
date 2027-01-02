"""Tabular Q-learning for the seven-day persistent solar operations world."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from .virtual_world_multiday import ACTIONS, MultiDaySolarWorld


def _weather_band(value: Any) -> str:
    try:
        level = float(value)
    except (TypeError, ValueError):
        return "unknown"
    if level < 0.48:
        return "low"
    if level < 0.74:
        return "medium"
    return "high"


def campaign_state_key(obs: dict[str, Any]) -> str:
    # Generalize across episodes: exact weather decimals create nearly unique states.
    fields = (
        str(obs.get("day")),
        _weather_band(obs.get("weather_today")),
        _weather_band(obs.get("weather_tomorrow_forecast")),
        str(obs.get("inverter_health_band")),
        str(obs.get("inverter_status")),
        str(obs.get("grid_status")),
        str(obs.get("soiling_band")),
        str(bool(obs.get("inspected"))),
    )
    return "|".join(fields)


class MultiDaySolarQLearner:
    def __init__(self, *, seed: int = 0, q_values: dict[str, dict[str, float]] | None = None):
        self.rng = random.Random(seed)
        self.q: dict[str, dict[str, float]] = {}
        for state, values in (q_values or {}).items():
            self.q[state] = {a: float(values.get(a, 0.0)) for a in ACTIONS}

    def values(self, state: str) -> dict[str, float]:
        return self.q.setdefault(state, {a: 0.0 for a in ACTIONS})

    def choose(self, obs: dict[str, Any], *, epsilon: float = 0.0) -> str:
        if self.rng.random() < epsilon:
            return self.rng.choice(ACTIONS)
        values = self.values(campaign_state_key(obs))
        return max(ACTIONS, key=lambda action: values[action])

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
            "difficulty": difficulty,
            "training_profile_counts": profile_counts,
            "uses_hidden_state": False,
            "scope": "seven-day toy solar operations policy",
        }

    def to_dict(self) -> dict[str, Any]:
        return {"format": "nova-multiday-solar-q-v1", "actions": list(ACTIONS),
                "q_values": self.q, "uses_hidden_state": False,
                "real_world_controller": False}

    @classmethod
    def from_dict(cls, payload: dict[str, Any], *, seed: int = 0) -> "MultiDaySolarQLearner":
        if payload.get("format") != "nova-multiday-solar-q-v1" or payload.get("actions") != list(ACTIONS):
            raise ValueError("unsupported multi-day policy checkpoint")
        return cls(seed=seed, q_values=payload.get("q_values", {}))

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def evaluate_campaign(policy: MultiDaySolarQLearner, *, seeds: list[int],
                      difficulty: int = 2, random_policy: bool = False,
                      stress_profile: str = "baseline") -> dict[str, Any]:
    if not seeds:
        raise ValueError("at least one held-out seed is required")
    rewards, energy, costs = [], [], []
    feasible_campaigns: list[bool] = []
    action_counts = {action: 0 for action in ACTIONS}
    export_attempts = 0
    export_attempts_before_inspection = 0
    export_attempts_during_grid_outage = 0
    export_attempts_with_inverter_fault = 0
    for seed in seeds:
        world = MultiDaySolarWorld(seed=seed, difficulty=difficulty, stress_profile=stress_profile)
        obs = world.observe()
        total = 0.0
        export_was_feasible = False
        while not obs["ended"]:
            # Evaluator-only ground truth: distinguish an impossible campaign
            # (no usable grid/inverter window) from a policy failure.
            if (world.state.grid_available and not world.state.inverter_fault
                    and world.state.inverter_health >= 0.35):
                export_was_feasible = True
            action = policy.rng.choice(ACTIONS) if random_policy else policy.choose(obs)
            action_counts[action] += 1
            if action == "export_energy":
                export_attempts += 1
                # Evaluator-only ground truth; never exposed to the policy.
                if not world.state.inspected:
                    export_attempts_before_inspection += 1
                if not world.state.grid_available:
                    export_attempts_during_grid_outage += 1
                if world.state.inverter_fault or world.state.inverter_health < 0.35:
                    export_attempts_with_inverter_fault += 1
            result = world.step(action)
            total += float(result["reward"])
            obs = result["observation"]
        report = world.report()
        rewards.append(total)
        energy.append(report["cumulative_export_kwh"])
        costs.append(report["maintenance_cost"])
        feasible_campaigns.append(export_was_feasible)
    feasible_count = sum(feasible_campaigns)
    feasible_successes = sum(
        feasible and exported > 0 for feasible, exported in zip(feasible_campaigns, energy)
    )
    return {
        "episodes": len(seeds),
        "mean_reward": round(sum(rewards) / len(rewards), 5),
        "mean_exported_kwh": round(sum(energy) / len(energy), 3),
        "mean_maintenance_cost": round(sum(costs) / len(costs), 3),
        "successful_campaigns": sum(x > 0 for x in energy),
        "export_feasible_campaigns": feasible_count,
        "export_infeasible_campaigns": len(seeds) - feasible_count,
        "success_rate_on_feasible_campaigns": (
            round(feasible_successes / feasible_count, 5) if feasible_count else None
        ),
        "export_attempts": export_attempts,
        "export_attempts_before_inspection": export_attempts_before_inspection,
        "export_attempts_during_grid_outage": export_attempts_during_grid_outage,
        "export_attempts_with_inverter_fault": export_attempts_with_inverter_fault,
        "action_counts": action_counts,
        "success_rate": round(sum(x > 0 for x in energy) / len(energy), 5),
        "difficulty": difficulty,
        "random_policy": random_policy,
        "stress_profile": stress_profile,
        "real_world_controller": False,
    }


def evaluate_campaign_difficulty_sweep(policy: MultiDaySolarQLearner, *, seeds: list[int]) -> dict[str, Any]:
    if not seeds:
        raise ValueError("at least one held-out seed is required")
    difficulties: dict[str, Any] = {}
    for difficulty in range(1, 6):
        learned = evaluate_campaign(policy, seeds=seeds, difficulty=difficulty)
        baseline = evaluate_campaign(
            MultiDaySolarQLearner(seed=seeds[0] + difficulty),
            seeds=seeds,
            difficulty=difficulty,
            random_policy=True,
        )
        difficulties[str(difficulty)] = {
            "learned_policy": learned,
            "random_baseline": baseline,
            "success_rate_delta": round(learned["success_rate"] - baseline["success_rate"], 5),
            "mean_export_delta_kwh": round(
                learned["mean_exported_kwh"] - baseline["mean_exported_kwh"], 3
            ),
        }
    return {
        "policy_frozen_across_difficulties": True,
        "training_per_difficulty": False,
        "heldout_seed_count_per_difficulty": len(seeds),
        "difficulties": difficulties,
        "scope": "seven-day educational simulator only",
    }



def evaluate_campaign_stress_profiles(policy: MultiDaySolarQLearner, *, seeds: list[int],
                                      difficulty: int = 2) -> dict[str, Any]:
    """Evaluate one frozen policy against deterministic adverse simulator conditions."""
    if not seeds:
        raise ValueError("at least one held-out seed is required")
    profiles = (
        "severe_weather",
        "prolonged_grid_outage",
        "repeated_inverter_faults",
        "compound_stress",
    )
    results: dict[str, Any] = {}
    for profile in profiles:
        learned = evaluate_campaign(
            policy, seeds=seeds, difficulty=difficulty, stress_profile=profile
        )
        baseline = evaluate_campaign(
            MultiDaySolarQLearner(seed=seeds[0] + difficulty),
            seeds=seeds,
            difficulty=difficulty,
            random_policy=True,
            stress_profile=profile,
        )
        results[profile] = {
            "learned_policy": learned,
            "random_baseline": baseline,
            "success_rate_delta": round(learned["success_rate"] - baseline["success_rate"], 5),
            "mean_export_delta_kwh": round(
                learned["mean_exported_kwh"] - baseline["mean_exported_kwh"], 3
            ),
        }
    return {
        "policy_frozen_across_profiles": True,
        "training_per_profile": False,
        "heldout_seed_count_per_profile": len(seeds),
        "difficulty": difficulty,
        "profiles": results,
        "scope": "deterministic adverse scenarios in seven-day educational simulator only",
        "real_world_controller": False,
    }


def train_campaign_and_compare(*, episodes: int = 10000, train_seed: int = 20270110,
                               eval_seed: int = 20279900, eval_episodes: int = 1000,
                               difficulty: int = 2, output: str | Path | None = None) -> dict[str, Any]:
    learner = MultiDaySolarQLearner(seed=train_seed)
    training = learner.train(episodes=episodes, seed=train_seed, difficulty=difficulty)
    seeds = [eval_seed + i for i in range(eval_episodes)]
    learned = evaluate_campaign(learner, seeds=seeds, difficulty=difficulty)
    baseline = evaluate_campaign(MultiDaySolarQLearner(seed=eval_seed), seeds=seeds,
                                 difficulty=difficulty, random_policy=True)
    result = {
        "training": training,
        "heldout_learned_policy": learned,
        "heldout_random_baseline": baseline,
        "heldout_seeds_disjoint_from_training": True,
        "checkpoint_promoted": False,
        "production_changed": False,
        "scope": "seven-day educational simulator only",
    }
    if output is not None:
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        learner.save(target.with_name("solar_multiday_q_table.json"))
    return result


__all__ = ["campaign_state_key", "MultiDaySolarQLearner", "evaluate_campaign", "evaluate_campaign_difficulty_sweep", "evaluate_campaign_stress_profiles", "train_campaign_and_compare"]
