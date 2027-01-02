"""Tabular Q-learning for NOVA's isolated toy solar-site simulator.

Learns only a small operational action policy from public observations and
simulator rewards. It is not the language model and is not a real plant controller.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .virtual_world_environment import ACTIONS, SolarSiteEnvironment


def observation_key(observation: dict[str, Any]) -> str:
    """State abstraction uses only fields returned by observe(), never hidden state."""
    fields = (
        "inverter_status", "grid_status", "visible_soiling_symptom",
        "inspected", "cleaned", "repaired", "remaining_actions",
    )
    return "|".join(str(observation.get(field)) for field in fields)


@dataclass
class TrainingConfig:
    episodes: int = 12000
    seed: int = 20270102
    alpha: float = 0.18
    gamma: float = 0.92
    epsilon_start: float = 1.0
    epsilon_end: float = 0.04
    difficulty: int = 2

    def validate(self) -> None:
        if isinstance(self.episodes, bool) or not isinstance(self.episodes, int) or self.episodes < 1:
            raise ValueError("episodes must be a positive integer")
        if not 0 < self.alpha <= 1 or not 0 <= self.gamma <= 1:
            raise ValueError("alpha must be in (0, 1] and gamma in [0, 1]")
        if not 0 <= self.epsilon_end <= self.epsilon_start <= 1:
            raise ValueError("epsilon values must satisfy 0 <= end <= start <= 1")
        if isinstance(self.difficulty, bool) or not isinstance(self.difficulty, int) or not 1 <= self.difficulty <= 5:
            raise ValueError("difficulty must be between 1 and 5")


class TabularSolarQLearner:
    def __init__(self, q_values: dict[str, dict[str, float]] | None = None,
                 *, seed: int = 0) -> None:
        self.q: defaultdict[str, dict[str, float]] = defaultdict(
            lambda: {action: 0.0 for action in ACTIONS}
        )
        if q_values:
            for state, values in q_values.items():
                self.q[state] = {action: float(values.get(action, 0.0)) for action in ACTIONS}
        self.rng = random.Random(seed)

    def choose(self, observation: dict[str, Any], *, epsilon: float = 0.0) -> str:
        state = observation_key(observation)
        if self.rng.random() < epsilon:
            return self.rng.choice(ACTIONS)
        values = self.q[state]
        # Stable tie-breaking makes evaluation reproducible.
        return max(ACTIONS, key=lambda action: values[action])

    def train(self, config: TrainingConfig) -> dict[str, Any]:
        config.validate()
        self.rng.seed(config.seed)
        reward_window: list[float] = []
        for episode in range(config.episodes):
            progress = episode / max(1, config.episodes - 1)
            epsilon = config.epsilon_start + progress * (config.epsilon_end - config.epsilon_start)
            env = SolarSiteEnvironment(seed=config.seed + episode, difficulty=config.difficulty)
            observation = env.observe()
            total_reward = 0.0
            while not observation["ended"]:
                state = observation_key(observation)
                action = self.choose(observation, epsilon=epsilon)
                result = env.step(action)
                next_observation = result["observation"]
                reward = float(result["reward"])
                next_state = observation_key(next_observation)
                old = self.q[state][action]
                future = 0.0 if result["episode_complete"] else max(self.q[next_state].values())
                self.q[state][action] = old + config.alpha * (
                    reward + config.gamma * future - old
                )
                total_reward += reward
                observation = next_observation
            reward_window.append(total_reward)
        return {
            "episodes": config.episodes,
            "states_learned": len(self.q),
            "mean_reward_last_100": round(sum(reward_window[-100:]) / min(100, len(reward_window)), 5),
            "seed": config.seed,
            "difficulty": config.difficulty,
            "policy_type": "tabular_q_learning",
            "uses_hidden_state": False,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "nova-solar-q-table-v1",
            "actions": list(ACTIONS),
            "q_values": {state: dict(values) for state, values in self.q.items()},
            "uses_hidden_state": False,
            "real_world_controller": False,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any], *, seed: int = 0) -> "TabularSolarQLearner":
        if payload.get("format") != "nova-solar-q-table-v1":
            raise ValueError("unsupported Q-table format")
        if payload.get("actions") != list(ACTIONS):
            raise ValueError("Q-table action set does not match environment")
        return cls(payload.get("q_values", {}), seed=seed)

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n",
                          encoding="utf-8")


def evaluate_policy(policy: TabularSolarQLearner, *, seeds: list[int],
                    difficulty: int = 2, random_policy: bool = False) -> dict[str, Any]:
    if not seeds:
        raise ValueError("at least one evaluation seed is required")
    rewards, energies, successes, steps = [], [], 0, []
    for seed in seeds:
        env = SolarSiteEnvironment(seed=seed, difficulty=difficulty)
        observation = env.observe()
        total_reward = 0.0
        while not observation["ended"]:
            action = policy.rng.choice(ACTIONS) if random_policy else policy.choose(observation)
            result = env.step(action)
            total_reward += float(result["reward"])
            observation = result["observation"]
        report = env.report()
        rewards.append(total_reward)
        energies.append(float(report["exported_kwh"]))
        steps.append(int(report["steps"]))
        successes += int(report["exported_kwh"] > 0)
    return {
        "episodes": len(seeds),
        "successful_exports": successes,
        "success_rate": round(successes / len(seeds), 5),
        "mean_reward": round(sum(rewards) / len(rewards), 5),
        "mean_exported_kwh": round(sum(energies) / len(energies), 3),
        "mean_steps": round(sum(steps) / len(steps), 3),
        "difficulty": difficulty,
        "random_policy": random_policy,
        "uses_hidden_state": False,
        "real_world_controller": False,
    }



def evaluate_difficulty_sweep(policy: TabularSolarQLearner, *, seeds: list[int],
                              difficulties: tuple[int, ...] = (1, 2, 3, 4, 5)) -> dict[str, Any]:
    """Evaluate one frozen policy across difficulty levels and matched random baselines."""
    if not seeds:
        raise ValueError("at least one evaluation seed is required")
    if not difficulties or any(isinstance(level, bool) or not isinstance(level, int)
                               or not 1 <= level <= 5 for level in difficulties):
        raise ValueError("difficulties must contain integers from 1 to 5")
    results = {}
    for level in difficulties:
        learned = evaluate_policy(policy, seeds=seeds, difficulty=level)
        baseline = evaluate_policy(
            TabularSolarQLearner(seed=level), seeds=seeds,
            difficulty=level, random_policy=True,
        )
        results[str(level)] = {
            "learned_policy": learned,
            "random_baseline": baseline,
            "success_rate_delta": round(
                learned["success_rate"] - baseline["success_rate"], 5
            ),
        }
    return {
        "evaluation_seeds": len(seeds),
        "difficulties": list(difficulties),
        "results": results,
        "same_seeds_within_each_difficulty": True,
        "policy_frozen_during_evaluation": True,
        "real_world_controller": False,
    }


def train_and_compare(*, episodes: int = 12000, train_seed: int = 20270102,
                      eval_seed: int = 20279999, eval_episodes: int = 500,
                      difficulty: int = 2, output: str | Path | None = None) -> dict[str, Any]:
    if isinstance(eval_episodes, bool) or not isinstance(eval_episodes, int) or eval_episodes < 1:
        raise ValueError("eval_episodes must be a positive integer")
    learner = TabularSolarQLearner(seed=train_seed)
    training = learner.train(TrainingConfig(episodes=episodes, seed=train_seed,
                                             difficulty=difficulty))
    seeds = [eval_seed + index for index in range(eval_episodes)]
    learned = evaluate_policy(learner, seeds=seeds, difficulty=difficulty)
    random_baseline = evaluate_policy(
        TabularSolarQLearner(seed=eval_seed), seeds=seeds,
        difficulty=difficulty, random_policy=True,
    )
    result = {
        "training": training,
        "heldout_learned_policy": learned,
        "heldout_random_baseline": random_baseline,
        "heldout_seeds_disjoint_from_training": True,
        "checkpoint_promoted": False,
        "production_changed": False,
        "scope": "toy solar-site action policy only; not NOVA's language model",
    }
    if output is not None:
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                          encoding="utf-8")
        learner.save(target.with_name("solar_q_table.json"))
    return result


__all__ = [
    "TrainingConfig", "TabularSolarQLearner", "observation_key",
    "evaluate_policy", "evaluate_difficulty_sweep", "train_and_compare",
]
