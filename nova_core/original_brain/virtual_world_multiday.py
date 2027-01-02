"""Seven-day solar operations world with weather, degradation and maintenance trade-offs.

Educational deterministic simulator only. It is not a plant controller, engineering
model, financial forecast, or safety-certified environment.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Any

ACTIONS = ("inspect", "clean_panels", "repair_inverter", "export_energy", "wait")


@dataclass
class MultiDayState:
    day: int
    capacity_kw: float
    inverter_health: float
    soiling_loss: float
    inverter_fault: bool
    grid_available: bool
    weather: list[float]
    cumulative_export_kwh: float = 0.0
    cumulative_reward: float = 0.0
    maintenance_cost: float = 0.0
    inspected: bool = False
    ended: bool = False


class MultiDaySolarWorld:
    """Seven-day world; one operational decision per day and persistent asset state."""

    horizon_days = 7

    def __init__(self, *, seed: int, difficulty: int = 1, stress_profile: str = "baseline") -> None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer")
        if isinstance(difficulty, bool) or not isinstance(difficulty, int) or not 1 <= difficulty <= 5:
            raise ValueError("difficulty must be between 1 and 5")
        allowed_profiles = {"baseline", "severe_weather", "prolonged_grid_outage", "repeated_inverter_faults", "compound_stress"}
        if stress_profile not in allowed_profiles:
            raise ValueError("unsupported stress profile")
        rng = random.Random(f"nova-multiday-v1:{seed}:{difficulty}")
        weather = [round(rng.uniform(0.25, 1.0), 3) for _ in range(self.horizon_days)]
        if stress_profile in {"severe_weather", "compound_stress"}:
            weather = [round(0.25 + 0.025 * (i % 3), 3) for i in range(self.horizon_days)]
        self.state = MultiDayState(
            day=1,
            capacity_kw=float(rng.randint(100, 500) * difficulty),
            inverter_health=round(rng.uniform(0.72, 1.0), 3),
            soiling_loss=round(rng.uniform(0.0, 0.14), 3),
            inverter_fault=(stress_profile in {"repeated_inverter_faults", "compound_stress"}) or rng.random() < (0.08 + 0.06 * difficulty),
            grid_available=False if stress_profile in {"prolonged_grid_outage", "compound_stress"} else rng.random() > 0.06,
            weather=weather,
        )
        self.seed = seed
        self.difficulty = difficulty
        self.stress_profile = stress_profile
        self._rng = random.Random(f"nova-multiday-events:{seed}:{difficulty}")
        self._inspection_reveals_fault = False

    def observe(self) -> dict[str, Any]:
        s = self.state
        return {
            "day": s.day,
            "days_remaining": max(0, self.horizon_days - s.day + 1),
            "capacity_kw": s.capacity_kw,
            "weather_today": s.weather[s.day - 1] if not s.ended else 0.0,
            "weather_tomorrow_forecast": s.weather[s.day] if s.day < self.horizon_days else 0.0,
            "inverter_health_band": "low" if s.inverter_health < 0.82 else "normal",
            "inverter_status": ("fault" if s.inverter_fault else "available") if s.inspected else "unknown",
            "grid_status": "available" if s.grid_available and s.inspected else ("unavailable" if not s.grid_available and s.inspected else "unknown"),
            "soiling_band": "high" if s.soiling_loss >= 0.07 else "low",
            "inspected": s.inspected,
            "cumulative_export_kwh": round(s.cumulative_export_kwh, 2),
            "maintenance_cost": round(s.maintenance_cost, 2),
            "ended": s.ended,
        }

    def step(self, action: str) -> dict[str, Any]:
        if self.state.ended:
            raise RuntimeError("campaign has ended")
        if action not in ACTIONS:
            raise ValueError("unsupported action")
        s = self.state
        weather_today = s.weather[s.day - 1]
        reward = -0.01
        energy = 0.0
        if action == "inspect":
            s.inspected = True
            reward += 0.015
            feedback = "Asset and grid inspection completed; fault and grid status are now visible."
        elif action == "clean_panels":
            if s.soiling_loss >= 0.035:
                cost = 8.0 * self.difficulty
                s.maintenance_cost += cost
                s.soiling_loss = max(0.0, s.soiling_loss - 0.09)
                reward -= cost / 1000.0
                reward += 0.035
                feedback = "Cleaning reduced persistent soiling; maintenance cost recorded."
            else:
                reward -= 0.025
                feedback = "Cleaning had little value because soiling was already low."
        elif action == "repair_inverter":
            if s.inverter_fault or s.inverter_health < 0.58:
                cost = 35.0 * self.difficulty
                s.maintenance_cost += cost
                s.inverter_fault = False
                s.inverter_health = min(1.0, s.inverter_health + 0.42)
                reward -= cost / 1000.0
                reward += 0.07
                feedback = "Repair restored inverter availability; maintenance cost recorded."
            else:
                reward -= 0.035
                feedback = "Preventive repair was unnecessary at the current health."
        elif action == "export_energy":
            if not s.inspected:
                reward -= 0.055
                feedback = "Inspection is required before export in this training world."
            elif not s.grid_available:
                reward -= 0.08
                feedback = "Grid unavailable; no energy exported."
            elif s.inverter_fault or s.inverter_health < 0.35:
                reward -= 0.08
                feedback = "Inverter condition prevents export."
            else:
                energy = s.capacity_kw * weather_today * 5.0 * (1.0 - s.soiling_loss) * s.inverter_health
                s.cumulative_export_kwh += energy
                # Normalized revenue proxy, not a tariff or actual cash flow.
                reward += min(0.18, energy / max(1.0, s.capacity_kw * 5.0) * 0.18)
                feedback = "Energy exported; simplified revenue proxy credited."
        else:
            reward -= 0.012
            feedback = "No intervention today; asset degradation and weather still evolve."
        # Persistent degradation and stochastic events advance after each day.
        s.inverter_health = max(0.2, s.inverter_health - (0.012 + 0.004 * self.difficulty))
        s.soiling_loss = min(0.35, s.soiling_loss + self._rng.uniform(0.004, 0.018))
        if self.stress_profile in {"repeated_inverter_faults", "compound_stress"}:
            s.inverter_fault = True
        elif self._rng.random() < 0.025 * self.difficulty:
            s.inverter_fault = True
        if self.stress_profile in {"prolonged_grid_outage", "compound_stress"}:
            s.grid_available = False
        elif self._rng.random() < 0.035:
            s.grid_available = not s.grid_available
        # In the deterministic repeated-fault stress scenario, expose the failed
        # repair outcome as explicit feedback so the learner can stop repeating it.
        if self.stress_profile in {"repeated_inverter_faults", "compound_stress"} and action == "repair_inverter":
            # The simulator's failed-repair feedback must agree with its reward.
            # Do not give positive learning credit for an intervention that
            # deterministically fails in this intentionally impossible scenario.
            reward = min(reward, -0.06)
            feedback = (
                "Recurring inverter fault returned after repair; another repair is not "
                "resolving the persistent fault in this scenario."
            )
        s.cumulative_reward += reward
        s.day += 1
        if s.day > self.horizon_days:
            s.ended = True
        return {
            "action": action,
            "reward": round(reward, 5),
            "energy_exported_kwh": round(energy, 3),
            "feedback": feedback,
            "observation": self.observe(),
            "episode_complete": s.ended,
        }

    def report(self) -> dict[str, Any]:
        s = self.state
        return {
            "days": self.horizon_days,
            "cumulative_export_kwh": round(s.cumulative_export_kwh, 3),
            "maintenance_cost": round(s.maintenance_cost, 2),
            "cumulative_reward": round(s.cumulative_reward, 5),
            "final_inverter_health": round(s.inverter_health, 3),
            "final_soiling_loss": round(s.soiling_loss, 3),
            "complete": s.ended,
            "seed_hash": hashlib.sha256(str(self.seed).encode()).hexdigest()[:12],
            "stress_profile": self.stress_profile,
            "real_world_controller": False,
            "warning": "Educational toy world only; not an engineering, financial, or plant-control model.",
        }


__all__ = ["ACTIONS", "MultiDaySolarWorld", "MultiDayState"]
