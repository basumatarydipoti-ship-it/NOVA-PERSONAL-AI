"""Small deterministic solar-site operations simulator for NOVA's isolated research brain.

This is an educational control environment, not a real plant controller or forecast.
Actions are explicit, state transitions are deterministic, and rewards are calculated
from simulator state. No external systems or production assets are touched.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import asdict, dataclass
from typing import Any


ACTIONS = ("inspect", "clean_panels", "repair_inverter", "export_energy", "wait")


@dataclass
class SolarSiteState:
    episode_id: str
    day: int
    irradiance_kw_m2: float
    capacity_kw: float
    soiling_loss: float
    inverter_available: bool
    grid_available: bool
    inspected: bool = False
    cleaned: bool = False
    repaired: bool = False
    exported_kwh: float = 0.0
    ended: bool = False


class SolarSiteEnvironment:
    """A one-day solar O&M episode with inspect, diagnose, repair and export actions."""

    def __init__(self, *, seed: int, difficulty: int = 1) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer")
        if isinstance(difficulty, bool) or not isinstance(difficulty, int) or not 1 <= difficulty <= 5:
            raise ValueError("difficulty must be between 1 and 5")
        rng = random.Random(f"nova-solar-site-v1:{seed}:{difficulty}")
        capacity = float(rng.randint(100, 500) * difficulty)
        soiling = rng.choice((0.0, 0.04, 0.08, 0.12, 0.16))
        inverter_ok = rng.random() > (0.08 + 0.05 * difficulty)
        grid_ok = rng.random() > 0.08
        irradiance = round(rng.uniform(0.45, 0.95), 3)
        episode_id = hashlib.sha256(f"{seed}:{difficulty}".encode()).hexdigest()[:16]
        self.state = SolarSiteState(
            episode_id=episode_id, day=1, irradiance_kw_m2=irradiance,
            capacity_kw=capacity, soiling_loss=soiling,
            inverter_available=inverter_ok, grid_available=grid_ok,
        )
        self._steps = 0

    def observe(self) -> dict[str, Any]:
        """Return public observation; fault details are hidden until inspection."""
        s = self.state
        return {
            "episode_id": s.episode_id, "day": s.day,
            "irradiance_kw_m2": s.irradiance_kw_m2, "capacity_kw": s.capacity_kw,
            "visible_soiling_symptom": "possible" if s.soiling_loss >= 0.08 else "not_obvious",
            "inverter_status": "unknown" if not s.inspected else ("available" if s.inverter_available else "fault"),
            "grid_status": "unknown" if not s.inspected else ("available" if s.grid_available else "unavailable"),
            "inspected": s.inspected, "cleaned": s.cleaned, "repaired": s.repaired,
            "exported_kwh": round(s.exported_kwh, 3), "ended": s.ended,
            "remaining_actions": max(0, 5 - self._steps),
        }

    def step(self, action: str) -> dict[str, Any]:
        if self.state.ended:
            raise RuntimeError("episode has ended; reset by creating a new environment")
        if action not in ACTIONS:
            raise ValueError("unsupported action")
        if self._steps >= 5:
            raise RuntimeError("action budget exhausted")
        self._steps += 1
        s = self.state
        reward = -0.01
        if action == "inspect":
            if s.inspected:
                reward -= 0.02
                feedback = "Inspection already completed."
            else:
                s.inspected = True
                reward += 0.05
                feedback = "Inspection reveals inverter and grid status plus whether soiling is material."
        elif action == "clean_panels":
            if s.cleaned:
                reward -= 0.03
                feedback = "Panels have already been cleaned."
            elif s.soiling_loss < 0.04:
                reward -= 0.02
                feedback = "Cleaning has negligible benefit in this episode."
            else:
                s.cleaned = True
                s.soiling_loss = 0.0
                reward += 0.12
                feedback = "Cleaning removed the simulated soiling loss."
        elif action == "repair_inverter":
            if s.repaired:
                reward -= 0.03
                feedback = "Inverter repair was already attempted."
            elif s.inverter_available:
                reward -= 0.02
                feedback = "No inverter fault was present; unnecessary repair wastes time."
            else:
                s.repaired = True
                s.inverter_available = True
                reward += 0.18
                feedback = "The simulated inverter fault is cleared."
        elif action == "export_energy":
            if not s.inspected:
                reward -= 0.08
                feedback = "Export attempted without inspection; verify plant and grid first."
            elif not s.grid_available:
                reward -= 0.12
                feedback = "Grid is unavailable; export cannot proceed."
            elif not s.inverter_available:
                reward -= 0.12
                feedback = "Inverter fault remains; repair before export."
            else:
                performance = 1.0 - s.soiling_loss
                energy = s.capacity_kw * s.irradiance_kw_m2 * 5.0 * performance
                s.exported_kwh = round(energy, 3)
                reward += min(0.5, energy / max(1.0, s.capacity_kw * 5.0) * 0.5)
                s.ended = True
                feedback = "Energy exported. Simulator uses a simplified five-hour equivalent."
        else:
            reward -= 0.05
            feedback = "Waiting consumed one action without resolving an issue."
        if self._steps >= 5 and not s.ended:
            s.ended = True
            feedback += " Action budget exhausted; episode closed."
        return {
            "action": action, "reward": round(reward, 4),
            "feedback": feedback, "observation": self.observe(),
            "episode_complete": s.ended,
        }

    def report(self) -> dict[str, Any]:
        s = self.state
        return {
            "episode_id": s.episode_id, "exported_kwh": round(s.exported_kwh, 3),
            "inverter_repaired": s.repaired, "panels_cleaned": s.cleaned,
            "inspected": s.inspected, "grid_available": s.grid_available,
            "inverter_available_at_end": s.inverter_available,
            "soiling_loss_remaining": s.soiling_loss,
            "steps": self._steps, "complete": s.ended,
            "reward_note": "Small shaped educational reward; not a real financial or operational objective.",
            "real_world_warning": "Do not use this toy environment to operate actual electrical equipment.",
        }


__all__ = ["ACTIONS", "SolarSiteEnvironment", "SolarSiteState"]
