from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass(frozen=True)
class TriggerThresholds:
    """Thresholds tau_p and tau_c from the online reconfiguration rule."""

    tau_popularity: float = 0.10
    tau_cost: float = 0.05

    def validate(self) -> None:
        if self.tau_popularity < 0:
            raise ValueError("tau_popularity must be non-negative.")
        if self.tau_cost < 0:
            raise ValueError("tau_cost must be non-negative.")

    @classmethod
    def from_config(cls, config: Dict[str, float]) -> "TriggerThresholds":
        out = cls(
            tau_popularity=float(config.get("tau_popularity", 0.10)),
            tau_cost=float(config.get("tau_cost", 0.05)),
        )
        out.validate()
        return out


def popularity_l1_change(current_popularity: np.ndarray, previous_popularity: np.ndarray) -> float:
    current = np.asarray(current_popularity, dtype=float)
    previous = np.asarray(previous_popularity, dtype=float)
    if current.shape != previous.shape:
        raise ValueError("current and previous popularity vectors must have the same shape.")
    if current.ndim != 1:
        raise ValueError("popularity vectors must be 1D.")
    return float(np.sum(np.abs(current - previous)))


def relative_cost_change(current_cost: float, previous_cost: float) -> float:
    prev = float(previous_cost)
    cur = float(current_cost)
    denom = max(abs(prev), 1e-12)
    return float(abs(prev - cur) / denom)


def should_reconfigure(
    current_popularity: np.ndarray,
    previous_popularity: np.ndarray,
    current_cost: float,
    previous_cost: float,
    thresholds: TriggerThresholds,
) -> Dict[str, object]:
    """Apply the article's trigger condition from Eq. (11)."""
    thresholds.validate()
    pop_change = popularity_l1_change(current_popularity, previous_popularity)
    cost_change = relative_cost_change(current_cost, previous_cost)
    triggered_by_popularity = bool(pop_change > thresholds.tau_popularity)
    triggered_by_cost = bool(cost_change > thresholds.tau_cost)
    return {
        "triggered": bool(triggered_by_popularity or triggered_by_cost),
        "triggered_by_popularity": triggered_by_popularity,
        "triggered_by_cost": triggered_by_cost,
        "popularity_l1_change": float(pop_change),
        "relative_cost_change": float(cost_change),
        "tau_popularity": float(thresholds.tau_popularity),
        "tau_cost": float(thresholds.tau_cost),
    }
