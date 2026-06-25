from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from src.network.node import validate_node_frame


@dataclass(frozen=True)
class StateUpdateConfig:
    energy_decay_per_round: float = 0.006
    workload_noise_std: float = 0.035
    link_noise_std: float = 0.025
    availability_noise_std: float = 0.015
    min_energy_fraction: float = 0.02


def update_node_states(
    nodes: pd.DataFrame,
    round_idx: int,
    config: Optional[StateUpdateConfig] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Update dynamic node states for one FL/storage round.

    This models practical IoT dynamics needed by the article: residual energy,
    workload, link quality, and availability change over time, which later affects
    suitability q_i and reconfiguration decisions.
    """
    validate_node_frame(nodes)
    cfg = config or StateUpdateConfig()
    rng = np.random.default_rng(seed + int(round_idx))
    out = nodes.copy().reset_index(drop=True)

    workload = out["workload"].to_numpy(dtype=float)
    link = out["link_quality"].to_numpy(dtype=float)
    availability = out["availability"].to_numpy(dtype=float)
    rate = out["data_generation_rate_mbps"].to_numpy(dtype=float)
    rate_factor = rate / max(float(np.mean(rate)), 1e-9)

    workload = np.clip(workload + rng.normal(0.0, cfg.workload_noise_std, size=len(out)) + 0.012 * (rate_factor - 1.0), 0.0, 1.0)
    link = np.clip(link + rng.normal(0.0, cfg.link_noise_std, size=len(out)) - 0.010 * workload, 0.05, 1.0)
    availability = np.clip(
        availability + rng.normal(0.0, cfg.availability_noise_std, size=len(out)) + 0.020 * link - 0.018 * workload,
        0.0,
        1.0,
    )

    consumption = cfg.energy_decay_per_round * (0.50 + workload + 0.20 * rate_factor) * out["residual_energy_j"].to_numpy(dtype=float)
    energy = np.maximum(out["residual_energy_j"].to_numpy(dtype=float) - consumption, cfg.min_energy_fraction)

    out["workload"] = workload
    out["link_quality"] = link
    out["availability"] = availability
    out["residual_energy_j"] = energy
    validate_node_frame(out)
    return out


def apply_scenario_rate(nodes: pd.DataFrame, data_generation_rate_mbps: float) -> pd.DataFrame:
    """Scale node rates to a scenario-level data generation rate."""
    validate_node_frame(nodes)
    if data_generation_rate_mbps <= 0:
        raise ValueError("data_generation_rate_mbps must be positive.")
    out = nodes.copy()
    current_mean = max(float(out["data_generation_rate_mbps"].mean()), 1e-9)
    out["data_generation_rate_mbps"] = out["data_generation_rate_mbps"] / current_mean * float(data_generation_rate_mbps)
    return out


def apply_scenario_storage_capacity(nodes: pd.DataFrame, storage_capacity_mb: float) -> pd.DataFrame:
    """Scale node capacities to a scenario-level storage capacity."""
    validate_node_frame(nodes)
    if storage_capacity_mb <= 0:
        raise ValueError("storage_capacity_mb must be positive.")
    out = nodes.copy()
    current_mean = max(float(out["storage_capacity_mb"].mean()), 1e-9)
    out["storage_capacity_mb"] = out["storage_capacity_mb"] / current_mean * float(storage_capacity_mb)
    return out
