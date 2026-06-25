from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.network.node import complete_node_indicators, validate_node_frame


@dataclass(frozen=True)
class TopologyConfig:
    node_count: int
    storage_capacity_mb: float
    data_generation_rate_mbps: float
    min_energy_j: float = 180.0
    max_energy_j: float = 500.0
    min_processing_mips: float = 400.0
    max_processing_mips: float = 2500.0
    area_width_m: float = 1000.0
    area_height_m: float = 1000.0
    edge_fraction: float = 0.20
    fog_fraction: float = 0.10


def _assign_node_types(node_count: int, edge_fraction: float, fog_fraction: float, rng: np.random.Generator) -> np.ndarray:
    probs = np.array([max(0.0, 1.0 - edge_fraction - fog_fraction), edge_fraction, fog_fraction], dtype=float)
    probs = probs / probs.sum()
    return rng.choice(np.array(["iot", "edge", "fog"]), size=node_count, p=probs)


def generate_node_table(
    node_indicators: Optional[pd.DataFrame],
    config: TopologyConfig,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a heterogeneous IoT/edge/fog node table.

    The generated columns are the network-side state required by the article's
    objective terms: capacity, residual energy, workload, link quality, and
    availability. Existing Phase 1 indicators are reused when available.
    """
    rng = np.random.default_rng(seed)
    indicators = complete_node_indicators(node_indicators=node_indicators, node_count=config.node_count, rng=rng)

    nodes = pd.DataFrame({"node_id": np.arange(config.node_count, dtype=np.int64)})
    nodes["node_type"] = _assign_node_types(config.node_count, config.edge_fraction, config.fog_fraction, rng)

    # Edge and fog nodes receive higher capacities and processing power.
    type_capacity_multiplier = nodes["node_type"].map({"iot": 1.0, "edge": 2.0, "fog": 4.0}).astype(float)
    type_compute_multiplier = nodes["node_type"].map({"iot": 1.0, "edge": 2.5, "fog": 5.0}).astype(float)
    type_energy_multiplier = nodes["node_type"].map({"iot": 1.0, "edge": 1.8, "fog": 2.5}).astype(float)

    storage_noise = rng.uniform(0.85, 1.15, size=config.node_count)
    nodes["storage_capacity_mb"] = np.maximum(1.0, config.storage_capacity_mb * type_capacity_multiplier * storage_noise)

    energy_norm = indicators["estimated_residual_energy"].to_numpy(dtype=float)
    nodes["residual_energy_j"] = (
        config.min_energy_j + energy_norm * (config.max_energy_j - config.min_energy_j)
    ) * type_energy_multiplier
    nodes["processing_power_mips"] = rng.uniform(
        config.min_processing_mips,
        config.max_processing_mips,
        size=config.node_count,
    ) * type_compute_multiplier
    nodes["link_quality"] = indicators["estimated_link_quality"].to_numpy(dtype=float).clip(0.05, 1.0)
    nodes["workload"] = indicators["workload"].to_numpy(dtype=float).clip(0.0, 1.0)
    nodes["availability"] = indicators["estimated_availability"].to_numpy(dtype=float).clip(0.0, 1.0)

    # The scenario rate should affect the network globally, while Phase 1 rates
    # preserve node-to-node heterogeneity.
    local_rates = indicators["mean_generation_rate_mbps"].to_numpy(dtype=float)
    denom = max(float(np.nanmean(local_rates)), 1e-9)
    normalized_rate_factor = np.clip(local_rates / denom, 0.25, 4.0)
    nodes["data_generation_rate_mbps"] = np.maximum(0.01, config.data_generation_rate_mbps * normalized_rate_factor)

    nodes["x"] = rng.uniform(0.0, config.area_width_m, size=config.node_count)
    nodes["y"] = rng.uniform(0.0, config.area_height_m, size=config.node_count)

    nodes = nodes.sort_values("node_id").reset_index(drop=True)
    validate_node_frame(nodes)
    return nodes


def compute_distance_matrix(nodes: pd.DataFrame) -> np.ndarray:
    """Pairwise Euclidean distance matrix in meters."""
    validate_node_frame(nodes)
    coords = nodes[["x", "y"]].to_numpy(dtype=float)
    diff = coords[:, None, :] - coords[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=2))


def compute_hop_proxy_matrix(nodes: pd.DataFrame, distance_matrix: Optional[np.ndarray] = None) -> np.ndarray:
    """Estimate a simple hop-count proxy from distance and node layer.

    This is not a network emulator. It is a deterministic engineering proxy used
    later by latency and communication-cost equations.
    """
    if distance_matrix is None:
        distance_matrix = compute_distance_matrix(nodes)
    node_type = nodes["node_type"].to_numpy()
    layer_bonus = np.where(node_type == "fog", 0.75, np.where(node_type == "edge", 0.90, 1.10))
    base_hops = 1.0 + np.ceil(distance_matrix / 250.0)
    return np.maximum(1.0, base_hops * layer_bonus[:, None])


def summarize_topology(nodes: pd.DataFrame) -> Dict[str, object]:
    validate_node_frame(nodes)
    return {
        "node_count": int(len(nodes)),
        "node_type_counts": {str(k): int(v) for k, v in nodes["node_type"].value_counts().to_dict().items()},
        "mean_storage_capacity_mb": float(nodes["storage_capacity_mb"].mean()),
        "mean_residual_energy_j": float(nodes["residual_energy_j"].mean()),
        "mean_link_quality": float(nodes["link_quality"].mean()),
        "mean_workload": float(nodes["workload"].mean()),
        "mean_availability": float(nodes["availability"].mean()),
        "mean_data_generation_rate_mbps": float(nodes["data_generation_rate_mbps"].mean()),
    }
