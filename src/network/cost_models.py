from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from src.network.node import validate_node_frame
from src.network.topology import compute_distance_matrix, compute_hop_proxy_matrix


@dataclass(frozen=True)
class CostModelConfig:
    omega_residual_energy: float = 0.30
    omega_link_quality: float = 0.30
    omega_inverse_workload: float = 0.25
    omega_availability: float = 0.15
    latency_base_ms: float = 3.0
    propagation_ms_per_100m: float = 0.28
    processing_ms_per_mb_at_1000_mips: float = 1.6
    congestion_latency_weight: float = 22.0
    tx_energy_j_per_mb: float = 0.055
    rx_energy_j_per_mb: float = 0.035
    processing_energy_j_per_mb: float = 0.020
    storage_energy_j_per_mb: float = 0.006
    communication_overhead_factor: float = 1.0
    migration_cost_factor: float = 1.25


@dataclass
class NetworkCostState:
    nodes: pd.DataFrame
    item_metadata: pd.DataFrame
    node_suitability: pd.DataFrame
    latency_ms: np.ndarray
    energy_j: np.ndarray
    communication_kb: np.ndarray
    migration_cost: np.ndarray
    distance_m: np.ndarray
    hop_proxy: np.ndarray
    metadata: Dict[str, object]

    def validate(self) -> None:
        validate_node_frame(self.nodes)
        n = len(self.nodes)
        m = len(self.item_metadata)
        for name, matrix in [
            ("latency_ms", self.latency_ms),
            ("energy_j", self.energy_j),
            ("communication_kb", self.communication_kb),
            ("migration_cost", self.migration_cost),
        ]:
            if matrix.shape != (n, m):
                raise ValueError(f"{name} has shape {matrix.shape}, expected {(n, m)}")
            if not np.isfinite(matrix).all():
                raise ValueError(f"{name} contains non-finite values.")
            if (matrix < 0).any():
                raise ValueError(f"{name} contains negative values.")


def normalize_series(values: pd.Series, higher_is_better: bool = True) -> pd.Series:
    """Min-max normalize a numeric series to [0, 1]."""
    numeric = pd.to_numeric(values, errors="coerce").astype(float)
    if numeric.isna().all():
        out = pd.Series(np.zeros(len(numeric)), index=values.index, dtype=float)
    else:
        numeric = numeric.fillna(float(numeric.median()))
        min_v = float(numeric.min())
        max_v = float(numeric.max())
        if abs(max_v - min_v) < 1e-12:
            out = pd.Series(np.ones(len(numeric)), index=values.index, dtype=float)
        else:
            out = (numeric - min_v) / (max_v - min_v)
    if not higher_is_better:
        out = 1.0 - out
    return out.clip(0.0, 1.0)


def compute_node_suitability(nodes: pd.DataFrame, config: CostModelConfig) -> pd.DataFrame:
    """Compute q_i using the article's suitability equation.

    q_i = w1 Ebar_i + w2 Lbar_i + w3 (1 - Wbar_i) + w4 Abar_i
    """
    validate_node_frame(nodes)
    weights = np.array(
        [
            config.omega_residual_energy,
            config.omega_link_quality,
            config.omega_inverse_workload,
            config.omega_availability,
        ],
        dtype=float,
    )
    if (weights < 0).any():
        raise ValueError("Node suitability weights must be non-negative.")
    weight_sum = weights.sum()
    if abs(weight_sum - 1.0) > 1e-6:
        raise ValueError(f"Node suitability weights must sum to 1.0; got {weight_sum}")

    out = nodes[["node_id"]].copy()
    out["E_bar"] = normalize_series(nodes["residual_energy_j"], higher_is_better=True)
    out["L_bar"] = pd.to_numeric(nodes["link_quality"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    out["W_bar"] = pd.to_numeric(nodes["workload"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    out["A_bar"] = pd.to_numeric(nodes["availability"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    out["q_i"] = (
        config.omega_residual_energy * out["E_bar"]
        + config.omega_link_quality * out["L_bar"]
        + config.omega_inverse_workload * (1.0 - out["W_bar"])
        + config.omega_availability * out["A_bar"]
    ).clip(0.0, 1.0)
    return out


def complete_item_metadata(item_metadata: Optional[pd.DataFrame], max_items: Optional[int] = None) -> pd.DataFrame:
    """Create a robust item metadata table with item size and popularity."""
    if item_metadata is None or item_metadata.empty:
        count = int(max_items or 30)
        rng = np.random.default_rng(42)
        out = pd.DataFrame(
            {
                "item_id": np.arange(count, dtype=np.int64),
                "total_data_size_mb": rng.uniform(0.5, 5.0, size=count),
                "mean_generation_rate_mbps": rng.uniform(0.5, 3.0, size=count),
                "initial_popularity": np.ones(count, dtype=float) / float(count),
                "active_node_count": rng.integers(1, 5, size=count),
            }
        )
    else:
        out = item_metadata.copy()
        if "item_id" not in out.columns:
            out["item_id"] = np.arange(len(out), dtype=np.int64)
        out["item_id"] = pd.to_numeric(out["item_id"], errors="coerce").fillna(0).astype(int)
        out = out.sort_values("item_id").groupby("item_id", as_index=False).first()
        if max_items is not None and max_items > 0:
            out = out.head(int(max_items)).copy()

    if "total_data_size_mb" not in out.columns:
        if "data_size_mb" in out.columns:
            out["total_data_size_mb"] = out["data_size_mb"]
        else:
            out["total_data_size_mb"] = 1.0
    if "mean_generation_rate_mbps" not in out.columns:
        out["mean_generation_rate_mbps"] = 1.0
    if "initial_popularity" not in out.columns:
        if "record_count" in out.columns and out["record_count"].sum() > 0:
            out["initial_popularity"] = out["record_count"] / out["record_count"].sum()
        else:
            out["initial_popularity"] = 1.0 / max(len(out), 1)
    if "active_node_count" not in out.columns:
        out["active_node_count"] = 1

    out["total_data_size_mb"] = pd.to_numeric(out["total_data_size_mb"], errors="coerce").fillna(1.0).clip(lower=0.001)
    out["mean_generation_rate_mbps"] = pd.to_numeric(out["mean_generation_rate_mbps"], errors="coerce").fillna(1.0).clip(lower=0.001)
    out["initial_popularity"] = pd.to_numeric(out["initial_popularity"], errors="coerce").fillna(0.0).clip(lower=0.0)
    pop_sum = float(out["initial_popularity"].sum())
    if pop_sum <= 0:
        out["initial_popularity"] = 1.0 / max(len(out), 1)
    else:
        out["initial_popularity"] = out["initial_popularity"] / pop_sum
    out["active_node_count"] = pd.to_numeric(out["active_node_count"], errors="coerce").fillna(1).clip(lower=1)
    return out.sort_values("item_id").reset_index(drop=True)


def compute_cost_matrices(
    nodes: pd.DataFrame,
    item_metadata: pd.DataFrame,
    config: CostModelConfig,
) -> NetworkCostState:
    """Compute T_ij, E_ij, C_ij, and M_ij matrices.

    T_ij: access latency in milliseconds.
    E_ij: storage/processing/communication energy cost in joules.
    C_ij: communication overhead in kilobytes.
    M_ij: migration cost proxy used by online reconfiguration.
    """
    validate_node_frame(nodes)
    items = complete_item_metadata(item_metadata)
    n = len(nodes)
    m = len(items)
    distance_m = compute_distance_matrix(nodes)
    hop_proxy = compute_hop_proxy_matrix(nodes, distance_matrix=distance_m)

    # A node-to-item distance proxy. Each item is assigned a deterministic
    # preferred source node, then all candidate hosts are scored by distance to it.
    source_node_idx = (items["item_id"].to_numpy(dtype=int) % n).astype(int)
    host_distance = distance_m[:, source_node_idx]  # shape (N, M)
    host_hops = hop_proxy[:, source_node_idx]

    size_mb = items["total_data_size_mb"].to_numpy(dtype=float)[None, :]
    item_rate = items["mean_generation_rate_mbps"].to_numpy(dtype=float)[None, :]
    item_popularity = items["initial_popularity"].to_numpy(dtype=float)[None, :]

    link_quality = nodes["link_quality"].to_numpy(dtype=float)[:, None].clip(0.05, 1.0)
    workload = nodes["workload"].to_numpy(dtype=float)[:, None].clip(0.0, 1.0)
    processing_mips = nodes["processing_power_mips"].to_numpy(dtype=float)[:, None].clip(1.0, None)
    node_rate = nodes["data_generation_rate_mbps"].to_numpy(dtype=float)[:, None].clip(0.001, None)

    latency_ms = (
        config.latency_base_ms
        + config.propagation_ms_per_100m * (host_distance / 100.0)
        + config.processing_ms_per_mb_at_1000_mips * size_mb * (1000.0 / processing_mips)
        + config.congestion_latency_weight * workload * (node_rate / np.maximum(link_quality * 10.0, 1e-6))
        + 0.25 * host_hops
        + 2.0 * item_popularity
    )
    latency_ms = np.maximum(latency_ms, 0.001)

    tx_energy = config.tx_energy_j_per_mb * size_mb * host_hops / link_quality
    rx_energy = config.rx_energy_j_per_mb * size_mb
    processing_energy = config.processing_energy_j_per_mb * size_mb * (1.0 + workload)
    storage_energy = config.storage_energy_j_per_mb * size_mb
    energy_j = np.maximum(tx_energy + rx_energy + processing_energy + storage_energy, 0.0001)

    communication_kb = (
        size_mb * 1024.0 * config.communication_overhead_factor * (1.0 + workload) * host_hops / link_quality
    )
    communication_kb = np.maximum(communication_kb, 0.001)

    migration_cost = config.migration_cost_factor * (0.55 * communication_kb + 0.45 * latency_ms)
    migration_cost = np.maximum(migration_cost, 0.001)

    q = compute_node_suitability(nodes, config)
    state = NetworkCostState(
        nodes=nodes.copy().reset_index(drop=True),
        item_metadata=items,
        node_suitability=q,
        latency_ms=latency_ms.astype(float),
        energy_j=energy_j.astype(float),
        communication_kb=communication_kb.astype(float),
        migration_cost=migration_cost.astype(float),
        distance_m=distance_m.astype(float),
        hop_proxy=hop_proxy.astype(float),
        metadata={
            "node_count": int(n),
            "data_item_count": int(m),
            "latency_unit": "ms",
            "energy_unit": "joule",
            "communication_unit": "KB",
            "migration_unit": "weighted_cost_proxy",
            "mean_latency_ms": float(np.mean(latency_ms)),
            "mean_energy_j": float(np.mean(energy_j)),
            "mean_communication_kb": float(np.mean(communication_kb)),
            "mean_migration_cost": float(np.mean(migration_cost)),
        },
    )
    state.validate()
    return state


def save_network_cost_state(state: NetworkCostState, output_dir: str | Path, dataset_name: str) -> Dict[str, str]:
    """Save network state and matrices to CSV/NPY outputs."""
    state.validate()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    safe = dataset_name.lower().replace("-", "_").replace(" ", "_")

    paths = {
        "nodes": str(output_dir / f"{safe}_nodes.csv"),
        "items": str(output_dir / f"{safe}_items_for_network.csv"),
        "node_suitability": str(output_dir / f"{safe}_node_suitability.csv"),
        "latency_ms": str(output_dir / f"{safe}_latency_ms.npy"),
        "energy_j": str(output_dir / f"{safe}_energy_j.npy"),
        "communication_kb": str(output_dir / f"{safe}_communication_kb.npy"),
        "migration_cost": str(output_dir / f"{safe}_migration_cost.npy"),
        "distance_m": str(output_dir / f"{safe}_distance_m.npy"),
        "hop_proxy": str(output_dir / f"{safe}_hop_proxy.npy"),
        "summary": str(output_dir / f"{safe}_phase2_network_summary.json"),
    }
    state.nodes.to_csv(paths["nodes"], index=False)
    state.item_metadata.to_csv(paths["items"], index=False)
    state.node_suitability.to_csv(paths["node_suitability"], index=False)
    np.save(paths["latency_ms"], state.latency_ms)
    np.save(paths["energy_j"], state.energy_j)
    np.save(paths["communication_kb"], state.communication_kb)
    np.save(paths["migration_cost"], state.migration_cost)
    np.save(paths["distance_m"], state.distance_m)
    np.save(paths["hop_proxy"], state.hop_proxy)

    import json

    with open(paths["summary"], "w", encoding="utf-8") as f:
        json.dump(state.metadata, f, indent=2)
    return paths
