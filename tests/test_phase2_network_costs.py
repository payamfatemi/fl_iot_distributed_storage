from __future__ import annotations

import numpy as np
import pandas as pd

from src.network.cost_models import CostModelConfig, compute_cost_matrices, compute_node_suitability
from src.network.state_update import update_node_states
from src.network.topology import TopologyConfig, generate_node_table


def _indicators(node_count: int = 8) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "node_id": np.arange(node_count),
            "access_frequency": np.linspace(0.1, 0.8, node_count),
            "workload": np.linspace(0.1, 0.7, node_count),
            "estimated_residual_energy": np.linspace(0.9, 0.4, node_count),
            "estimated_link_quality": np.linspace(0.95, 0.55, node_count),
            "estimated_availability": np.linspace(0.98, 0.75, node_count),
            "mean_generation_rate_mbps": np.linspace(0.5, 2.0, node_count),
            "total_data_size_mb": np.linspace(1.0, 10.0, node_count),
        }
    )


def _items(item_count: int = 5) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "item_id": np.arange(item_count),
            "total_data_size_mb": np.linspace(0.5, 3.0, item_count),
            "mean_generation_rate_mbps": np.linspace(0.5, 1.5, item_count),
            "initial_popularity": np.ones(item_count) / item_count,
            "active_node_count": np.arange(1, item_count + 1),
        }
    )


def test_generate_node_table_has_expected_columns_and_ranges() -> None:
    nodes = generate_node_table(
        node_indicators=_indicators(8),
        config=TopologyConfig(node_count=8, storage_capacity_mb=100.0, data_generation_rate_mbps=1.0),
        seed=7,
    )
    assert len(nodes) == 8
    assert nodes["node_id"].is_unique
    assert (nodes["storage_capacity_mb"] > 0).all()
    assert nodes["link_quality"].between(0, 1).all()
    assert nodes["workload"].between(0, 1).all()
    assert nodes["availability"].between(0, 1).all()


def test_node_suitability_matches_bounds() -> None:
    nodes = generate_node_table(
        node_indicators=_indicators(8),
        config=TopologyConfig(node_count=8, storage_capacity_mb=100.0, data_generation_rate_mbps=1.0),
        seed=7,
    )
    q = compute_node_suitability(nodes, CostModelConfig())
    assert set(["node_id", "E_bar", "L_bar", "W_bar", "A_bar", "q_i"]).issubset(q.columns)
    assert q["q_i"].between(0, 1).all()


def test_cost_matrices_have_expected_shape_and_positive_values() -> None:
    nodes = generate_node_table(
        node_indicators=_indicators(8),
        config=TopologyConfig(node_count=8, storage_capacity_mb=100.0, data_generation_rate_mbps=1.0),
        seed=7,
    )
    state = compute_cost_matrices(nodes=nodes, item_metadata=_items(5), config=CostModelConfig())
    state.validate()
    assert state.latency_ms.shape == (8, 5)
    assert state.energy_j.shape == (8, 5)
    assert state.communication_kb.shape == (8, 5)
    assert state.migration_cost.shape == (8, 5)
    assert np.all(state.latency_ms > 0)
    assert np.all(state.energy_j > 0)
    assert np.all(state.communication_kb > 0)
    assert np.all(state.migration_cost > 0)


def test_update_node_states_preserves_valid_ranges() -> None:
    nodes = generate_node_table(
        node_indicators=_indicators(8),
        config=TopologyConfig(node_count=8, storage_capacity_mb=100.0, data_generation_rate_mbps=1.0),
        seed=7,
    )
    updated = update_node_states(nodes, round_idx=1, seed=7)
    assert len(updated) == len(nodes)
    assert updated["link_quality"].between(0.05, 1.0).all()
    assert updated["workload"].between(0.0, 1.0).all()
    assert updated["availability"].between(0.0, 1.0).all()
    assert (updated["residual_energy_j"] >= 0).all()
