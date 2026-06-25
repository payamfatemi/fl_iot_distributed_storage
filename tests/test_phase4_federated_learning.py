from __future__ import annotations

import numpy as np
import pandas as pd

from src.federated.client import make_clients
from src.federated.fedavg import aggregate_parameters
from src.federated.model import DemandPredictionModel
from src.federated.popularity import build_federated_training_table, compute_global_popularity
from src.federated.server import FederatedServer


class _FakeUpdate:
    def __init__(self, num_samples, parameters):
        self.num_samples = num_samples
        self.parameters = parameters
        self.p_hat_by_item = {}


def _toy_tables():
    node_item = pd.DataFrame(
        {
            "node_id": [0, 0, 1, 1, 2, 2],
            "item_id": [0, 1, 1, 2, 0, 2],
            "record_count": [30, 10, 20, 10, 5, 15],
            "p_hat_ij": [0.75, 0.25, 0.67, 0.33, 0.25, 0.75],
            "data_size_mb": [3, 1, 2, 1, 0.5, 1.5],
            "generation_rate_mbps": [1.4, 0.7, 1.2, 0.8, 0.6, 1.1],
        }
    )
    indicators = pd.DataFrame(
        {
            "node_id": [0, 1, 2],
            "access_frequency": [1.0, 0.8, 0.5],
            "workload": [0.4, 0.5, 0.3],
            "estimated_residual_energy": [0.8, 0.7, 0.9],
            "estimated_link_quality": [0.9, 0.8, 0.95],
            "estimated_availability": [0.95, 0.90, 0.98],
            "estimated_communication_cost_kb": [50, 45, 35],
        }
    )
    items = pd.DataFrame(
        {
            "item_id": [0, 1, 2],
            "initial_popularity": [0.4, 0.35, 0.25],
            "active_node_count": [2, 2, 2],
        }
    )
    return node_item, indicators, items


def test_demand_model_train_and_predict():
    model = DemandPredictionModel.initialize(feature_count=3, seed=1)
    x = np.array([[0.0, 0.2, 0.3], [1.0, 0.5, 0.8], [0.4, 0.4, 0.4]], dtype=float)
    y = np.array([0.1, 0.8, 0.4], dtype=float)
    before = model.mse_loss(x, y)
    hist = model.train_local(x, y, epochs=3, batch_size=2, learning_rate=0.05, seed=1)
    after = model.mse_loss(x, y)
    assert hist["samples"] == 3
    assert np.isfinite(after)
    assert after <= before + 0.05


def test_fedavg_weighted_parameters():
    updates = [
        _FakeUpdate(1, {"weights": np.array([1.0, 2.0]), "bias": np.array([1.0])}),
        _FakeUpdate(3, {"weights": np.array([3.0, 4.0]), "bias": np.array([5.0])}),
    ]
    agg = aggregate_parameters(updates)
    assert np.allclose(agg["weights"], np.array([2.5, 3.5]))
    assert np.allclose(agg["bias"], np.array([4.0]))


def test_training_table_and_clients():
    node_item, indicators, items = _toy_tables()
    fed_table = build_federated_training_table(node_item, indicators, items)
    clients = make_clients(fed_table.table, fed_table.feature_columns, fed_table.target_column, fed_table.item_ids)
    assert fed_table.metadata["feature_count"] > 0
    assert len(clients) == 3
    assert all(client.is_eligible() for client in clients)


def test_global_popularity_from_client_updates():
    class U:
        def __init__(self, n, p):
            self.num_samples = n
            self.p_hat_by_item = p
    popularity = compute_global_popularity([U(10, {0: 0.8, 1: 0.2}), U(30, {0: 0.2, 1: 0.8})], [0, 1])
    assert np.isclose(popularity.sum(), 1.0)
    assert popularity[1] > popularity[0]


def test_federated_server_runs_rounds():
    node_item, indicators, items = _toy_tables()
    fed_table = build_federated_training_table(node_item, indicators, items)
    clients = make_clients(fed_table.table, fed_table.feature_columns, fed_table.target_column, fed_table.item_ids)
    model = DemandPredictionModel.initialize(feature_count=len(fed_table.feature_columns), seed=42)
    server = FederatedServer(model, clients, fed_table.item_ids, participation_ratio=0.67, local_epochs=1, batch_size=4, learning_rate=0.01)
    initial_pop = items.sort_values("item_id")["initial_popularity"].to_numpy(dtype=float)
    result = server.run(rounds=2, initial_popularity=initial_pop)
    assert result.final_popularity.shape == (3,)
    assert np.isclose(result.final_popularity.sum(), 1.0)
    assert len(result.round_logs) == 2
    assert result.metadata["total_communication_cost_kb"] > 0
