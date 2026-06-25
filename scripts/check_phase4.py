from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.federated.client import make_clients
from src.federated.model import DemandPredictionModel
from src.federated.popularity import build_federated_training_table
from src.federated.server import FederatedServer
from src.utils.config import ensure_project_dirs, load_yaml, validate_phase0_config
from src.utils.seed import set_seed


def _toy_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    node_item = pd.DataFrame(
        {
            "node_id": [0, 0, 1, 1, 2, 2, 3, 3],
            "item_id": [0, 1, 1, 2, 2, 3, 0, 3],
            "record_count": [20, 10, 15, 10, 12, 18, 16, 8],
            "p_hat_ij": [0.67, 0.33, 0.60, 0.40, 0.40, 0.60, 0.67, 0.33],
            "data_size_mb": [2.0, 1.0, 1.5, 1.0, 1.2, 1.8, 1.6, 0.8],
            "generation_rate_mbps": [1.2, 0.8, 1.1, 0.9, 1.0, 1.4, 1.2, 0.7],
        }
    )
    node_indicators = pd.DataFrame(
        {
            "node_id": [0, 1, 2, 3],
            "access_frequency": [0.9, 0.7, 0.6, 0.5],
            "workload": [0.4, 0.5, 0.45, 0.35],
            "estimated_residual_energy": [0.8, 0.75, 0.7, 0.85],
            "estimated_link_quality": [0.9, 0.8, 0.75, 0.85],
            "estimated_availability": [0.95, 0.9, 0.88, 0.92],
            "estimated_communication_cost_kb": [40, 45, 42, 38],
        }
    )
    item_meta = pd.DataFrame(
        {
            "item_id": [0, 1, 2, 3],
            "initial_popularity": [0.30, 0.25, 0.25, 0.20],
            "active_node_count": [2, 2, 2, 2],
            "total_data_size_mb": [3.6, 2.5, 2.2, 2.6],
            "mean_generation_rate_mbps": [1.2, 0.95, 0.95, 1.05],
        }
    )
    return node_item, node_indicators, item_meta


def run_check(config_path: str) -> None:
    config = load_yaml(config_path)
    validate_phase0_config(config)
    ensure_project_dirs(config, base_dir=ROOT)
    seed = int(config["project"].get("random_seed", 42))
    set_seed(seed)
    node_item, node_indicators, item_meta = _toy_tables()
    fed_table = build_federated_training_table(node_item, node_indicators, item_meta)
    clients = make_clients(fed_table.table, fed_table.feature_columns, fed_table.target_column, fed_table.item_ids)
    model = DemandPredictionModel.initialize(feature_count=len(fed_table.feature_columns), seed=seed)
    fl_cfg = config["assumed_reproducibility_settings"]["federated_learning"]
    server = FederatedServer(
        model=model,
        clients=clients,
        item_ids=fed_table.item_ids,
        participation_ratio=float(fl_cfg["client_participation_ratio"]),
        local_epochs=1,
        batch_size=int(fl_cfg["batch_size"]),
        learning_rate=float(fl_cfg["learning_rate"]),
        aggregation=str(fl_cfg["aggregation"] if "aggregation" in fl_cfg else config["article_fixed_settings"]["federated_learning"]["aggregation"]),
        seed=seed,
    )
    initial_popularity = item_meta.sort_values("item_id")["initial_popularity"].to_numpy(dtype=float)
    result = server.run(rounds=3, initial_popularity=initial_popularity)
    assert result.final_popularity.shape == (4,)
    assert np.isclose(result.final_popularity.sum(), 1.0)
    assert len(result.round_logs) == 3
    assert result.metadata["total_communication_cost_kb"] > 0.0
    print("Phase 4 check passed.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Check Phase 4 federated learning module.")
    parser.add_argument("--config", default="configs/article_config.yaml")
    args = parser.parse_args()
    run_check(args.config)


if __name__ == "__main__":
    main()
