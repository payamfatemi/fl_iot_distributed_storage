from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.prepare_data import run_phase1
from scripts.build_network_state import build_phase2_network_state
from src.federated.client import make_clients
from src.federated.model import DemandPredictionModel
from src.federated.popularity import build_federated_training_table
from src.federated.server import FederatedServer
from src.utils.config import ensure_project_dirs, load_yaml, validate_phase0_config
from src.utils.io import save_json
from src.utils.seed import set_seed


def _safe_dataset_name(dataset: str) -> str:
    return dataset.lower().replace("-", "_").replace(" ", "_")


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_required_table(path: Path, message: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(message + f" Missing: {path}")
    return pd.read_csv(path)


def _load_node_status(config: Dict[str, Any], safe: str) -> pd.DataFrame:
    network_dir = ROOT / config["paths"]["results_csv"] / "network"
    nodes_path = network_dir / f"{safe}_nodes.csv"
    q_path = network_dir / f"{safe}_node_suitability.csv"
    if nodes_path.exists() and q_path.exists():
        nodes = pd.read_csv(nodes_path)
        q = pd.read_csv(q_path)
        return nodes.merge(q[["node_id", "q_i"]], on="node_id", how="left")
    return pd.DataFrame()


def run_phase4_federated_learning(
    dataset: str,
    config_path: str | Path,
    node_count: int,
    storage_capacity_mb: float,
    data_generation_rate_mbps: float,
    max_items: Optional[int] = None,
    rounds: Optional[int] = None,
    prepare_data: bool = False,
    build_network: bool = False,
    synthetic_smoke: bool = False,
    seed: Optional[int] = None,
) -> Dict[str, object]:
    config = load_yaml(config_path)
    validate_phase0_config(config)
    ensure_project_dirs(config, base_dir=ROOT)
    seed_value = int(seed if seed is not None else config.get("project", {}).get("random_seed", 42))
    set_seed(seed_value)

    safe = _safe_dataset_name(dataset)
    processed_dir = ROOT / config["paths"]["processed"]
    results_csv = ROOT / config["paths"]["results_csv"] / "federated"
    results_json = ROOT / config["paths"]["results_json"]
    models_dir = ROOT / config["paths"]["models"]
    checkpoints_dir = ROOT / config["paths"]["checkpoints"]
    for path in [results_csv, results_json, models_dir, checkpoints_dir]:
        path.mkdir(parents=True, exist_ok=True)

    if prepare_data:
        # Reuse the Phase 1 runner with the same article split and node/data-item construction.
        phase1_args = argparse.Namespace(
            config=str(config_path),
            dataset=dataset,
            raw_dir=None,
            max_samples=None,
            node_count=int(node_count),
            max_items=max_items,
            node_strategy="hash",
            seed=seed_value,
            synthetic_smoke=bool(synthetic_smoke),
        )
        run_phase1(phase1_args)

    if build_network:
        build_phase2_network_state(
            dataset=dataset,
            config_path=config_path,
            node_count=node_count,
            storage_capacity_mb=storage_capacity_mb,
            data_generation_rate_mbps=data_generation_rate_mbps,
            max_items=max_items,
            seed=seed_value,
        )

    node_item = _load_required_table(
        processed_dir / f"{safe}_node_item_demand.csv",
        "Run scripts/prepare_data.py first or pass --prepare-data.",
    )
    node_indicators = _load_required_table(
        processed_dir / f"{safe}_node_indicators.csv",
        "Run scripts/prepare_data.py first or pass --prepare-data.",
    )
    item_metadata = _load_required_table(
        processed_dir / f"{safe}_data_items.csv",
        "Run scripts/prepare_data.py first or pass --prepare-data.",
    )
    if max_items is not None and max_items > 0:
        allowed = set(item_metadata.sort_values("item_id").head(int(max_items))["item_id"].astype(int).tolist())
        node_item = node_item[node_item["item_id"].astype(int).isin(allowed)].copy()
        item_metadata = item_metadata[item_metadata["item_id"].astype(int).isin(allowed)].copy()

    fed_table = build_federated_training_table(node_item, node_indicators, item_metadata)
    node_status = _load_node_status(config, safe)
    clients = make_clients(
        training_table=fed_table.table,
        feature_columns=fed_table.feature_columns,
        target_column=fed_table.target_column,
        item_ids=fed_table.item_ids,
        node_status=node_status,
    )
    if not clients:
        raise RuntimeError("No FL clients were created from the node-item demand table.")

    assumed = config["assumed_reproducibility_settings"]["federated_learning"]
    fixed_fl = config["article_fixed_settings"]["federated_learning"]
    rounds_value = int(rounds if rounds is not None else assumed["rounds"])
    model = DemandPredictionModel.initialize(feature_count=len(fed_table.feature_columns), seed=seed_value)

    # Initial p_j comes from Phase 1 item metadata. If some item IDs are missing, fallback to uniform.
    item_meta_indexed = item_metadata.copy()
    item_meta_indexed["item_id"] = item_meta_indexed["item_id"].astype(int)
    pop_map = item_meta_indexed.groupby("item_id")["initial_popularity"].first().to_dict() if "initial_popularity" in item_meta_indexed.columns else {}
    initial_popularity = np.asarray([float(pop_map.get(int(item), 1.0)) for item in fed_table.item_ids], dtype=float)
    initial_popularity = initial_popularity / max(float(initial_popularity.sum()), 1e-12)

    node_suitability = pd.DataFrame()
    if not node_status.empty and "q_i" in node_status.columns:
        node_suitability = node_status[["node_id", "q_i"]].copy()

    server = FederatedServer(
        model=model,
        clients=clients,
        item_ids=fed_table.item_ids,
        node_suitability=node_suitability,
        participation_ratio=float(assumed["client_participation_ratio"]),
        local_epochs=int(assumed["local_epochs"]),
        batch_size=int(assumed["batch_size"]),
        learning_rate=float(assumed["learning_rate"]),
        aggregation=str(fixed_fl.get("aggregation", "FedAvg")),
        seed=seed_value,
    )
    result = server.run(rounds=rounds_value, initial_popularity=initial_popularity)

    model_path = models_dir / f"{safe}_phase4_global_demand_model.npz"
    result.final_model.save_npz(model_path)
    checkpoint_path = checkpoints_dir / f"{safe}_phase4_final_checkpoint.npz"
    np.savez(
        checkpoint_path,
        weights=result.final_model.weights,
        bias=np.asarray([result.final_model.bias], dtype=float),
        final_popularity=result.final_popularity,
        popularity_history=result.popularity_history,
        item_ids=np.asarray(fed_table.item_ids, dtype=int),
    )
    # Save checksum files for reproducible artifact verification.
    for p in [model_path, checkpoint_path]:
        p.with_suffix(p.suffix + ".md5").write_text(_md5(p), encoding="utf-8")

    logs_path = results_csv / f"{safe}_phase4_round_logs.csv"
    popularity_path = results_csv / f"{safe}_phase4_popularity_history.csv"
    final_pop_path = results_csv / f"{safe}_phase4_final_popularity.csv"
    result.round_logs.to_csv(logs_path, index=False)
    pd.DataFrame(result.popularity_history, columns=[f"item_{item}" for item in fed_table.item_ids]).to_csv(popularity_path, index=False)
    pd.DataFrame({"item_id": fed_table.item_ids, "p_j": result.final_popularity}).to_csv(final_pop_path, index=False)

    summary = {
        "dataset": dataset,
        "phase": 4,
        "scenario": {
            "node_count": int(node_count),
            "storage_capacity_mb": float(storage_capacity_mb),
            "data_generation_rate_mbps": float(data_generation_rate_mbps),
            "max_items": int(max_items) if max_items is not None else None,
            "seed": int(seed_value),
        },
        "federated_learning": result.metadata,
        "training_table": fed_table.metadata,
        "client_count": int(len(clients)),
        "eligible_client_count": int(sum(client.is_eligible() for client in clients)),
        "outputs": {
            "round_logs_csv": str(logs_path),
            "popularity_history_csv": str(popularity_path),
            "final_popularity_csv": str(final_pop_path),
            "global_model_npz": str(model_path),
            "global_model_md5": str(model_path.with_suffix(model_path.suffix + ".md5")),
            "final_checkpoint_npz": str(checkpoint_path),
            "final_checkpoint_md5": str(checkpoint_path.with_suffix(checkpoint_path.suffix + ".md5")),
        },
    }
    save_json(summary, results_json / f"{safe}_phase4_federated_summary.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 federated demand prediction with FedAvg.")
    parser.add_argument("--dataset", required=True, choices=["ton_iot", "iot23", "TON_IoT", "IoT-23"])
    parser.add_argument("--config", default="configs/article_config.yaml")
    parser.add_argument("--node-count", type=int, default=50)
    parser.add_argument("--storage-capacity", type=float, default=100.0)
    parser.add_argument("--data-generation-rate", type=float, default=1.0)
    parser.add_argument("--max-items", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--prepare-data", action="store_true", help="Run Phase 1 data preparation before FL.")
    parser.add_argument("--build-network", action="store_true", help="Run Phase 2 network state before FL client selection.")
    parser.add_argument("--synthetic-smoke", action="store_true", help="Use synthetic data if raw dataset files are absent.")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    summary = run_phase4_federated_learning(
        dataset=args.dataset,
        config_path=args.config,
        node_count=args.node_count,
        storage_capacity_mb=args.storage_capacity,
        data_generation_rate_mbps=args.data_generation_rate,
        max_items=args.max_items,
        rounds=args.rounds,
        prepare_data=args.prepare_data,
        build_network=args.build_network,
        synthetic_smoke=args.synthetic_smoke,
        seed=args.seed,
    )
    print(json.dumps(summary["federated_learning"], indent=2))


if __name__ == "__main__":
    main()
