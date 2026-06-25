from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_network_state import build_phase2_network_state
from src.storage.constraints import ConstraintBudgets
from src.storage.initial_placement import build_initial_feasible_placement
from src.storage.objective import ObjectiveWeights
from src.storage.placement_matrix import placement_to_dataframe, save_placement_matrix
from src.storage.reconfiguration import online_reconfigure
from src.storage.trigger import TriggerThresholds
from src.utils.config import ensure_project_dirs, load_yaml, validate_phase0_config
from src.utils.io import save_json
from src.utils.seed import set_seed


def _safe_dataset_name(dataset: str) -> str:
    return dataset.lower().replace("-", "_").replace(" ", "_")


def _load_phase2_state_from_outputs(config: Dict[str, Any], dataset: str) -> Dict[str, Any]:
    safe = _safe_dataset_name(dataset)
    matrix_dir = ROOT / config["paths"]["results_csv"] / "network"
    required = {
        "nodes": matrix_dir / f"{safe}_nodes.csv",
        "items": matrix_dir / f"{safe}_items_for_network.csv",
        "node_suitability": matrix_dir / f"{safe}_node_suitability.csv",
        "latency_ms": matrix_dir / f"{safe}_latency_ms.npy",
        "energy_j": matrix_dir / f"{safe}_energy_j.npy",
        "communication_kb": matrix_dir / f"{safe}_communication_kb.npy",
        "migration_cost": matrix_dir / f"{safe}_migration_cost.npy",
    }
    missing = [str(path) for path in required.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Run scripts/build_network_state.py first. Missing: " + ", ".join(missing))
    return {
        "nodes": pd.read_csv(required["nodes"]),
        "items": pd.read_csv(required["items"]),
        "node_suitability": pd.read_csv(required["node_suitability"]),
        "latency_ms": np.load(required["latency_ms"], allow_pickle=False),
        "energy_j": np.load(required["energy_j"], allow_pickle=False),
        "communication_kb": np.load(required["communication_kb"], allow_pickle=False),
        "migration_cost": np.load(required["migration_cost"], allow_pickle=False),
    }


def run_phase3_storage_optimizer(
    dataset: str,
    config_path: str | Path,
    node_count: int,
    storage_capacity_mb: float,
    data_generation_rate_mbps: float,
    max_items: Optional[int] = None,
    build_network: bool = False,
    seed: Optional[int] = None,
) -> Dict[str, object]:
    config = load_yaml(config_path)
    validate_phase0_config(config)
    ensure_project_dirs(config, base_dir=ROOT)
    seed_value = int(seed if seed is not None else config.get("project", {}).get("random_seed", 42))
    set_seed(seed_value)
    safe = _safe_dataset_name(dataset)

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
    state = _load_phase2_state_from_outputs(config, dataset)

    assumed = config["assumed_reproducibility_settings"]
    weights = ObjectiveWeights.from_config(assumed["objective_weights"])
    thresholds = TriggerThresholds.from_config(assumed["reconfiguration_thresholds"])

    items = state["items"].copy()
    if max_items is not None and max_items > 0:
        items = items.head(int(max_items)).copy()
        for key in ["latency_ms", "energy_j", "communication_kb", "migration_cost"]:
            state[key] = state[key][:, : len(items)]

    item_sizes = items["total_data_size_mb"].to_numpy(dtype=float)
    popularity = items["initial_popularity"].to_numpy(dtype=float)
    popularity = popularity / max(float(popularity.sum()), 1e-12)
    q = state["node_suitability"]["q_i"].to_numpy(dtype=float)
    n, m = state["latency_ms"].shape

    communication_budget = np.maximum(
        np.percentile(state["communication_kb"], 70, axis=1) * max(m, 1) * 2.5,
        state["communication_kb"].mean() * max(m, 1),
    )
    budgets = ConstraintBudgets(
        storage_capacity_mb=state["nodes"]["storage_capacity_mb"].to_numpy(dtype=float),
        required_replication=np.full(m, int(assumed["storage"]["default_replication_level"]), dtype=int),
        remaining_energy_j=state["nodes"]["residual_energy_j"].to_numpy(dtype=float),
        communication_budget_kb=communication_budget.astype(float),
        migration_budget=float(state["migration_cost"].sum() * float(assumed["migration"]["budget_fraction_per_round"])),
    )

    initial = build_initial_feasible_placement(
        item_sizes_mb=item_sizes,
        required_replication=budgets.required_replication,
        popularity=popularity,
        node_suitability=q,
        latency_ms=state["latency_ms"],
        energy_j=state["energy_j"],
        communication_kb=state["communication_kb"],
        migration_cost=state["migration_cost"],
        budgets=budgets,
        weights=weights,
    )

    # Deterministic synthetic update until Phase 4 provides real FL popularity.
    rng = np.random.default_rng(seed_value)
    demand_shift = rng.normal(loc=0.0, scale=0.15, size=m)
    current_popularity = np.maximum(popularity * (1.0 + demand_shift), 1e-12)
    current_popularity = current_popularity / current_popularity.sum()
    reconfigured = online_reconfigure(
        previous_x=initial.x,
        item_sizes_mb=item_sizes,
        required_replication=budgets.required_replication,
        previous_popularity=popularity,
        current_popularity=current_popularity,
        node_suitability=q,
        latency_ms=state["latency_ms"],
        energy_j=state["energy_j"],
        communication_kb=state["communication_kb"],
        migration_cost=state["migration_cost"],
        budgets=budgets,
        weights=weights,
        thresholds=thresholds,
        max_items_to_scan=min(m, 25),
    )

    results_csv = ROOT / config["paths"]["results_csv"] / "storage"
    results_json = ROOT / config["paths"]["results_json"]
    results_csv.mkdir(parents=True, exist_ok=True)
    results_json.mkdir(parents=True, exist_ok=True)
    placement_path = save_placement_matrix(reconfigured.x, results_csv / f"{safe}_phase3_final_placement.npy")
    placement_to_dataframe(reconfigured.x).to_csv(results_csv / f"{safe}_phase3_final_placement.csv", index=False)

    summary = {
        "dataset": dataset,
        "phase": 3,
        "scenario": {
            "node_count": int(node_count),
            "storage_capacity_mb": float(storage_capacity_mb),
            "data_generation_rate_mbps": float(data_generation_rate_mbps),
            "max_items": int(max_items) if max_items is not None else None,
            "seed": int(seed_value),
        },
        "initial": {
            "objective": initial.objective_value,
            "feasibility": initial.feasibility,
            "breakdown": initial.breakdown,
            "metadata": initial.metadata,
        },
        "online_reconfiguration": {
            "triggered": reconfigured.triggered,
            "trigger_report": reconfigured.trigger_report,
            "accepted_migrations": reconfigured.accepted_migrations,
            "attempted_migrations": reconfigured.attempted_migrations,
            "final_objective": reconfigured.final_objective,
            "feasibility": reconfigured.feasibility,
            "breakdown": reconfigured.breakdown,
            "metadata": reconfigured.metadata,
        },
        "outputs": {
            "final_placement_npy": placement_path,
            "final_placement_csv": str(results_csv / f"{safe}_phase3_final_placement.csv"),
        },
    }
    save_json(summary, results_json / f"{safe}_phase3_storage_summary.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 initial placement and online reconfiguration.")
    parser.add_argument("--dataset", required=True, choices=["ton_iot", "iot23", "TON_IoT", "IoT-23"])
    parser.add_argument("--config", default="configs/article_config.yaml")
    parser.add_argument("--node-count", type=int, default=50)
    parser.add_argument("--storage-capacity", type=float, default=100.0)
    parser.add_argument("--data-generation-rate", type=float, default=1.0)
    parser.add_argument("--max-items", type=int, default=100)
    parser.add_argument("--build-network", action="store_true", help="Build Phase 2 network matrices before running Phase 3.")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    summary = run_phase3_storage_optimizer(
        dataset=args.dataset,
        config_path=args.config,
        node_count=args.node_count,
        storage_capacity_mb=args.storage_capacity,
        data_generation_rate_mbps=args.data_generation_rate,
        max_items=args.max_items,
        build_network=args.build_network,
        seed=args.seed,
    )
    print(json.dumps(summary["online_reconfiguration"], indent=2))


if __name__ == "__main__":
    main()
