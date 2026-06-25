from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.network.cost_models import CostModelConfig, compute_cost_matrices
from src.network.topology import TopologyConfig, generate_node_table
from src.storage.constraints import ConstraintBudgets
from src.storage.initial_placement import build_initial_feasible_placement
from src.storage.objective import ObjectiveWeights
from src.storage.reconfiguration import online_reconfigure
from src.storage.trigger import TriggerThresholds
from src.utils.config import ensure_project_dirs, load_yaml, validate_phase0_config
from src.utils.io import save_json
from src.utils.seed import set_seed


def _build_demo_item_table(item_count: int = 12) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    popularity = rng.uniform(0.1, 1.0, size=item_count)
    popularity = popularity / popularity.sum()
    return pd.DataFrame(
        {
            "item_id": np.arange(item_count, dtype=np.int64),
            "total_data_size_mb": rng.uniform(0.5, 2.5, size=item_count),
            "mean_generation_rate_mbps": rng.uniform(0.5, 2.5, size=item_count),
            "initial_popularity": popularity,
            "active_node_count": rng.integers(1, 4, size=item_count),
        }
    )


def run_phase3_check(config_path: str | Path) -> Dict[str, Any]:
    config = load_yaml(config_path)
    validate_phase0_config(config)
    ensure_project_dirs(config, base_dir=ROOT)
    seed = int(config.get("project", {}).get("random_seed", 42))
    set_seed(seed)

    assumed = config["assumed_reproducibility_settings"]
    obj_weights = ObjectiveWeights.from_config(assumed["objective_weights"])
    thresholds = TriggerThresholds.from_config(assumed["reconfiguration_thresholds"])
    omega = assumed["node_suitability_weights"]

    nodes = generate_node_table(
        node_indicators=None,
        config=TopologyConfig(node_count=20, storage_capacity_mb=20.0, data_generation_rate_mbps=1.0),
        seed=seed,
    )
    items = _build_demo_item_table(item_count=12)
    cost_state = compute_cost_matrices(
        nodes=nodes,
        item_metadata=items,
        config=CostModelConfig(
            omega_residual_energy=float(omega["omega_residual_energy"]),
            omega_link_quality=float(omega["omega_link_quality"]),
            omega_inverse_workload=float(omega["omega_inverse_workload"]),
            omega_availability=float(omega["omega_availability"]),
        ),
    )

    item_sizes = cost_state.item_metadata["total_data_size_mb"].to_numpy(dtype=float)
    popularity = cost_state.item_metadata["initial_popularity"].to_numpy(dtype=float)
    q = cost_state.node_suitability["q_i"].to_numpy(dtype=float)
    n, m = cost_state.latency_ms.shape
    budgets = ConstraintBudgets(
        storage_capacity_mb=cost_state.nodes["storage_capacity_mb"].to_numpy(dtype=float),
        required_replication=np.full(m, int(assumed["storage"]["default_replication_level"]), dtype=int),
        remaining_energy_j=cost_state.nodes["residual_energy_j"].to_numpy(dtype=float),
        communication_budget_kb=np.full(n, max(float(cost_state.communication_kb.mean()) * m * 3.0, 1e5), dtype=float),
        migration_budget=float(cost_state.migration_cost.sum() * assumed["migration"]["budget_fraction_per_round"]),
    )

    initial = build_initial_feasible_placement(
        item_sizes_mb=item_sizes,
        required_replication=budgets.required_replication,
        popularity=popularity,
        node_suitability=q,
        latency_ms=cost_state.latency_ms,
        energy_j=cost_state.energy_j,
        communication_kb=cost_state.communication_kb,
        migration_cost=cost_state.migration_cost,
        budgets=budgets,
        weights=obj_weights,
    )

    current_pop = popularity.copy()
    # Force a small but clear popularity profile shift to test the trigger path.
    current_pop = np.roll(current_pop, 1)
    current_pop = current_pop / current_pop.sum()
    reconf = online_reconfigure(
        previous_x=initial.x,
        item_sizes_mb=item_sizes,
        required_replication=budgets.required_replication,
        previous_popularity=popularity,
        current_popularity=current_pop,
        node_suitability=q,
        latency_ms=cost_state.latency_ms,
        energy_j=cost_state.energy_j,
        communication_kb=cost_state.communication_kb,
        migration_cost=cost_state.migration_cost,
        budgets=budgets,
        weights=obj_weights,
        thresholds=thresholds,
        max_items_to_scan=6,
    )

    summary = {
        "phase": 3,
        "status": "passed",
        "initial_objective": initial.objective_value,
        "initial_feasible": initial.feasibility["all_feasible"],
        "reconfiguration_triggered": reconf.triggered,
        "accepted_migrations": reconf.accepted_migrations,
        "attempted_migrations": reconf.attempted_migrations,
        "final_objective": reconf.final_objective,
        "final_feasible": reconf.feasibility["all_feasible"],
        "node_count": int(n),
        "item_count": int(m),
    }
    save_json(summary, ROOT / config["paths"]["results_json"] / "phase3_check_summary.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 storage-optimizer smoke check.")
    parser.add_argument("--config", default="configs/article_config.yaml")
    args = parser.parse_args()
    summary = run_phase3_check(args.config)
    print(json.dumps(summary, indent=2))
    if not summary["initial_feasible"] or not summary["final_feasible"]:
        raise SystemExit("Phase 3 feasibility check failed.")
    print("Phase 3 check passed.")


if __name__ == "__main__":
    main()
