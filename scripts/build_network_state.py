from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.network.cost_models import CostModelConfig, compute_cost_matrices, save_network_cost_state
from src.network.topology import TopologyConfig, generate_node_table, summarize_topology
from src.utils.config import ensure_project_dirs, load_yaml, validate_phase0_config
from src.utils.io import save_json
from src.utils.seed import set_seed


def _safe_dataset_name(dataset: str) -> str:
    return dataset.lower().replace("-", "_").replace(" ", "_")


def _read_optional_csv(path: Path) -> Optional[pd.DataFrame]:
    if path.exists():
        return pd.read_csv(path)
    return None


def _config_float(config: Dict[str, Any], dotted: str, default: float) -> float:
    cur: Any = config
    for key in dotted.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return float(default)
        cur = cur[key]
    return float(cur)


def build_phase2_network_state(
    dataset: str,
    config_path: str | Path,
    node_count: int,
    storage_capacity_mb: float,
    data_generation_rate_mbps: float,
    max_items: Optional[int] = None,
    seed: Optional[int] = None,
) -> Dict[str, object]:
    config = load_yaml(config_path)
    validate_phase0_config(config)
    ensure_project_dirs(config, base_dir=ROOT)
    seed_value = int(seed if seed is not None else config.get("project", {}).get("random_seed", 42))
    set_seed(seed_value)

    safe = _safe_dataset_name(dataset)
    processed_dir = ROOT / config["paths"]["processed"]
    results_json_dir = ROOT / config["paths"]["results_json"]
    results_csv_dir = ROOT / config["paths"]["results_csv"]
    results_json_dir.mkdir(parents=True, exist_ok=True)
    results_csv_dir.mkdir(parents=True, exist_ok=True)

    node_indicators = _read_optional_csv(processed_dir / f"{safe}_node_indicators.csv")
    item_metadata = _read_optional_csv(processed_dir / f"{safe}_data_items.csv")

    topo_cfg = TopologyConfig(
        node_count=int(node_count),
        storage_capacity_mb=float(storage_capacity_mb),
        data_generation_rate_mbps=float(data_generation_rate_mbps),
    )
    nodes = generate_node_table(node_indicators=node_indicators, config=topo_cfg, seed=seed_value)

    assumed = config["assumed_reproducibility_settings"]
    omega = assumed["node_suitability_weights"]
    cost_cfg = CostModelConfig(
        omega_residual_energy=float(omega["omega_residual_energy"]),
        omega_link_quality=float(omega["omega_link_quality"]),
        omega_inverse_workload=float(omega["omega_inverse_workload"]),
        omega_availability=float(omega["omega_availability"]),
    )
    state = compute_cost_matrices(nodes=nodes, item_metadata=item_metadata, config=cost_cfg)
    if max_items is not None and max_items > 0 and state.item_metadata.shape[0] > max_items:
        # Recompute using a truncated item table; useful for quick smoke checks.
        state = compute_cost_matrices(nodes=nodes, item_metadata=state.item_metadata.head(int(max_items)), config=cost_cfg)

    matrix_dir = results_csv_dir / "network"
    paths = save_network_cost_state(state, output_dir=matrix_dir, dataset_name=safe)

    summary = {
        "dataset": dataset,
        "phase": 2,
        "topology": summarize_topology(nodes),
        "cost_state": state.metadata,
        "outputs": paths,
        "scenario": {
            "node_count": int(node_count),
            "storage_capacity_mb": float(storage_capacity_mb),
            "data_generation_rate_mbps": float(data_generation_rate_mbps),
            "max_items": int(max_items) if max_items is not None else None,
            "seed": int(seed_value),
        },
    }
    summary_path = results_json_dir / f"{safe}_phase2_summary.json"
    save_json(summary, summary_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Phase 2 network state and cost matrices.")
    parser.add_argument("--dataset", required=True, choices=["ton_iot", "iot23", "TON_IoT", "IoT-23"])
    parser.add_argument("--config", default="configs/article_config.yaml")
    parser.add_argument("--node-count", type=int, default=50)
    parser.add_argument("--storage-capacity", type=float, default=100.0)
    parser.add_argument("--data-generation-rate", type=float, default=1.0)
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    summary = build_phase2_network_state(
        dataset=args.dataset,
        config_path=args.config,
        node_count=args.node_count,
        storage_capacity_mb=args.storage_capacity,
        data_generation_rate_mbps=args.data_generation_rate,
        max_items=args.max_items,
        seed=args.seed,
    )
    print(json.dumps(summary["cost_state"], indent=2))


if __name__ == "__main__":
    main()
