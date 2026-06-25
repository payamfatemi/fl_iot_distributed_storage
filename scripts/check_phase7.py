from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.compare_methods import run_phase7_method_comparison
from src.evaluation.metrics import ARTICLE_METRIC_COLUMNS


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a quick Phase 7 smoke check.")
    parser.add_argument("--config", default="configs/article_config.yaml")
    args = parser.parse_args()

    summary = run_phase7_method_comparison(
        dataset="ton_iot",
        config_path=args.config,
        variables=["node_count", "data_generation_rate", "storage_capacity"],
        base_node_count=8,
        base_storage_capacity_mb=120.0,
        base_data_generation_rate_mbps=1.0,
        max_items=12,
        rounds=2,
        prepare_data=True,
        build_network=True,
        synthetic_smoke=True,
        smoke=True,
        seed=42,
        max_items_to_scan=6,
        aggregate="final",
        make_figures=True,
    )
    csv_path = Path(summary["outputs"]["comparison_csv"])
    if not csv_path.exists():
        raise AssertionError(f"Comparison CSV not created: {csv_path}")
    table = pd.read_csv(csv_path)
    expected_methods = {"Proposed FL-Aware Distributed Storage", "Hierarchical Distributed Storage", "Blockchain-Fog"}
    if set(table["method"].unique()) != expected_methods:
        raise AssertionError("Phase 7 comparison table does not contain all expected methods.")
    for metric in ARTICLE_METRIC_COLUMNS:
        if metric not in table.columns:
            raise AssertionError(f"Missing metric column: {metric}")
    figure_values = []
    for paths in summary["outputs"].get("figures", {}).values():
        figure_values.extend(paths)
    if not figure_values or not all(Path(p).exists() for p in figure_values):
        raise AssertionError("Phase 7 figure generation failed.")
    print("Phase 7 check passed.")


if __name__ == "__main__":
    main()
