from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.ablation import run_phase8_ablation_study
from src.evaluation.final_validation import validate_metric_table, write_phase8_validation_report
from src.evaluation.metrics import ARTICLE_METRIC_COLUMNS


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a quick Phase 8 smoke check.")
    parser.add_argument("--config", default="configs/article_config.yaml")
    args = parser.parse_args()

    result = run_phase8_ablation_study(
        dataset="ton_iot",
        config_path=args.config,
        variants=["full_proposed", "no_federated_popularity", "static_placement"],
        scope="fixed",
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
    csv_path = Path(result.summary["outputs"]["ablation_csv"])
    if not csv_path.exists():
        raise AssertionError(f"Ablation CSV not created: {csv_path}")
    table = pd.read_csv(csv_path)
    expected_variants = {"full_proposed", "no_federated_popularity", "static_placement"}
    if set(table["variant_key"].unique()) != expected_variants:
        raise AssertionError("Phase 8 ablation table does not contain expected variants.")
    for metric in ARTICLE_METRIC_COLUMNS:
        if metric not in table.columns:
            raise AssertionError(f"Missing metric column: {metric}")
        if f"degradation_vs_full__{metric}" not in table.columns:
            raise AssertionError(f"Missing degradation column for metric: {metric}")
    checks = validate_metric_table(table)
    if not checks.get("all_basic_checks_passed"):
        raise AssertionError(f"Phase 8 metric validation failed: {checks}")
    figure_values = []
    for paths in result.summary["outputs"].get("figures", {}).values():
        figure_values.extend(paths)
    if not figure_values or not all(Path(p).exists() for p in figure_values):
        raise AssertionError("Phase 8 figure generation failed.")
    validation = write_phase8_validation_report(
        output_dir=ROOT / "outputs" / "results" / "tables",
        dataset="ton_iot",
        ablation_table=table,
        extra_summary={"ablation_summary_json": result.summary["outputs"].get("summary_json")},
    )
    if not Path(validation["outputs"]["validation_report_md"]).exists():
        raise AssertionError("Validation report was not created.")
    print("Phase 8 check passed.")


if __name__ == "__main__":
    main()
