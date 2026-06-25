from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.ablation import run_phase8_ablation_study, parse_phase8_variables
from src.evaluation.compare_methods import run_phase7_method_comparison
from src.evaluation.final_validation import write_phase8_validation_report
from src.simulation.proposed_method import safe_dataset_name
from src.utils.config import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 8 final package: comparison + ablation + validation report.")
    parser.add_argument("--dataset", choices=["ton_iot", "iot23", "TON_IoT", "IoT-23"], default="ton_iot")
    parser.add_argument("--config", default="configs/article_config.yaml")
    parser.add_argument("--variables", default="all")
    parser.add_argument("--ablation-scope", choices=["fixed", "article_variables"], default="fixed")
    parser.add_argument("--ablation-variants", default="all")
    parser.add_argument("--base-node-count", type=int, default=50)
    parser.add_argument("--base-storage-capacity", type=float, default=100.0)
    parser.add_argument("--base-data-generation-rate", type=float, default=1.0)
    parser.add_argument("--max-items", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--prepare-data", action="store_true")
    parser.add_argument("--build-network", action="store_true")
    parser.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-items-to-scan", type=int, default=None)
    parser.add_argument("--aggregate", choices=["final", "mean", "best"], default="final")
    args = parser.parse_args()

    variables = None if args.variables == "all" else parse_phase8_variables(args.variables)
    ablation_variants = None if args.ablation_variants == "all" else [v.strip() for v in args.ablation_variants.split(",") if v.strip()]

    comparison_summary = run_phase7_method_comparison(
        dataset=args.dataset,
        config_path=args.config,
        variables=variables,
        base_node_count=args.base_node_count,
        base_storage_capacity_mb=args.base_storage_capacity,
        base_data_generation_rate_mbps=args.base_data_generation_rate,
        max_items=args.max_items,
        rounds=args.rounds,
        prepare_data=args.prepare_data,
        build_network=args.build_network,
        synthetic_smoke=args.synthetic_smoke,
        smoke=args.smoke,
        seed=args.seed,
        max_items_to_scan=args.max_items_to_scan,
        aggregate=args.aggregate,
        make_figures=True,
    )

    ablation_result = run_phase8_ablation_study(
        dataset=args.dataset,
        config_path=args.config,
        variants=ablation_variants,
        scope=args.ablation_scope,
        variables=variables,
        base_node_count=args.base_node_count,
        base_storage_capacity_mb=args.base_storage_capacity,
        base_data_generation_rate_mbps=args.base_data_generation_rate,
        max_items=args.max_items,
        rounds=args.rounds,
        prepare_data=args.prepare_data,
        build_network=args.build_network,
        synthetic_smoke=args.synthetic_smoke,
        smoke=args.smoke,
        seed=args.seed,
        max_items_to_scan=args.max_items_to_scan,
        aggregate=args.aggregate,
        make_figures=True,
    )

    config = load_yaml(args.config)
    safe = safe_dataset_name(args.dataset)
    output_dir = ROOT / config["paths"]["results_tables"]
    comparison_table = pd.read_csv(comparison_summary["outputs"]["comparison_csv"])
    validation = write_phase8_validation_report(
        output_dir=output_dir,
        dataset=safe,
        comparison_table=comparison_table,
        ablation_table=ablation_result.ablation_table,
        extra_summary={
            "comparison_summary_json": comparison_summary["outputs"].get("summary_json"),
            "ablation_summary_json": ablation_result.summary["outputs"].get("summary_json"),
        },
    )
    print("Phase 8 final run completed.")
    print(validation["outputs"]["validation_report_md"])
    print(ablation_result.summary["outputs"]["ablation_csv"])


if __name__ == "__main__":
    main()
