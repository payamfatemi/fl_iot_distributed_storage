from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.ablation import run_phase8_ablation_study, parse_phase8_variables, VARIANT_ORDER


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 8 ablation study.")
    parser.add_argument("--dataset", choices=["ton_iot", "iot23", "TON_IoT", "IoT-23"], default="ton_iot")
    parser.add_argument("--config", default="configs/article_config.yaml")
    parser.add_argument("--scope", choices=["fixed", "article_variables"], default="fixed")
    parser.add_argument("--variables", default="all", help="all,node_count,data_generation_rate,storage_capacity")
    parser.add_argument("--variants", default="all", help="all or comma-separated variant keys")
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
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    variants = None if args.variants == "all" else [v.strip() for v in args.variants.split(",") if v.strip()]
    variables = None if args.variables == "all" else parse_phase8_variables(args.variables)

    result = run_phase8_ablation_study(
        dataset=args.dataset,
        config_path=args.config,
        variants=variants,
        scope=args.scope,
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
        make_figures=not args.no_figures,
    )
    print("Phase 8 ablation completed.")
    print(result.summary["outputs"]["summary_json"])
    print(result.summary["outputs"]["ablation_csv"])


if __name__ == "__main__":
    main()
