from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.compare_methods import parse_phase7_variables, run_phase7_method_comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 7 proposed-vs-baseline method comparison and figures.")
    parser.add_argument("--dataset", required=True, choices=["ton_iot", "iot23", "TON_IoT", "IoT-23"])
    parser.add_argument("--config", default="configs/article_config.yaml")
    parser.add_argument("--variables", default="all", help="all or comma-separated: node_count,data_generation_rate,storage_capacity")
    parser.add_argument("--base-node-count", type=int, default=50)
    parser.add_argument("--base-storage-capacity", type=float, default=100.0)
    parser.add_argument("--base-data-generation-rate", type=float, default=1.0)
    parser.add_argument("--max-items", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--prepare-data", action="store_true", default=False)
    parser.add_argument("--build-network", action="store_true", default=False)
    parser.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Use tiny two-point scenarios for a fast pipeline check.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-items-to-scan", type=int, default=None)
    parser.add_argument("--aggregate", default="final", choices=["final", "mean", "best"])
    parser.add_argument("--no-figures", action="store_true", help="Skip figure generation.")
    args = parser.parse_args()

    summary = run_phase7_method_comparison(
        dataset=args.dataset,
        config_path=args.config,
        variables=parse_phase7_variables(args.variables),
        base_node_count=args.base_node_count,
        base_storage_capacity_mb=args.base_storage_capacity,
        base_data_generation_rate_mbps=args.base_data_generation_rate,
        max_items=args.max_items,
        rounds=args.rounds,
        prepare_data=bool(args.prepare_data or args.smoke),
        build_network=bool(args.build_network or args.smoke),
        synthetic_smoke=bool(args.synthetic_smoke or args.smoke),
        smoke=bool(args.smoke),
        seed=args.seed,
        max_items_to_scan=args.max_items_to_scan,
        aggregate=args.aggregate,
        make_figures=not bool(args.no_figures),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
