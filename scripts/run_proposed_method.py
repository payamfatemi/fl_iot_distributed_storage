from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.simulation.proposed_method import run_proposed_method_simulation


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 5 full proposed-method simulation.")
    parser.add_argument("--dataset", required=True, choices=["ton_iot", "iot23", "TON_IoT", "IoT-23"])
    parser.add_argument("--config", default="configs/article_config.yaml")
    parser.add_argument("--node-count", type=int, default=50)
    parser.add_argument("--storage-capacity", type=float, default=100.0)
    parser.add_argument("--data-generation-rate", type=float, default=1.0)
    parser.add_argument("--max-items", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--prepare-data", action="store_true", help="Run Phase 1 before Phase 5.")
    parser.add_argument("--build-network", action="store_true", help="Run Phase 2 before Phase 5.")
    parser.add_argument("--synthetic-smoke", action="store_true", help="Generate smoke data if raw files are absent.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-items-to-scan", type=int, default=None)
    args = parser.parse_args()

    result = run_proposed_method_simulation(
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
        max_items_to_scan=args.max_items_to_scan,
    )
    print(json.dumps(result.summary["final"], indent=2))


if __name__ == "__main__":
    main()
