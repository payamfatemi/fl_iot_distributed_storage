from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.simulation.proposed_method import run_proposed_method_simulation


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5 smoke check.")
    parser.add_argument("--config", default="configs/article_config.yaml")
    args = parser.parse_args()

    result = run_proposed_method_simulation(
        dataset="ton_iot",
        config_path=args.config,
        node_count=12,
        storage_capacity_mb=150.0,
        data_generation_rate_mbps=1.0,
        max_items=12,
        rounds=3,
        prepare_data=True,
        build_network=True,
        synthetic_smoke=True,
        seed=42,
        max_items_to_scan=8,
    )
    assert result.final_placement.shape[0] == 12
    assert result.final_placement.shape[1] == len(result.final_popularity)
    assert len(result.round_logs) == 4  # initial round 0 + 3 FL rounds
    assert bool(result.round_logs["feasible"].all())
    assert result.summary["phase"] == 5
    print("Phase 5 check passed.")


if __name__ == "__main__":
    main()
