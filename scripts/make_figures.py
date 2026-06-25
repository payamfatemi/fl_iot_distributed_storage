from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.simulation.proposed_method import safe_dataset_name
from src.utils.config import load_yaml
from src.utils.plotting import make_all_article_figures


def main() -> None:
    parser = argparse.ArgumentParser(description="Create Phase 7 figures from an existing comparison CSV.")
    parser.add_argument("--dataset", required=True, choices=["ton_iot", "iot23", "TON_IoT", "IoT-23"])
    parser.add_argument("--config", default="configs/article_config.yaml")
    parser.add_argument("--comparison-csv", default=None)
    args = parser.parse_args()

    config = load_yaml(args.config)
    safe = safe_dataset_name(args.dataset)
    csv_path = Path(args.comparison_csv) if args.comparison_csv else ROOT / config["paths"]["results_csv"] / "comparisons" / f"{safe}_phase7_method_comparison.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Comparison CSV not found: {csv_path}. Run scripts/run_method_comparison.py first.")
    table = pd.read_csv(csv_path)
    figures_dir = ROOT / config["paths"]["figures"] / "phase7"
    outputs = make_all_article_figures(table, figures_dir, safe)
    print(json.dumps({"comparison_csv": str(csv_path), "figures": outputs}, indent=2))


if __name__ == "__main__":
    main()
