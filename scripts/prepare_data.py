from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from typing import Dict

import numpy as np
import pandas as pd

from src.data.build_data_items import construct_data_items, save_data_item_outputs
from src.data.load_iot23 import load_iot23
from src.data.load_ton_iot import load_ton_iot
from src.data.partition_nodes import partition_by_nodes
from src.data.preprocess import preprocess_dataframe, save_phase1_tables, split_train_test
from src.utils.config import ensure_project_dirs, load_yaml, validate_phase0_config
from src.utils.io import save_json
from src.utils.logger import setup_logger
from src.utils.seed import set_seed


def make_synthetic_iot_table(rows: int, seed: int, dataset: str) -> pd.DataFrame:
    """Create a small smoke-test dataset when real raw files are not installed."""
    rng = np.random.default_rng(seed)
    devices = [f"device_{i:03d}" for i in range(1, 31)]
    services = ["http", "dns", "mqtt", "coap", "modbus", "unknown"]
    protos = ["tcp", "udp", "icmp"]
    base_time = pd.Timestamp("2025-01-01T00:00:00Z")
    src_idx = rng.integers(0, len(devices), size=rows)
    dst_idx = rng.integers(0, len(devices), size=rows)
    bytes_tx = rng.lognormal(mean=7.5, sigma=0.55, size=rows).astype(int)
    bytes_rx = rng.lognormal(mean=7.2, sigma=0.60, size=rows).astype(int)
    duration = rng.uniform(0.05, 4.0, size=rows)
    return pd.DataFrame(
        {
            "timestamp": [base_time + pd.Timedelta(seconds=int(x)) for x in rng.integers(0, 86400, size=rows)],
            "device_id": np.asarray(devices)[src_idx],
            "src_ip": [f"10.0.0.{int(i % 254) + 1}" for i in src_idx],
            "dst_ip": [f"10.0.1.{int(i % 254) + 1}" for i in dst_idx],
            "proto": rng.choice(protos, size=rows),
            "service": rng.choice(services, size=rows),
            "bytes_tx": bytes_tx,
            "bytes_rx": bytes_rx,
            "duration": duration,
            "sensor_value": rng.normal(loc=25.0, scale=5.0, size=rows),
            "label": rng.choice(["normal", "abnormal"], size=rows, p=[0.86, 0.14]),
            "dataset_source": dataset,
        }
    )


def dataset_defaults(config: Dict, dataset: str) -> Dict[str, object]:
    fixed = config["article_fixed_settings"]
    paths = config["paths"]
    key = dataset.lower().replace("-", "")
    if key in {"toniot", "ton_iot"}:
        return {
            "dataset_name": "TON_IoT",
            "raw_dir": paths.get("raw_ton_iot", "data/raw/ton_iot"),
            "max_samples": int(fixed.get("ton_iot_subset", {}).get("total_samples_approx", 65000)),
        }
    if key in {"iot23", "iot_23"}:
        return {
            "dataset_name": "IoT-23",
            "raw_dir": paths.get("raw_iot23", "data/raw/iot23"),
            "max_samples": int(fixed.get("iot23_subset", {}).get("total_samples_approx", 55000)),
        }
    raise ValueError(f"Unknown dataset: {dataset}")


def load_dataset(dataset_name: str, raw_dir: str, max_samples: int, seed: int, synthetic_smoke: bool) -> pd.DataFrame:
    try:
        if dataset_name == "TON_IoT":
            return load_ton_iot(raw_dir=raw_dir, max_samples=max_samples, seed=seed)
        if dataset_name == "IoT-23":
            return load_iot23(raw_dir=raw_dir, max_samples=max_samples, seed=seed)
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    except Exception:
        if not synthetic_smoke:
            raise
        rows = min(max_samples, 1000)
        return make_synthetic_iot_table(rows=rows, seed=seed, dataset=dataset_name)


def run_phase1(args: argparse.Namespace) -> Dict[str, object]:
    config = load_yaml(args.config)
    validate_phase0_config(config)
    ensure_project_dirs(config, base_dir=Path.cwd())
    seed = int(config["project"].get("random_seed", 42)) if args.seed is None else int(args.seed)
    set_seed(seed)

    logger = setup_logger(
        name="phase1",
        log_file=config["logging"].get("log_file", "outputs/logs/fl_iot_storage.log"),
        level=config["logging"].get("level", "INFO"),
    )

    defaults = dataset_defaults(config, args.dataset)
    dataset_name = str(defaults["dataset_name"])
    raw_dir = args.raw_dir or str(defaults["raw_dir"])
    max_samples = int(args.max_samples or defaults["max_samples"])
    node_count = int(args.node_count)
    max_items = args.max_items
    train_ratio = float(config["article_fixed_settings"]["train_test_split"]["train_ratio"])

    logger.info("Phase 1 started for %s", dataset_name)
    raw_df = load_dataset(
        dataset_name=dataset_name,
        raw_dir=raw_dir,
        max_samples=max_samples,
        seed=seed,
        synthetic_smoke=bool(args.synthetic_smoke),
    )
    logger.info("Loaded %d raw rows for %s", len(raw_df), dataset_name)

    preprocessed = preprocess_dataframe(raw_df, dataset_name=dataset_name)
    train_df, test_df = split_train_test(
        preprocessed.dataframe,
        train_ratio=train_ratio,
        seed=seed,
        stratify_column=preprocessed.label_column,
    )

    train_partition = partition_by_nodes(train_df, node_count=node_count, strategy=args.node_strategy)
    test_partition = partition_by_nodes(test_df, node_count=node_count, strategy=args.node_strategy)

    item_result = construct_data_items(train_partition.dataframe, max_items=max_items)

    paths = config["paths"]
    table_paths = save_phase1_tables(
        processed=preprocessed.dataframe,
        train_df=train_partition.dataframe,
        test_df=test_partition.dataframe,
        dataset_name=dataset_name,
        processed_dir=paths.get("processed", "data/processed"),
        splits_dir=paths.get("splits", "data/splits"),
    )
    item_paths = save_data_item_outputs(
        result=item_result,
        dataset_name=dataset_name,
        processed_dir=paths.get("processed", "data/processed"),
    )

    safe_name = dataset_name.lower().replace("-", "_").replace(" ", "_")
    train_partition.node_summary.to_csv(Path(paths.get("processed", "data/processed")) / f"{safe_name}_node_summary_train.csv", index=False)
    test_partition.node_summary.to_csv(Path(paths.get("processed", "data/processed")) / f"{safe_name}_node_summary_test.csv", index=False)

    summary: Dict[str, object] = {
        "phase": 1,
        "dataset": dataset_name,
        "raw_rows": int(len(raw_df)),
        "processed_rows": int(len(preprocessed.dataframe)),
        "train_rows": int(len(train_partition.dataframe)),
        "test_rows": int(len(test_partition.dataframe)),
        "feature_count": int(len(preprocessed.feature_columns)),
        "label_column": preprocessed.label_column,
        "requested_node_count": node_count,
        "active_train_nodes": int(train_partition.node_summary["node_id"].nunique()),
        "data_item_count": int(item_result.item_metadata["item_id"].nunique()),
        "paths": {**table_paths, **item_paths},
        "preprocess_metadata": preprocessed.metadata,
        "node_partition_metadata": train_partition.metadata,
        "data_item_metadata": item_result.metadata,
        "synthetic_smoke": bool(args.synthetic_smoke),
    }
    summary_path = Path(paths.get("results_json", "outputs/results/json")) / f"{safe_name}_phase1_summary.json"
    save_json(summary, summary_path)
    logger.info("Phase 1 completed for %s", dataset_name)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 data preparation for FL-IoT distributed storage simulation.")
    parser.add_argument("--config", default="configs/article_config.yaml", help="Path to YAML configuration file.")
    parser.add_argument("--dataset", choices=["ton_iot", "iot23"], required=True, help="Dataset to prepare.")
    parser.add_argument("--raw-dir", default=None, help="Override raw dataset directory.")
    parser.add_argument("--max-samples", type=int, default=None, help="Maximum raw samples to load.")
    parser.add_argument("--node-count", type=int, default=50, help="Number of IoT nodes for partitioning.")
    parser.add_argument("--max-items", type=int, default=None, help="Optional maximum number of data items.")
    parser.add_argument("--node-strategy", choices=["hash", "round_robin"], default="hash")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Use a generated smoke-test dataset if no raw files are present. Do not use for final article results.",
    )
    args = parser.parse_args()
    summary = run_phase1(args)
    print("Phase 1 data preparation passed.")
    print(f"Dataset: {summary['dataset']}")
    print(f"Train/Test: {summary['train_rows']} / {summary['test_rows']}")
    print(f"Active nodes: {summary['active_train_nodes']}")
    print(f"Data items: {summary['data_item_count']}")


if __name__ == "__main__":
    main()
