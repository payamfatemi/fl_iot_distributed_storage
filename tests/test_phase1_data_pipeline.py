from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.build_data_items import construct_data_items
from src.data.load_iot23 import load_iot23
from src.data.load_ton_iot import load_ton_iot
from src.data.partition_nodes import partition_by_nodes
from src.data.preprocess import preprocess_dataframe, split_train_test


def sample_raw_dataframe(rows: int = 120) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=rows, freq="min"),
            "device_id": [f"dev_{i % 8}" for i in range(rows)],
            "src_ip": [f"10.0.0.{i % 20}" for i in range(rows)],
            "dst_ip": [f"10.0.1.{i % 15}" for i in range(rows)],
            "proto": ["tcp" if i % 2 else "udp" for i in range(rows)],
            "service": ["mqtt" if i % 3 else "http" for i in range(rows)],
            "bytes_tx": [1000 + i for i in range(rows)],
            "bytes_rx": [500 + i for i in range(rows)],
            "duration": [0.1 + (i % 5) for i in range(rows)],
            "label": ["normal" if i % 10 else "abnormal" for i in range(rows)],
        }
    )


def test_preprocess_and_split_uses_80_20() -> None:
    raw = sample_raw_dataframe(100)
    result = preprocess_dataframe(raw, dataset_name="TON_IoT")
    assert len(result.dataframe) == 100
    assert result.feature_columns
    assert "raw_data_size_bytes" in result.dataframe.columns
    train_df, test_df = split_train_test(result.dataframe, train_ratio=0.80, seed=42, stratify_column=result.label_column)
    assert len(train_df) == 80
    assert len(test_df) == 20


def test_partition_nodes_and_data_items() -> None:
    raw = sample_raw_dataframe(120)
    result = preprocess_dataframe(raw, dataset_name="IoT-23")
    train_df, _ = split_train_test(result.dataframe, train_ratio=0.80, seed=42, stratify_column=result.label_column)
    partition = partition_by_nodes(train_df, node_count=10)
    assert "node_id" in partition.dataframe.columns
    assert partition.node_summary["node_id"].nunique() <= 10

    items = construct_data_items(partition.dataframe, max_items=20)
    assert "item_id" in items.records.columns
    assert set(["node_id", "item_id", "p_hat_ij"]).issubset(items.node_item_demand.columns)
    assert set(["estimated_residual_energy", "estimated_link_quality", "workload"]).issubset(items.node_indicators.columns)
    assert items.item_metadata["initial_popularity"].sum() > 0.99


def test_loaders_read_csv_from_raw_dirs(tmp_path: Path) -> None:
    raw = sample_raw_dataframe(20)
    ton_dir = tmp_path / "ton_iot"
    iot_dir = tmp_path / "iot23"
    ton_dir.mkdir()
    iot_dir.mkdir()
    raw.to_csv(ton_dir / "sample.csv", index=False)
    raw.to_csv(iot_dir / "sample.csv", index=False)

    ton = load_ton_iot(ton_dir, max_samples=10)
    iot = load_iot23(iot_dir, max_samples=10)
    assert len(ton) == 10
    assert len(iot) == 10
    assert "source_file" in ton.columns
    assert "source_file" in iot.columns
