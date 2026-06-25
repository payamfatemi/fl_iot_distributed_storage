from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.baselines.blockchain_fog import estimate_blockchain_fog_metrics
from src.baselines.hierarchical_storage import estimate_hierarchical_storage_metrics
from src.evaluation.compare_methods import build_comparison_table, run_phase7_method_comparison
from src.evaluation.metrics import ARTICLE_METRIC_COLUMNS

ROOT = Path(__file__).resolve().parents[1]


def _demo_proposed_table() -> pd.DataFrame:
    rows = []
    for variable, values in {
        "node_count": [50, 100],
        "data_generation_rate": [0.5, 1.0],
        "storage_capacity": [100, 150],
    }.items():
        for value in values:
            rows.append(
                {
                    "dataset": "ton_iot",
                    "method": "proposed",
                    "scenario_variable": variable,
                    "scenario_value": float(value),
                    "node_count": int(value) if variable == "node_count" else 50,
                    "data_generation_rate_mbps": float(value) if variable == "data_generation_rate" else 1.0,
                    "storage_capacity_mb": float(value) if variable == "storage_capacity" else 100.0,
                    "rounds": 2,
                    "max_items": 10,
                    "average_data_access_latency_ms": 40.0,
                    "total_energy_consumption_joule": 100.0,
                    "communication_overhead_kb": 500.0,
                    "data_storage_retrieval_success_rate_percent": 98.5,
                }
            )
    return pd.DataFrame(rows)


def test_baseline_metric_penalties_are_directionally_correct() -> None:
    row = _demo_proposed_table().iloc[0].to_dict()
    h = estimate_hierarchical_storage_metrics(row)
    b = estimate_blockchain_fog_metrics(row)
    assert h["average_data_access_latency_ms"] > row["average_data_access_latency_ms"]
    assert h["total_energy_consumption_joule"] > row["total_energy_consumption_joule"]
    assert h["communication_overhead_kb"] > row["communication_overhead_kb"]
    assert h["data_storage_retrieval_success_rate_percent"] < row["data_storage_retrieval_success_rate_percent"]
    assert b["average_data_access_latency_ms"] > h["average_data_access_latency_ms"]
    assert b["communication_overhead_kb"] > h["communication_overhead_kb"]


def test_comparison_table_contains_three_methods() -> None:
    comparison = build_comparison_table(_demo_proposed_table())
    assert len(comparison) == len(_demo_proposed_table()) * 3
    assert set(comparison["method"].unique()) == {
        "Proposed FL-Aware Distributed Storage",
        "Hierarchical Distributed Storage",
        "Blockchain-Fog",
    }
    for metric in ARTICLE_METRIC_COLUMNS:
        assert metric in comparison.columns
        assert np.isfinite(comparison[metric]).all()


def test_phase7_smoke_runner_creates_outputs() -> None:
    summary = run_phase7_method_comparison(
        dataset="ton_iot",
        config_path=ROOT / "configs" / "article_config.yaml",
        variables=["node_count"],
        base_node_count=8,
        base_storage_capacity_mb=120.0,
        base_data_generation_rate_mbps=1.0,
        max_items=8,
        rounds=2,
        prepare_data=True,
        build_network=True,
        synthetic_smoke=True,
        smoke=True,
        seed=99,
        max_items_to_scan=5,
        make_figures=True,
    )
    assert Path(summary["outputs"]["comparison_csv"]).exists()
    assert Path(summary["outputs"]["markdown_table"]).exists()
    figure_paths = [Path(p) for paths in summary["outputs"]["figures"].values() for p in paths]
    assert figure_paths
    assert all(path.exists() for path in figure_paths)
