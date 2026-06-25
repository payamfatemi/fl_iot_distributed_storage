from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.article_scenarios import build_article_scenario_points, parse_variables, run_article_evaluation_scenarios
from src.evaluation.metrics import (
    ARTICLE_METRIC_COLUMNS,
    average_data_access_latency_ms,
    communication_overhead_kb,
    data_storage_retrieval_success_rate,
    summarize_round_logs,
    total_energy_consumption_joule,
)
from src.utils.config import load_yaml

ROOT = Path(__file__).resolve().parents[1]


def test_article_metric_formulas() -> None:
    assert average_data_access_latency_ms([0, 2, 5], [10, 8, 20]) == 31 / 3
    assert total_energy_consumption_joule([1, 2], [3, 4], [5, 6]) == 21.0
    assert communication_overhead_kb([1024, 1024], [0, 1024], evaluation_time_seconds=2) == 1.5
    assert data_storage_retrieval_success_rate(98, 100) == 98.0


def test_scenario_point_builder_smoke() -> None:
    cfg = load_yaml(ROOT / "configs" / "article_config.yaml")
    node_points = build_article_scenario_points(cfg, "node_count", smoke=True)
    assert [p.node_count for p in node_points] == [8, 12]
    rate_points = build_article_scenario_points(cfg, "data_generation_rate", base_node_count=10, smoke=True)
    assert [p.data_generation_rate_mbps for p in rate_points] == [0.5, 1.5]
    assert parse_variables("node_count,storage_capacity") == ["node_count", "storage_capacity"]


def test_summarize_round_logs() -> None:
    logs = pd.DataFrame(
        {
            "round": [0, 1],
            "average_data_access_latency_ms": [10.0, 8.0],
            "total_energy_consumption_joule": [20.0, 18.0],
            "communication_overhead_kb": [30.0, 25.0],
            "data_storage_retrieval_success_rate_percent": [99.0, 99.5],
        }
    )
    final = summarize_round_logs(logs, aggregate="final")
    assert final["average_data_access_latency_ms"] == 8.0
    mean = summarize_round_logs(logs, aggregate="mean")
    assert mean["communication_overhead_kb"] == 25.0
    best = summarize_round_logs(logs, aggregate="best")
    assert best["data_storage_retrieval_success_rate_percent"] == 99.5


def test_phase6_article_scenarios_smoke() -> None:
    result = run_article_evaluation_scenarios(
        dataset="ton_iot",
        config_path=ROOT / "configs" / "article_config.yaml",
        variables=["node_count"],
        base_node_count=10,
        base_storage_capacity_mb=150.0,
        base_data_generation_rate_mbps=1.0,
        max_items=8,
        rounds=2,
        prepare_data=True,
        build_network=True,
        synthetic_smoke=True,
        smoke=True,
        seed=321,
        max_items_to_scan=5,
    )
    assert result.summary["phase"] == 6
    assert len(result.scenario_table) == 2
    assert set(ARTICLE_METRIC_COLUMNS).issubset(result.scenario_table.columns)
    assert result.scenario_table["data_storage_retrieval_success_rate_percent"].between(0, 100).all()
    assert Path(result.summary["outputs"]["combined_csv"]).exists()
    assert Path(result.summary["outputs"]["markdown_table"]).exists()
