from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.evaluation.ablation import ABLATION_VARIANTS, add_ablation_degradation_columns, build_degradation_summary, run_phase8_ablation_study
from src.evaluation.final_validation import validate_metric_table
from src.evaluation.metrics import ARTICLE_METRIC_COLUMNS

ROOT = Path(__file__).resolve().parents[1]


def test_ablation_variant_registry_contains_core_components() -> None:
    expected = {
        "full_proposed",
        "no_federated_popularity",
        "no_node_suitability",
        "no_communication_term",
        "no_migration_penalty",
        "no_trigger_control",
        "static_placement",
    }
    assert expected.issubset(set(ABLATION_VARIANTS))


def test_add_ablation_degradation_columns_semantics() -> None:
    table = pd.DataFrame(
        [
            {
                "dataset": "ton_iot",
                "variant_key": "full_proposed",
                "variant_name": "Full",
                "scenario_variable": "fixed",
                "scenario_value": 0.0,
                "average_data_access_latency_ms": 10.0,
                "total_energy_consumption_joule": 100.0,
                "communication_overhead_kb": 50.0,
                "data_storage_retrieval_success_rate_percent": 99.0,
            },
            {
                "dataset": "ton_iot",
                "variant_key": "ablated",
                "variant_name": "Ablated",
                "scenario_variable": "fixed",
                "scenario_value": 0.0,
                "average_data_access_latency_ms": 12.0,
                "total_energy_consumption_joule": 110.0,
                "communication_overhead_kb": 60.0,
                "data_storage_retrieval_success_rate_percent": 98.0,
            },
        ]
    )
    out = add_ablation_degradation_columns(table)
    ablated = out[out["variant_key"] == "ablated"].iloc[0]
    assert round(float(ablated["degradation_vs_full__average_data_access_latency_ms"]), 4) == 20.0
    assert round(float(ablated["degradation_vs_full__data_storage_retrieval_success_rate_percent"]), 4) == round((99.0 - 98.0) / 99.0 * 100.0, 4)
    summary = build_degradation_summary(out)
    assert not summary.empty


def test_phase8_ablation_smoke_run() -> None:
    result = run_phase8_ablation_study(
        dataset="ton_iot",
        config_path=ROOT / "configs" / "article_config.yaml",
        variants=["full_proposed", "no_federated_popularity"],
        scope="fixed",
        base_node_count=8,
        base_storage_capacity_mb=120.0,
        base_data_generation_rate_mbps=1.0,
        max_items=10,
        rounds=2,
        prepare_data=True,
        build_network=True,
        synthetic_smoke=True,
        smoke=True,
        seed=123,
        max_items_to_scan=5,
        aggregate="final",
        make_figures=False,
    )
    assert set(result.ablation_table["variant_key"]) == {"full_proposed", "no_federated_popularity"}
    for metric in ARTICLE_METRIC_COLUMNS:
        assert metric in result.ablation_table.columns
        assert f"degradation_vs_full__{metric}" in result.ablation_table.columns
    checks = validate_metric_table(result.ablation_table)
    assert checks["all_basic_checks_passed"]
    assert Path(result.summary["outputs"]["ablation_csv"]).exists()
