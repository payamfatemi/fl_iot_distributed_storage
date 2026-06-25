from __future__ import annotations

from pathlib import Path

from src.utils.config import load_yaml, validate_phase0_config


ROOT = Path(__file__).resolve().parents[1]


def test_article_config_loads() -> None:
    config = load_yaml(ROOT / "configs/article_config.yaml")
    validate_phase0_config(config)
    assert config["article_fixed_settings"]["federated_learning"]["aggregation"] == "FedAvg"


def test_article_datasets_are_declared() -> None:
    config = load_yaml(ROOT / "configs/article_config.yaml")
    datasets = config["article_fixed_settings"]["datasets"]
    assert "TON_IoT" in datasets
    assert "IoT-23" in datasets


def test_weight_sums_are_valid() -> None:
    config = load_yaml(ROOT / "configs/article_config.yaml")
    objective_weights = config["assumed_reproducibility_settings"]["objective_weights"]
    suitability_weights = config["assumed_reproducibility_settings"]["node_suitability_weights"]
    assert abs(sum(float(v) for v in objective_weights.values()) - 1.0) < 1e-6
    assert abs(sum(float(v) for v in suitability_weights.values()) - 1.0) < 1e-6
