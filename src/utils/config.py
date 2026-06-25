from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


class ConfigError(ValueError):
    """Raised when a configuration file is missing required settings."""


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """Load a YAML configuration file."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    if not isinstance(data, dict):
        raise ConfigError(f"Configuration root must be a mapping: {config_path}")
    return data


def require_keys(config: Dict[str, Any], required_keys: list[str]) -> None:
    """Validate that top-level required keys exist."""
    missing = [key for key in required_keys if key not in config]
    if missing:
        raise ConfigError(f"Missing required configuration keys: {missing}")


def validate_phase0_config(config: Dict[str, Any]) -> None:
    """Validate the minimum required Phase 0 configuration."""
    require_keys(
        config,
        [
            "project",
            "article_fixed_settings",
            "assumed_reproducibility_settings",
            "paths",
            "logging",
        ],
    )

    fixed = config["article_fixed_settings"]
    for key in ["datasets", "train_test_split", "federated_learning", "evaluation_variables", "evaluation_metrics"]:
        if key not in fixed:
            raise ConfigError(f"Missing article_fixed_settings.{key}")

    split = fixed["train_test_split"]
    train_ratio = float(split["train_ratio"])
    test_ratio = float(split["test_ratio"])
    if abs((train_ratio + test_ratio) - 1.0) > 1e-9:
        raise ConfigError("Train/test split ratios must sum to 1.0")

    assumed = config["assumed_reproducibility_settings"]
    for key in ["federated_learning", "objective_weights", "node_suitability_weights", "reconfiguration_thresholds"]:
        if key not in assumed:
            raise ConfigError(f"Missing assumed_reproducibility_settings.{key}")

    obj = assumed["objective_weights"]
    obj_sum = sum(float(v) for v in obj.values())
    if abs(obj_sum - 1.0) > 1e-6:
        raise ConfigError(f"Objective weights must sum to 1.0; got {obj_sum}")

    suitability = assumed["node_suitability_weights"]
    suitability_sum = sum(float(v) for v in suitability.values())
    if abs(suitability_sum - 1.0) > 1e-6:
        raise ConfigError(f"Node suitability weights must sum to 1.0; got {suitability_sum}")


def ensure_project_dirs(config: Dict[str, Any], base_dir: str | Path = ".") -> None:
    """Create directories declared in config['paths']."""
    base = Path(base_dir)
    for rel_path in config.get("paths", {}).values():
        path = base / rel_path
        path.mkdir(parents=True, exist_ok=True)
