from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence

import numpy as np
import pandas as pd

from src.evaluation.metrics import ARTICLE_METRIC_COLUMNS, METRIC_DISPLAY_NAMES, summarize_round_logs, validate_article_metric_ranges
from src.simulation.proposed_method import run_proposed_method_simulation, safe_dataset_name
from src.utils.config import ensure_project_dirs, load_yaml, validate_phase0_config
from src.utils.io import save_json
from src.utils.seed import set_seed

ROOT = Path(__file__).resolve().parents[2]

ScenarioVariable = Literal["node_count", "data_generation_rate", "storage_capacity"]


@dataclass(frozen=True)
class ScenarioPoint:
    variable: ScenarioVariable
    value: float
    node_count: int
    data_generation_rate_mbps: float
    storage_capacity_mb: float


@dataclass
class ScenarioRunResult:
    dataset: str
    scenario_table: pd.DataFrame
    summary: Dict[str, Any]


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_md5(path: Path) -> str:
    digest = md5_file(path)
    md5_path = path.with_suffix(path.suffix + ".md5")
    md5_path.write_text(digest, encoding="utf-8")
    return str(md5_path)


def frange(min_value: float, max_value: float, step: float) -> List[float]:
    values: List[float] = []
    x = float(min_value)
    # Include the end value despite floating-point representation noise.
    while x <= float(max_value) + abs(float(step)) * 1e-9:
        values.append(round(x, 10))
        x += float(step)
    return values


def values_from_config(config: Dict[str, Any], variable: ScenarioVariable, smoke: bool = False) -> List[float]:
    if smoke:
        if variable == "node_count":
            return [8.0, 12.0]
        if variable == "data_generation_rate":
            return [0.5, 1.5]
        if variable == "storage_capacity":
            return [120.0, 180.0]
    spec = config["article_fixed_settings"]["evaluation_variables"][variable]
    return frange(spec["min"], spec["max"], spec["step"])


def build_article_scenario_points(
    config: Dict[str, Any],
    variable: ScenarioVariable,
    base_node_count: int = 50,
    base_data_generation_rate_mbps: float = 1.0,
    base_storage_capacity_mb: float = 100.0,
    smoke: bool = False,
) -> List[ScenarioPoint]:
    points: List[ScenarioPoint] = []
    for value in values_from_config(config, variable, smoke=smoke):
        node_count = int(round(value)) if variable == "node_count" else int(base_node_count)
        data_rate = float(value) if variable == "data_generation_rate" else float(base_data_generation_rate_mbps)
        storage = float(value) if variable == "storage_capacity" else float(base_storage_capacity_mb)
        points.append(
            ScenarioPoint(
                variable=variable,
                value=float(value),
                node_count=node_count,
                data_generation_rate_mbps=data_rate,
                storage_capacity_mb=storage,
            )
        )
    return points


def _table_to_markdown(df: pd.DataFrame, metric_columns: Sequence[str] = ARTICLE_METRIC_COLUMNS) -> str:
    view_cols = [
        "dataset",
        "scenario_variable",
        "scenario_value",
        "node_count",
        "data_generation_rate_mbps",
        "storage_capacity_mb",
        *metric_columns,
    ]
    existing = [c for c in view_cols if c in df.columns]
    renamed = df[existing].rename(columns={m: METRIC_DISPLAY_NAMES.get(m, m) for m in metric_columns})
    return renamed.to_markdown(index=False)


def run_article_evaluation_scenarios(
    dataset: str,
    config_path: str | Path,
    variables: Optional[Sequence[ScenarioVariable]] = None,
    base_node_count: int = 50,
    base_storage_capacity_mb: float = 100.0,
    base_data_generation_rate_mbps: float = 1.0,
    max_items: int = 100,
    rounds: Optional[int] = None,
    prepare_data: bool = True,
    build_network: bool = True,
    synthetic_smoke: bool = False,
    smoke: bool = False,
    seed: Optional[int] = None,
    max_items_to_scan: Optional[int] = None,
    aggregate: str = "final",
) -> ScenarioRunResult:
    """Run the Phase 6 article scenarios for the proposed method.

    The article evaluates three independent variables: node count, per-node data generation
    rate, and per-node storage capacity. This function varies one variable at a time while
    keeping the other two at reproducible base values.
    """
    config = load_yaml(config_path)
    validate_phase0_config(config)
    ensure_project_dirs(config, base_dir=ROOT)
    set_seed(int(seed if seed is not None else config.get("project", {}).get("random_seed", 42)))

    selected_variables: Sequence[ScenarioVariable] = variables or ["node_count", "data_generation_rate", "storage_capacity"]
    safe = safe_dataset_name(dataset)
    results_csv = ROOT / config["paths"]["results_csv"] / "article_scenarios"
    results_json = ROOT / config["paths"]["results_json"]
    results_tables = ROOT / config["paths"]["results_tables"]
    for path in [results_csv, results_json, results_tables]:
        path.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    run_outputs: List[Dict[str, Any]] = []
    actual_rounds = int(rounds if rounds is not None else config["assumed_reproducibility_settings"]["federated_learning"]["rounds"])

    for variable in selected_variables:
        points = build_article_scenario_points(
            config=config,
            variable=variable,
            base_node_count=base_node_count,
            base_data_generation_rate_mbps=base_data_generation_rate_mbps,
            base_storage_capacity_mb=base_storage_capacity_mb,
            smoke=bool(smoke),
        )
        for idx, point in enumerate(points):
            point_seed = int(seed if seed is not None else config.get("project", {}).get("random_seed", 42)) + idx + (97 * selected_variables.index(variable))
            # For smoke tests, keep runs tiny and deterministic.
            run_max_items = min(int(max_items), 12) if smoke else int(max_items)
            run_rounds = min(actual_rounds, 2) if smoke else actual_rounds
            scan = max_items_to_scan
            if smoke and scan is None:
                scan = min(run_max_items, 6)

            result = run_proposed_method_simulation(
                dataset=dataset,
                config_path=config_path,
                node_count=point.node_count,
                storage_capacity_mb=point.storage_capacity_mb,
                data_generation_rate_mbps=point.data_generation_rate_mbps,
                max_items=run_max_items,
                rounds=run_rounds,
                prepare_data=bool(prepare_data),
                build_network=bool(build_network),
                synthetic_smoke=bool(synthetic_smoke or smoke),
                seed=point_seed,
                max_items_to_scan=scan,
            )
            metrics = summarize_round_logs(result.round_logs, aggregate=aggregate)
            checks = validate_article_metric_ranges(metrics)
            row = {
                "dataset": safe,
                "method": "proposed",
                "scenario_variable": variable,
                "scenario_value": point.value,
                "node_count": point.node_count,
                "data_generation_rate_mbps": point.data_generation_rate_mbps,
                "storage_capacity_mb": point.storage_capacity_mb,
                "rounds": run_rounds,
                "max_items": run_max_items,
                "seed": point_seed,
                "aggregate": aggregate,
                "triggered_rounds": int(result.summary["final"].get("total_triggered_rounds", 0)),
                "accepted_migrations": int(result.summary["final"].get("total_accepted_migrations", 0)),
                "final_objective": float(result.summary["final"].get("objective", 0.0)),
                **metrics,
                **{f"check_{k}": bool(v) for k, v in checks.items()},
            }
            rows.append(row)
            run_outputs.append(
                {
                    "scenario_variable": variable,
                    "scenario_value": point.value,
                    "summary_json": result.summary["outputs"].get("summary_json"),
                    "round_logs_csv": result.summary["outputs"].get("round_logs_csv"),
                    "final_placement_csv": result.summary["outputs"].get("final_placement_csv"),
                    "global_model_npz": result.summary["outputs"].get("global_model_npz"),
                }
            )

    table = pd.DataFrame(rows)
    out_csv = results_csv / f"{safe}_phase6_article_scenarios.csv"
    table.to_csv(out_csv, index=False)
    csv_md5 = write_md5(out_csv)

    by_variable_paths: Dict[str, str] = {}
    by_variable_md5: Dict[str, str] = {}
    for variable, group in table.groupby("scenario_variable"):
        path = results_csv / f"{safe}_phase6_{variable}.csv"
        group.to_csv(path, index=False)
        by_variable_paths[str(variable)] = str(path)
        by_variable_md5[str(variable)] = write_md5(path)

    markdown_path = results_tables / f"{safe}_phase6_article_scenarios.md"
    markdown_parts = [f"# Phase 6 article scenarios — {safe}\n"]
    for variable, group in table.groupby("scenario_variable"):
        markdown_parts.append(f"## Scenario: {variable}\n")
        markdown_parts.append(_table_to_markdown(group))
        markdown_parts.append("\n")
    markdown_path.write_text("\n".join(markdown_parts), encoding="utf-8")
    markdown_md5 = write_md5(markdown_path)

    summary: Dict[str, Any] = {
        "phase": 6,
        "dataset": safe,
        "method": "proposed",
        "description": "Article evaluation scenarios for the integrated FL-aware distributed storage method.",
        "variables": list(selected_variables),
        "metric_columns": list(ARTICLE_METRIC_COLUMNS),
        "base_values": {
            "node_count": int(base_node_count),
            "data_generation_rate_mbps": float(base_data_generation_rate_mbps),
            "storage_capacity_mb": float(base_storage_capacity_mb),
            "max_items": int(max_items),
            "rounds": int(actual_rounds),
        },
        "smoke": bool(smoke),
        "synthetic_smoke": bool(synthetic_smoke or smoke),
        "row_count": int(len(table)),
        "outputs": {
            "combined_csv": str(out_csv),
            "combined_csv_md5": csv_md5,
            "by_variable_csv": by_variable_paths,
            "by_variable_csv_md5": by_variable_md5,
            "markdown_table": str(markdown_path),
            "markdown_table_md5": markdown_md5,
        },
        "run_outputs": run_outputs,
    }
    summary_path = results_json / f"{safe}_phase6_article_scenarios_summary.json"
    save_json(summary, summary_path)
    summary["outputs"]["summary_json"] = str(summary_path)

    return ScenarioRunResult(dataset=safe, scenario_table=table, summary=summary)


def parse_variables(raw: str) -> List[ScenarioVariable]:
    if raw.strip().lower() in {"all", "*"}:
        return ["node_count", "data_generation_rate", "storage_capacity"]
    values: List[ScenarioVariable] = []
    allowed = {"node_count", "data_generation_rate", "storage_capacity"}
    for part in raw.split(","):
        value = part.strip()
        if value not in allowed:
            raise ValueError(f"Unknown scenario variable '{value}'. Allowed: {sorted(allowed)}")
        values.append(value)  # type: ignore[arg-type]
    return values
