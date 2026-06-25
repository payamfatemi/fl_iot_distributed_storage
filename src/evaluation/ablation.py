from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.evaluation.article_scenarios import ScenarioVariable, build_article_scenario_points, parse_variables
from src.evaluation.metrics import ARTICLE_METRIC_COLUMNS, METRIC_DISPLAY_NAMES, summarize_round_logs, validate_article_metric_ranges
from src.simulation.proposed_method import run_proposed_method_simulation, safe_dataset_name
from src.utils.config import ensure_project_dirs, load_yaml, validate_phase0_config
from src.utils.io import save_json
from src.utils.seed import set_seed

ROOT = Path(__file__).resolve().parents[2]

LOWER_IS_BETTER = {
    "average_data_access_latency_ms": True,
    "total_energy_consumption_joule": True,
    "communication_overhead_kb": True,
    "data_storage_retrieval_success_rate_percent": False,
}

VARIANT_ORDER = [
    "full_proposed",
    "no_federated_popularity",
    "no_node_suitability",
    "no_communication_term",
    "no_migration_penalty",
    "no_trigger_control",
    "static_placement",
]

ABLATION_VARIANTS: Dict[str, Dict[str, Any]] = {
    "full_proposed": {
        "display_name": "Full Proposed Method",
        "description": "Complete FL-aware storage, suitability score, objective terms, and trigger-based reconfiguration.",
        "popularity_mode": "federated",
        "overrides": {},
    },
    "no_federated_popularity": {
        "display_name": "w/o FL Demand Popularity",
        "description": "Uses uniform popularity instead of federated demand/popularity estimates.",
        "popularity_mode": "uniform",
        "overrides": {},
    },
    "no_node_suitability": {
        "display_name": "w/o Node Suitability",
        "description": "Removes the node-suitability penalty by setting lambda_node_suitability to zero.",
        "popularity_mode": "federated",
        "overrides": {
            "assumed_reproducibility_settings.objective_weights.lambda_node_suitability": 0.0,
        },
    },
    "no_communication_term": {
        "display_name": "w/o Communication Term",
        "description": "Removes the communication-overhead term from the placement objective by setting gamma_communication to zero.",
        "popularity_mode": "federated",
        "overrides": {
            "assumed_reproducibility_settings.objective_weights.gamma_communication": 0.0,
        },
    },
    "no_migration_penalty": {
        "display_name": "w/o Migration Penalty",
        "description": "Removes the migration-cost penalty from the objective by setting mu_migration to zero.",
        "popularity_mode": "federated",
        "overrides": {
            "assumed_reproducibility_settings.objective_weights.mu_migration": 0.0,
        },
    },
    "no_trigger_control": {
        "display_name": "w/o Trigger Control",
        "description": "Forces very sensitive reconfiguration by setting popularity and cost thresholds to zero.",
        "popularity_mode": "federated",
        "overrides": {
            "assumed_reproducibility_settings.reconfiguration_thresholds.tau_popularity": 0.0,
            "assumed_reproducibility_settings.reconfiguration_thresholds.tau_cost": 0.0,
        },
    },
    "static_placement": {
        "display_name": "Static Placement",
        "description": "Disables online reconfiguration by setting trigger thresholds to very large values.",
        "popularity_mode": "federated",
        "overrides": {
            "assumed_reproducibility_settings.reconfiguration_thresholds.tau_popularity": 1.0e9,
            "assumed_reproducibility_settings.reconfiguration_thresholds.tau_cost": 1.0e9,
        },
    },
}


@dataclass
class AblationRunResult:
    ablation_table: pd.DataFrame
    degradation_summary: pd.DataFrame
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


def _set_nested(config: Dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    cursor: Dict[str, Any] = config
    for part in parts[:-1]:
        if part not in cursor or not isinstance(cursor[part], dict):
            cursor[part] = {}
        cursor = cursor[part]
    cursor[parts[-1]] = value


def _apply_variant(base_config: Mapping[str, Any], variant_key: str) -> Dict[str, Any]:
    if variant_key not in ABLATION_VARIANTS:
        raise KeyError(f"Unknown ablation variant: {variant_key}")
    cfg = copy.deepcopy(dict(base_config))
    cfg.setdefault("project", {})["phase"] = 8
    variant = ABLATION_VARIANTS[variant_key]
    for dotted_key, value in variant.get("overrides", {}).items():
        _set_nested(cfg, dotted_key, value)
    cfg.setdefault("ablation_metadata", {})["variant_key"] = variant_key
    cfg["ablation_metadata"]["variant_display_name"] = variant["display_name"]
    cfg["ablation_metadata"]["variant_description"] = variant["description"]
    return cfg


def write_variant_config(base_config: Mapping[str, Any], variant_key: str, output_dir: Path, safe_dataset: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = _apply_variant(base_config, variant_key)
    path = output_dir / f"{safe_dataset}_phase8_{variant_key}_config.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    write_md5(path)
    return path


def _scenario_points(
    config: Dict[str, Any],
    scope: str,
    variables: Optional[Sequence[ScenarioVariable]],
    base_node_count: int,
    base_data_generation_rate_mbps: float,
    base_storage_capacity_mb: float,
    smoke: bool,
) -> List[Dict[str, Any]]:
    if scope == "fixed":
        return [
            {
                "scenario_variable": "fixed",
                "scenario_value": 0.0,
                "node_count": int(base_node_count),
                "data_generation_rate_mbps": float(base_data_generation_rate_mbps),
                "storage_capacity_mb": float(base_storage_capacity_mb),
            }
        ]
    if scope != "article_variables":
        raise ValueError("scope must be one of: fixed, article_variables")
    selected = variables or ["node_count", "data_generation_rate", "storage_capacity"]
    rows: List[Dict[str, Any]] = []
    for variable in selected:
        for point in build_article_scenario_points(
            config=config,
            variable=variable,
            base_node_count=base_node_count,
            base_data_generation_rate_mbps=base_data_generation_rate_mbps,
            base_storage_capacity_mb=base_storage_capacity_mb,
            smoke=smoke,
        ):
            rows.append(
                {
                    "scenario_variable": point.variable,
                    "scenario_value": point.value,
                    "node_count": point.node_count,
                    "data_generation_rate_mbps": point.data_generation_rate_mbps,
                    "storage_capacity_mb": point.storage_capacity_mb,
                }
            )
    return rows


def add_ablation_degradation_columns(table: pd.DataFrame) -> pd.DataFrame:
    out = table.copy()
    for metric in ARTICLE_METRIC_COLUMNS:
        out[f"degradation_vs_full__{metric}"] = 0.0

    group_cols = ["dataset", "scenario_variable", "scenario_value"]
    for _, group in out.groupby(group_cols, dropna=False):
        full_rows = group[group["variant_key"] == "full_proposed"]
        if full_rows.empty:
            continue
        full = full_rows.iloc[0]
        for idx, row in group.iterrows():
            for metric in ARTICLE_METRIC_COLUMNS:
                full_value = float(full[metric])
                variant_value = float(row[metric])
                if not np.isfinite(full_value) or abs(full_value) < 1e-12:
                    degradation = np.nan
                elif LOWER_IS_BETTER[metric]:
                    degradation = (variant_value - full_value) / full_value * 100.0
                else:
                    degradation = (full_value - variant_value) / full_value * 100.0
                out.loc[idx, f"degradation_vs_full__{metric}"] = float(degradation)
    return out


def build_degradation_summary(table: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    variants = table[table["variant_key"] != "full_proposed"].copy()
    for (variant_key, variant_name), group in variants.groupby(["variant_key", "variant_name"], dropna=False):
        row: Dict[str, Any] = {"variant_key": variant_key, "variant_name": variant_name}
        for metric in ARTICLE_METRIC_COLUMNS:
            col = f"degradation_vs_full__{metric}"
            row[f"mean_degradation__{metric}"] = float(group[col].mean()) if col in group else np.nan
            row[f"max_degradation__{metric}"] = float(group[col].max()) if col in group else np.nan
            row[f"min_degradation__{metric}"] = float(group[col].min()) if col in group else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _markdown_table(df: pd.DataFrame) -> str:
    cols = [
        "dataset",
        "variant_name",
        "scenario_variable",
        "scenario_value",
        "node_count",
        "data_generation_rate_mbps",
        "storage_capacity_mb",
        "triggered_rounds",
        "accepted_migrations",
        *ARTICLE_METRIC_COLUMNS,
    ]
    existing = [c for c in cols if c in df.columns]
    view = df[existing].copy()
    view = view.rename(columns={m: METRIC_DISPLAY_NAMES.get(m, m) for m in ARTICLE_METRIC_COLUMNS})
    return view.to_markdown(index=False)


def make_ablation_figures(table: pd.DataFrame, output_dir: Path, dataset: str) -> Dict[str, List[str]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: Dict[str, List[str]] = {}
    ordered_names = [ABLATION_VARIANTS[k]["display_name"] for k in VARIANT_ORDER if k in set(table["variant_key"])]
    for scenario_variable, group in table.groupby("scenario_variable", dropna=False):
        for metric in ARTICLE_METRIC_COLUMNS:
            subset = group.copy()
            fig, ax = plt.subplots(figsize=(10.5, 5.6))
            if str(scenario_variable) == "fixed" or subset["scenario_value"].nunique() <= 1:
                subset["variant_name"] = pd.Categorical(subset["variant_name"], categories=ordered_names, ordered=True)
                subset = subset.sort_values("variant_name")
                ax.bar(subset["variant_name"].astype(str), subset[metric].astype(float))
                ax.tick_params(axis="x", rotation=35)
                ax.set_xlabel("Ablation Variant")
            else:
                for variant_key in VARIANT_ORDER:
                    vdf = subset[subset["variant_key"] == variant_key].sort_values("scenario_value")
                    if vdf.empty:
                        continue
                    label = ABLATION_VARIANTS[variant_key]["display_name"]
                    ax.plot(vdf["scenario_value"].astype(float), vdf[metric].astype(float), marker="o", label=label)
                ax.set_xlabel(str(scenario_variable))
                ax.legend(fontsize=8)
            ax.set_ylabel(METRIC_DISPLAY_NAMES.get(metric, metric))
            ax.set_title(f"{dataset}: Ablation — {METRIC_DISPLAY_NAMES.get(metric, metric)} ({scenario_variable})")
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            stem = f"{dataset}_phase8_ablation_{scenario_variable}_{metric}"
            saved: List[str] = []
            for ext in ["png", "pdf"]:
                path = output_dir / f"{stem}.{ext}"
                fig.savefig(path, dpi=220 if ext == "png" else None, bbox_inches="tight")
                write_md5(path)
                saved.append(str(path))
            plt.close(fig)
            outputs[f"{scenario_variable}::{metric}"] = saved
    return outputs


def run_phase8_ablation_study(
    dataset: str,
    config_path: str | Path,
    variants: Optional[Sequence[str]] = None,
    scope: str = "fixed",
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
    make_figures: bool = True,
) -> AblationRunResult:
    """Run Phase 8 ablation analysis for the proposed article method.

    The ablation isolates the major proposed components: federated popularity,
    node suitability, communication-aware objective term, migration penalty, and
    trigger-based online reconfiguration.
    """
    config = load_yaml(config_path)
    validate_phase0_config(config)
    ensure_project_dirs(config, base_dir=ROOT)
    seed_value = int(seed if seed is not None else config.get("project", {}).get("random_seed", 42))
    set_seed(seed_value)

    safe = safe_dataset_name(dataset)
    selected_variants = list(variants or config.get("assumed_reproducibility_settings", {}).get("ablation_study", {}).get("variants", VARIANT_ORDER))
    unknown = [v for v in selected_variants if v not in ABLATION_VARIANTS]
    if unknown:
        raise KeyError("Unknown ablation variant(s): " + ", ".join(unknown))
    if "full_proposed" not in selected_variants:
        selected_variants = ["full_proposed", *selected_variants]

    results_csv = ROOT / config["paths"]["results_csv"] / "ablation"
    results_json = ROOT / config["paths"]["results_json"]
    results_tables = ROOT / config["paths"]["results_tables"]
    figures_dir = ROOT / config["paths"]["figures"] / "phase8_ablation"
    variant_config_dir = results_json / "ablation_configs"
    for path in [results_csv, results_json, results_tables, figures_dir, variant_config_dir]:
        path.mkdir(parents=True, exist_ok=True)

    points = _scenario_points(
        config=config,
        scope=scope,
        variables=variables,
        base_node_count=base_node_count,
        base_data_generation_rate_mbps=base_data_generation_rate_mbps,
        base_storage_capacity_mb=base_storage_capacity_mb,
        smoke=bool(smoke),
    )
    actual_rounds = int(rounds if rounds is not None else config["assumed_reproducibility_settings"]["federated_learning"]["rounds"])
    rows: List[Dict[str, Any]] = []
    run_outputs: List[Dict[str, Any]] = []

    for variant_index, variant_key in enumerate(selected_variants):
        variant = ABLATION_VARIANTS[variant_key]
        variant_config_path = write_variant_config(config, variant_key, variant_config_dir, safe)
        for point_index, point in enumerate(points):
            point_seed = seed_value + (variant_index * 1009) + point_index
            run_rounds = min(actual_rounds, 2) if smoke else actual_rounds
            run_max_items = min(int(max_items), 12) if smoke else int(max_items)
            scan = max_items_to_scan if max_items_to_scan is not None else (min(run_max_items, 6) if smoke else None)
            result = run_proposed_method_simulation(
                dataset=dataset,
                config_path=variant_config_path,
                node_count=int(point["node_count"]),
                storage_capacity_mb=float(point["storage_capacity_mb"]),
                data_generation_rate_mbps=float(point["data_generation_rate_mbps"]),
                max_items=run_max_items,
                rounds=run_rounds,
                prepare_data=bool(prepare_data),
                build_network=bool(build_network),
                synthetic_smoke=bool(synthetic_smoke or smoke),
                seed=point_seed,
                max_items_to_scan=scan,
                popularity_mode=str(variant.get("popularity_mode", "federated")),
            )
            metrics = summarize_round_logs(result.round_logs, aggregate=aggregate)
            checks = validate_article_metric_ranges(metrics)
            row: Dict[str, Any] = {
                "dataset": safe,
                "method": "Proposed FL-Aware Distributed Storage",
                "variant_key": variant_key,
                "variant_name": variant["display_name"],
                "variant_description": variant["description"],
                "scenario_variable": point["scenario_variable"],
                "scenario_value": float(point["scenario_value"]),
                "node_count": int(point["node_count"]),
                "data_generation_rate_mbps": float(point["data_generation_rate_mbps"]),
                "storage_capacity_mb": float(point["storage_capacity_mb"]),
                "rounds": int(run_rounds),
                "max_items": int(run_max_items),
                "seed": int(point_seed),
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
                    "variant_key": variant_key,
                    "scenario_variable": point["scenario_variable"],
                    "scenario_value": float(point["scenario_value"]),
                    "summary_json": result.summary["outputs"].get("summary_json"),
                    "round_logs_csv": result.summary["outputs"].get("round_logs_csv"),
                    "final_placement_csv": result.summary["outputs"].get("final_placement_csv"),
                    "global_model_npz": result.summary["outputs"].get("global_model_npz"),
                }
            )

    table = pd.DataFrame(rows)
    table["variant_key"] = pd.Categorical(table["variant_key"], categories=VARIANT_ORDER, ordered=True)
    table = table.sort_values(["scenario_variable", "scenario_value", "variant_key"]).reset_index(drop=True)
    table["variant_key"] = table["variant_key"].astype(str)
    table = add_ablation_degradation_columns(table)
    degradation = build_degradation_summary(table)

    ablation_csv = results_csv / f"{safe}_phase8_ablation.csv"
    table.to_csv(ablation_csv, index=False)
    ablation_csv_md5 = write_md5(ablation_csv)

    degradation_csv = results_csv / f"{safe}_phase8_ablation_degradation_summary.csv"
    degradation.to_csv(degradation_csv, index=False)
    degradation_csv_md5 = write_md5(degradation_csv)

    markdown_path = results_tables / f"{safe}_phase8_ablation.md"
    parts = [f"# Phase 8 ablation study — {safe}\n"]
    parts.append("## Ablation variants\n")
    variant_rows = pd.DataFrame(
        [
            {
                "variant_key": key,
                "variant_name": ABLATION_VARIANTS[key]["display_name"],
                "description": ABLATION_VARIANTS[key]["description"],
            }
            for key in selected_variants
        ]
    )
    parts.append(variant_rows.to_markdown(index=False))
    parts.append("\n## Metric table\n")
    for scenario_variable, group in table.groupby("scenario_variable", dropna=False):
        parts.append(f"### Scenario: {scenario_variable}\n")
        parts.append(_markdown_table(group))
        parts.append("\n")
    parts.append("## Degradation against the full proposed method\n")
    parts.append(degradation.to_markdown(index=False) if not degradation.empty else "No ablated variants available.")
    markdown_path.write_text("\n".join(parts), encoding="utf-8")
    markdown_md5 = write_md5(markdown_path)

    figure_outputs: Dict[str, List[str]] = {}
    if make_figures:
        figure_outputs = make_ablation_figures(table, figures_dir, safe)

    summary: Dict[str, Any] = {
        "phase": 8,
        "dataset": safe,
        "description": "Final validation and ablation study for the proposed FL-aware distributed storage method.",
        "scope": scope,
        "variants": selected_variants,
        "variant_policy": {key: ABLATION_VARIANTS[key] for key in selected_variants},
        "metric_columns": ARTICLE_METRIC_COLUMNS,
        "row_count": int(len(table)),
        "smoke": bool(smoke),
        "synthetic_smoke": bool(synthetic_smoke or smoke),
        "base_values": {
            "node_count": int(base_node_count),
            "data_generation_rate_mbps": float(base_data_generation_rate_mbps),
            "storage_capacity_mb": float(base_storage_capacity_mb),
            "max_items": int(max_items),
            "rounds": int(actual_rounds),
        },
        "outputs": {
            "ablation_csv": str(ablation_csv),
            "ablation_csv_md5": ablation_csv_md5,
            "degradation_csv": str(degradation_csv),
            "degradation_csv_md5": degradation_csv_md5,
            "markdown_table": str(markdown_path),
            "markdown_table_md5": markdown_md5,
            "figures": figure_outputs,
            "variant_configs_dir": str(variant_config_dir),
        },
        "run_outputs": run_outputs,
    }
    summary_path = results_json / f"{safe}_phase8_ablation_summary.json"
    save_json(summary, summary_path)
    summary["outputs"]["summary_json"] = str(summary_path)

    return AblationRunResult(ablation_table=table, degradation_summary=degradation, summary=summary)


def parse_phase8_variables(raw: str) -> List[ScenarioVariable]:
    return parse_variables(raw)
