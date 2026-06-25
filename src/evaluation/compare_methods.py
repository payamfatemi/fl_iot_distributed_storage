from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.baselines.blockchain_fog import build_blockchain_fog_rows
from src.baselines.hierarchical_storage import build_hierarchical_storage_rows
from src.evaluation.article_scenarios import ScenarioVariable, parse_variables, run_article_evaluation_scenarios
from src.evaluation.metrics import ARTICLE_METRIC_COLUMNS, METRIC_DISPLAY_NAMES
from src.simulation.proposed_method import safe_dataset_name
from src.utils.config import ensure_project_dirs, load_yaml, validate_phase0_config
from src.utils.io import save_json
from src.utils.plotting import make_all_article_figures
from src.utils.seed import set_seed

ROOT = Path(__file__).resolve().parents[2]

LOWER_IS_BETTER = {
    "average_data_access_latency_ms": True,
    "total_energy_consumption_joule": True,
    "communication_overhead_kb": True,
    "data_storage_retrieval_success_rate_percent": False,
}

METHOD_ORDER = [
    "Proposed FL-Aware Distributed Storage",
    "Hierarchical Distributed Storage",
    "Blockchain-Fog",
]

METHOD_SHORT_NAMES = {
    "Proposed FL-Aware Distributed Storage": "Proposed",
    "Hierarchical Distributed Storage": "Hierarchical Distributed Storage",
    "Blockchain-Fog": "Blockchain-Fog",
}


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


def standardize_proposed_method_name(proposed_table: pd.DataFrame) -> pd.DataFrame:
    out = proposed_table.copy()
    out["method"] = "Proposed FL-Aware Distributed Storage"
    out["baseline_type"] = "article_proposed_method"
    return out


def build_comparison_table(proposed_table: pd.DataFrame) -> pd.DataFrame:
    proposed = standardize_proposed_method_name(proposed_table)
    hierarchical = build_hierarchical_storage_rows(proposed)
    blockchain = build_blockchain_fog_rows(proposed)
    combined = pd.concat([proposed, hierarchical, blockchain], ignore_index=True, sort=False)
    combined["method"] = pd.Categorical(combined["method"], categories=METHOD_ORDER, ordered=True)
    combined = combined.sort_values(["dataset", "scenario_variable", "scenario_value", "method"]).reset_index(drop=True)
    combined["method"] = combined["method"].astype(str)
    return combined


def add_pairwise_improvements(comparison_table: pd.DataFrame) -> pd.DataFrame:
    """Add proposed-vs-baseline improvement columns to every row.

    For baseline rows the value shows how much the proposed method improves over that
    baseline at the same dataset/scenario point. Proposed rows are set to 0.0.
    """
    out = comparison_table.copy()
    for metric in ARTICLE_METRIC_COLUMNS:
        out[f"proposed_improvement_vs_method__{metric}"] = 0.0

    group_cols = ["dataset", "scenario_variable", "scenario_value"]
    for _, group in out.groupby(group_cols, dropna=False):
        proposed_rows = group[group["method"] == "Proposed FL-Aware Distributed Storage"]
        if proposed_rows.empty:
            continue
        proposed = proposed_rows.iloc[0]
        for idx, row in group.iterrows():
            for metric in ARTICLE_METRIC_COLUMNS:
                proposed_value = float(proposed[metric])
                method_value = float(row[metric])
                if abs(method_value) < 1e-12:
                    improvement = np.nan
                elif LOWER_IS_BETTER[metric]:
                    improvement = (method_value - proposed_value) / method_value * 100.0
                else:
                    improvement = (proposed_value - method_value) / method_value * 100.0
                out.loc[idx, f"proposed_improvement_vs_method__{metric}"] = float(improvement)
    return out


def _markdown_table(df: pd.DataFrame) -> str:
    cols = [
        "dataset",
        "method",
        "scenario_variable",
        "scenario_value",
        "node_count",
        "data_generation_rate_mbps",
        "storage_capacity_mb",
        *ARTICLE_METRIC_COLUMNS,
    ]
    existing = [c for c in cols if c in df.columns]
    view = df[existing].copy()
    view = view.rename(columns={m: METRIC_DISPLAY_NAMES.get(m, m) for m in ARTICLE_METRIC_COLUMNS})
    return view.to_markdown(index=False)


def _improvement_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    baseline_df = df[df["method"] != "Proposed FL-Aware Distributed Storage"].copy()
    for method, group in baseline_df.groupby("method"):
        row: Dict[str, Any] = {"baseline_method": method}
        for metric in ARTICLE_METRIC_COLUMNS:
            col = f"proposed_improvement_vs_method__{metric}"
            row[f"mean_improvement__{metric}"] = float(group[col].mean()) if col in group else np.nan
            row[f"min_improvement__{metric}"] = float(group[col].min()) if col in group else np.nan
            row[f"max_improvement__{metric}"] = float(group[col].max()) if col in group else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def run_phase7_method_comparison(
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
    make_figures: bool = True,
) -> Dict[str, Any]:
    """Run the proposed method, construct baselines, create tables, and save figures."""
    config = load_yaml(config_path)
    validate_phase0_config(config)
    ensure_project_dirs(config, base_dir=ROOT)
    set_seed(int(seed if seed is not None else config.get("project", {}).get("random_seed", 42)))

    safe = safe_dataset_name(dataset)
    results_csv = ROOT / config["paths"]["results_csv"] / "comparisons"
    results_json = ROOT / config["paths"]["results_json"]
    results_tables = ROOT / config["paths"]["results_tables"]
    figures_dir = ROOT / config["paths"]["figures"] / "phase7"
    for path in [results_csv, results_json, results_tables, figures_dir]:
        path.mkdir(parents=True, exist_ok=True)

    proposed_result = run_article_evaluation_scenarios(
        dataset=dataset,
        config_path=config_path,
        variables=variables,
        base_node_count=base_node_count,
        base_storage_capacity_mb=base_storage_capacity_mb,
        base_data_generation_rate_mbps=base_data_generation_rate_mbps,
        max_items=max_items,
        rounds=rounds,
        prepare_data=prepare_data,
        build_network=build_network,
        synthetic_smoke=synthetic_smoke,
        smoke=smoke,
        seed=seed,
        max_items_to_scan=max_items_to_scan,
        aggregate=aggregate,
    )

    comparison = build_comparison_table(proposed_result.scenario_table)
    comparison = add_pairwise_improvements(comparison)
    improvement = _improvement_summary(comparison)

    combined_csv = results_csv / f"{safe}_phase7_method_comparison.csv"
    comparison.to_csv(combined_csv, index=False)
    combined_csv_md5 = write_md5(combined_csv)

    improvement_csv = results_csv / f"{safe}_phase7_improvement_summary.csv"
    improvement.to_csv(improvement_csv, index=False)
    improvement_csv_md5 = write_md5(improvement_csv)

    markdown_path = results_tables / f"{safe}_phase7_method_comparison.md"
    parts = [f"# Phase 7 method comparison — {safe}\n"]
    for variable, group in comparison.groupby("scenario_variable"):
        parts.append(f"## Scenario: {variable}\n")
        parts.append(_markdown_table(group))
        parts.append("\n")
    parts.append("## Mean proposed-method improvement over baselines\n")
    parts.append(improvement.to_markdown(index=False) if not improvement.empty else "No baselines available.")
    markdown_path.write_text("\n".join(parts), encoding="utf-8")
    markdown_md5 = write_md5(markdown_path)

    figure_outputs: Dict[str, List[str]] = {}
    if make_figures:
        figure_outputs = make_all_article_figures(
            comparison_table=comparison,
            output_dir=figures_dir,
            dataset=safe,
        )

    summary: Dict[str, Any] = {
        "phase": 7,
        "dataset": safe,
        "description": "Baselines, comparison tables, and article-style figures.",
        "methods": METHOD_ORDER,
        "variables": list(variables or ["node_count", "data_generation_rate", "storage_capacity"]),
        "metric_columns": ARTICLE_METRIC_COLUMNS,
        "baseline_policy": (
            "Hierarchical Distributed Storage and Blockchain-Fog are deterministic, "
            "article-aligned proxy baselines because the manuscript names the baselines "
            "but does not provide executable baseline implementations."
        ),
        "smoke": bool(smoke),
        "synthetic_smoke": bool(synthetic_smoke or smoke),
        "row_count": int(len(comparison)),
        "outputs": {
            "comparison_csv": str(combined_csv),
            "comparison_csv_md5": combined_csv_md5,
            "improvement_csv": str(improvement_csv),
            "improvement_csv_md5": improvement_csv_md5,
            "markdown_table": str(markdown_path),
            "markdown_table_md5": markdown_md5,
            "figures": figure_outputs,
            "proposed_phase6_summary_json": proposed_result.summary.get("outputs", {}).get("summary_json"),
        },
    }
    summary_path = results_json / f"{safe}_phase7_method_comparison_summary.json"
    save_json(summary, summary_path)
    summary["outputs"]["summary_json"] = str(summary_path)
    return summary


def parse_phase7_variables(raw: str) -> List[ScenarioVariable]:
    return parse_variables(raw)
