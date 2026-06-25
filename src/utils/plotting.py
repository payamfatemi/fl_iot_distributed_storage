from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence

import matplotlib.pyplot as plt
import pandas as pd

from src.evaluation.metrics import ARTICLE_METRIC_COLUMNS, METRIC_DISPLAY_NAMES

VARIABLE_DISPLAY = {
    "node_count": "Number of IoT Nodes",
    "data_generation_rate": "Data Generation Rate per Node (Mbps)",
    "storage_capacity": "Storage Capacity per Node (MB)",
}

VARIABLE_SHORT = {
    "node_count": "nodes",
    "data_generation_rate": "data_rate",
    "storage_capacity": "storage_capacity",
}

METRIC_FILE_STEMS = {
    "average_data_access_latency_ms": "average_data_access_latency",
    "total_energy_consumption_joule": "total_energy_consumption",
    "communication_overhead_kb": "communication_overhead",
    "data_storage_retrieval_success_rate_percent": "success_rate",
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


def _sorted_methods(df: pd.DataFrame) -> List[str]:
    preferred = [
        "Proposed FL-Aware Distributed Storage",
        "Hierarchical Distributed Storage",
        "Blockchain-Fog",
    ]
    existing = list(dict.fromkeys(df["method"].astype(str).tolist()))
    ordered = [m for m in preferred if m in existing]
    ordered.extend([m for m in existing if m not in ordered])
    return ordered


def save_single_metric_figure(
    table: pd.DataFrame,
    output_dir: Path,
    dataset: str,
    scenario_variable: str,
    metric: str,
) -> List[str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    subset = table[table["scenario_variable"] == scenario_variable].copy()
    if subset.empty:
        return []
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for method in _sorted_methods(subset):
        mdf = subset[subset["method"].astype(str) == method].sort_values("scenario_value")
        label = "Proposed" if method == "Proposed FL-Aware Distributed Storage" else method
        ax.plot(mdf["scenario_value"].astype(float), mdf[metric].astype(float), marker="o", label=label)
    ax.set_xlabel(VARIABLE_DISPLAY.get(scenario_variable, scenario_variable))
    ax.set_ylabel(METRIC_DISPLAY_NAMES.get(metric, metric))
    ax.set_title(f"{dataset}: {METRIC_DISPLAY_NAMES.get(metric, metric)} vs {VARIABLE_DISPLAY.get(scenario_variable, scenario_variable)}")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    stem = f"{dataset}_phase7_{VARIABLE_SHORT.get(scenario_variable, scenario_variable)}_{METRIC_FILE_STEMS.get(metric, metric)}"
    outputs: List[str] = []
    for ext in ["png", "pdf"]:
        path = output_dir / f"{stem}.{ext}"
        fig.savefig(path, dpi=220 if ext == "png" else None)
        write_md5(path)
        outputs.append(str(path))
    plt.close(fig)
    return outputs


def save_article_composite_figure(
    table: pd.DataFrame,
    output_dir: Path,
    dataset: str,
    metric: str,
) -> List[str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    variables = ["node_count", "data_generation_rate", "storage_capacity"]
    available = [v for v in variables if not table[table["scenario_variable"] == v].empty]
    if not available:
        return []

    fig, axes = plt.subplots(1, len(available), figsize=(6.0 * len(available), 4.8), squeeze=False)
    for ax, variable in zip(axes[0], available):
        subset = table[table["scenario_variable"] == variable].copy()
        for method in _sorted_methods(subset):
            mdf = subset[subset["method"].astype(str) == method].sort_values("scenario_value")
            label = "Proposed" if method == "Proposed FL-Aware Distributed Storage" else method
            ax.plot(mdf["scenario_value"].astype(float), mdf[metric].astype(float), marker="o", label=label)
        ax.set_xlabel(VARIABLE_DISPLAY.get(variable, variable))
        ax.set_ylabel(METRIC_DISPLAY_NAMES.get(metric, metric))
        ax.set_title(VARIABLE_DISPLAY.get(variable, variable))
        ax.grid(True, alpha=0.3)
    axes[0][-1].legend(loc="best")
    fig.suptitle(f"{dataset}: {METRIC_DISPLAY_NAMES.get(metric, metric)}", y=1.03)
    fig.tight_layout()

    stem = f"{dataset}_phase7_composite_{METRIC_FILE_STEMS.get(metric, metric)}"
    outputs: List[str] = []
    for ext in ["png", "pdf"]:
        path = output_dir / f"{stem}.{ext}"
        fig.savefig(path, dpi=220 if ext == "png" else None, bbox_inches="tight")
        write_md5(path)
        outputs.append(str(path))
    plt.close(fig)
    return outputs


def make_all_article_figures(comparison_table: pd.DataFrame, output_dir: Path, dataset: str) -> Dict[str, List[str]]:
    outputs: Dict[str, List[str]] = {}
    for variable in ["node_count", "data_generation_rate", "storage_capacity"]:
        for metric in ARTICLE_METRIC_COLUMNS:
            key = f"single::{variable}::{metric}"
            outputs[key] = save_single_metric_figure(comparison_table, output_dir, dataset, variable, metric)
    for metric in ARTICLE_METRIC_COLUMNS:
        key = f"composite::{metric}"
        outputs[key] = save_article_composite_figure(comparison_table, output_dir, dataset, metric)
    return outputs
