from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

import numpy as np
import pandas as pd

from src.evaluation.metrics import ARTICLE_METRIC_COLUMNS, METRIC_DISPLAY_NAMES, validate_article_metric_ranges
from src.utils.io import save_json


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


def validate_metric_table(table: pd.DataFrame) -> Dict[str, Any]:
    missing = [col for col in ARTICLE_METRIC_COLUMNS if col not in table.columns]
    checks: Dict[str, Any] = {
        "missing_metric_columns": missing,
        "row_count": int(len(table)),
        "has_rows": bool(len(table) > 0),
        "all_metrics_present": bool(not missing),
        "finite_metrics": True,
        "range_checks": {},
    }
    if missing or table.empty:
        checks["finite_metrics"] = False if missing else True
        return checks
    for metric in ARTICLE_METRIC_COLUMNS:
        values = table[metric].astype(float).to_numpy()
        checks["range_checks"][metric] = {
            "finite": bool(np.all(np.isfinite(values))),
            "min": float(np.nanmin(values)) if len(values) else 0.0,
            "max": float(np.nanmax(values)) if len(values) else 0.0,
        }
        if not np.all(np.isfinite(values)):
            checks["finite_metrics"] = False
    checks["success_ratio_valid"] = bool(
        table["data_storage_retrieval_success_rate_percent"].astype(float).between(0.0, 100.0).all()
    )
    checks["non_negative_latency_energy_comm"] = bool(
        (table["average_data_access_latency_ms"].astype(float) >= 0).all()
        and (table["total_energy_consumption_joule"].astype(float) >= 0).all()
        and (table["communication_overhead_kb"].astype(float) >= 0).all()
    )
    checks["all_basic_checks_passed"] = bool(
        checks["has_rows"]
        and checks["all_metrics_present"]
        and checks["finite_metrics"]
        and checks["success_ratio_valid"]
        and checks["non_negative_latency_energy_comm"]
    )
    return checks


def write_phase8_validation_report(
    output_dir: Path,
    dataset: str,
    comparison_table: Optional[pd.DataFrame] = None,
    ablation_table: Optional[pd.DataFrame] = None,
    extra_summary: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / f"{dataset}_phase8_final_validation_report.md"
    summary_path = output_dir / f"{dataset}_phase8_final_validation_summary.json"

    comparison_checks = validate_metric_table(comparison_table) if comparison_table is not None else {"provided": False}
    ablation_checks = validate_metric_table(ablation_table) if ablation_table is not None else {"provided": False}

    parts = [f"# Phase 8 final validation report — {dataset}\n"]
    parts.append("## Validation scope\n")
    parts.append(
        "This report checks generated comparison and ablation outputs for metric completeness, finite values, "
        "non-negative latency/energy/communication values, and valid success-rate percentages."
    )
    parts.append("\n## Metric columns\n")
    metric_rows = pd.DataFrame(
        [{"metric_column": col, "display_name": METRIC_DISPLAY_NAMES.get(col, col)} for col in ARTICLE_METRIC_COLUMNS]
    )
    parts.append(metric_rows.to_markdown(index=False))

    parts.append("\n## Comparison table checks\n")
    parts.append(pd.DataFrame([comparison_checks]).to_markdown(index=False))

    parts.append("\n## Ablation table checks\n")
    parts.append(pd.DataFrame([ablation_checks]).to_markdown(index=False))

    if extra_summary:
        parts.append("\n## Output summary\n")
        flat_rows = []
        for key, value in extra_summary.items():
            flat_rows.append({"key": key, "value": str(value)})
        parts.append(pd.DataFrame(flat_rows).to_markdown(index=False))

    report_path.write_text("\n".join(parts), encoding="utf-8")
    report_md5 = write_md5(report_path)

    summary: Dict[str, Any] = {
        "phase": 8,
        "dataset": dataset,
        "comparison_checks": comparison_checks,
        "ablation_checks": ablation_checks,
        "outputs": {
            "validation_report_md": str(report_path),
            "validation_report_md5": report_md5,
        },
    }
    save_json(summary, summary_path)
    summary["outputs"]["validation_summary_json"] = str(summary_path)
    return summary
