from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Optional

import numpy as np
import pandas as pd


ARTICLE_METRIC_COLUMNS = [
    "average_data_access_latency_ms",
    "total_energy_consumption_joule",
    "communication_overhead_kb",
    "data_storage_retrieval_success_rate_percent",
]


METRIC_DISPLAY_NAMES = {
    "average_data_access_latency_ms": "Average Data Access Latency (ms)",
    "total_energy_consumption_joule": "Total Energy Consumption (J)",
    "communication_overhead_kb": "Communication/Overhead Cost (KB)",
    "data_storage_retrieval_success_rate_percent": "Data Storage/Retrieval Success Rate (%)",
}


@dataclass(frozen=True)
class MetricFormulaResult:
    """Container for the four article-aligned evaluation metrics."""

    average_data_access_latency_ms: float
    total_energy_consumption_joule: float
    communication_overhead_kb: float
    data_storage_retrieval_success_rate_percent: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "average_data_access_latency_ms": float(self.average_data_access_latency_ms),
            "total_energy_consumption_joule": float(self.total_energy_consumption_joule),
            "communication_overhead_kb": float(self.communication_overhead_kb),
            "data_storage_retrieval_success_rate_percent": float(self.data_storage_retrieval_success_rate_percent),
        }


def average_data_access_latency_ms(request_times: Iterable[float], receive_times: Iterable[float]) -> float:
    """Eq. (18): average response delay over requests."""
    req = np.asarray(list(request_times), dtype=float)
    recv = np.asarray(list(receive_times), dtype=float)
    if req.shape != recv.shape:
        raise ValueError("request_times and receive_times must have the same shape.")
    if req.size == 0:
        return 0.0
    return float(np.mean(recv - req))


def total_energy_consumption_joule(tx_energy: Iterable[float], rx_energy: Iterable[float], proc_energy: Iterable[float]) -> float:
    """Eq. (19): total node energy for transmission, reception, and processing/storage."""
    tx = np.asarray(list(tx_energy), dtype=float)
    rx = np.asarray(list(rx_energy), dtype=float)
    proc = np.asarray(list(proc_energy), dtype=float)
    if not (tx.shape == rx.shape == proc.shape):
        raise ValueError("tx_energy, rx_energy, and proc_energy must have the same shape.")
    return float(np.sum(tx + rx + proc))


def communication_overhead_kb(bytes_tx: Iterable[float], bytes_rx: Iterable[float], evaluation_time_seconds: float) -> float:
    """Eq. (20): communication overhead per evaluation interval, returned in KB/s-like units.

    The article writes the numerator in bytes and divides by T. The code converts bytes to KB
    before division so outputs are easier to compare with the article figures, which report KB.
    """
    if evaluation_time_seconds <= 0:
        raise ValueError("evaluation_time_seconds must be positive.")
    tx = np.asarray(list(bytes_tx), dtype=float)
    rx = np.asarray(list(bytes_rx), dtype=float)
    if tx.shape != rx.shape:
        raise ValueError("bytes_tx and bytes_rx must have the same shape.")
    return float(np.sum(tx + rx) / 1024.0 / float(evaluation_time_seconds))


def data_storage_retrieval_success_rate(successful_operations: int, total_operations: int) -> float:
    """Eq. (21): successful storage/retrieval operations divided by total operations."""
    if total_operations <= 0:
        return 0.0
    if successful_operations < 0:
        raise ValueError("successful_operations cannot be negative.")
    successful = min(int(successful_operations), int(total_operations))
    return float(successful / int(total_operations) * 100.0)


def summarize_round_logs(round_logs: pd.DataFrame, aggregate: str = "final") -> Dict[str, float]:
    """Extract article metrics from a proposed-method round-log table.

    Parameters
    ----------
    round_logs:
        Output produced by ``run_proposed_method_simulation``.
    aggregate:
        ``final`` uses the last round, matching final evaluation; ``mean`` averages rounds
        1..R and ignores initialization round 0 when possible.
    """
    missing = [col for col in ARTICLE_METRIC_COLUMNS if col not in round_logs.columns]
    if missing:
        raise KeyError("round_logs is missing metric columns: " + ", ".join(missing))
    if round_logs.empty:
        return {col: 0.0 for col in ARTICLE_METRIC_COLUMNS}

    if aggregate == "final":
        row = round_logs.iloc[-1]
        return {col: float(row[col]) for col in ARTICLE_METRIC_COLUMNS}
    if aggregate == "mean":
        table = round_logs.copy()
        if "round" in table.columns and len(table) > 1:
            table = table[table["round"].astype(int) > 0]
        return {col: float(table[col].mean()) for col in ARTICLE_METRIC_COLUMNS}
    if aggregate == "best":
        return {
            "average_data_access_latency_ms": float(round_logs["average_data_access_latency_ms"].min()),
            "total_energy_consumption_joule": float(round_logs["total_energy_consumption_joule"].min()),
            "communication_overhead_kb": float(round_logs["communication_overhead_kb"].min()),
            "data_storage_retrieval_success_rate_percent": float(round_logs["data_storage_retrieval_success_rate_percent"].max()),
        }
    raise ValueError("aggregate must be one of: final, mean, best")


def add_improvement_columns(df: pd.DataFrame, baseline_row: Optional[Mapping[str, float]] = None) -> pd.DataFrame:
    """Add percent-change helper columns against a baseline row.

    Lower is better for latency, energy, and communication. Higher is better for success ratio.
    This helper is mostly useful in later phases when baselines are added, but Phase 6 keeps it
    here because scenario tables already need consistent metric semantics.
    """
    out = df.copy()
    if baseline_row is None:
        return out
    for col in ARTICLE_METRIC_COLUMNS:
        base = float(baseline_row.get(col, np.nan))
        if not np.isfinite(base) or abs(base) < 1e-12:
            out[f"{col}_improvement_percent"] = np.nan
            continue
        if col == "data_storage_retrieval_success_rate_percent":
            out[f"{col}_improvement_percent"] = (out[col].astype(float) - base) / base * 100.0
        else:
            out[f"{col}_improvement_percent"] = (base - out[col].astype(float)) / base * 100.0
    return out


def validate_article_metric_ranges(metrics: Mapping[str, float]) -> Dict[str, bool]:
    """Return simple range checks for metric sanity."""
    return {
        "latency_non_negative": float(metrics.get("average_data_access_latency_ms", 0.0)) >= 0.0,
        "energy_non_negative": float(metrics.get("total_energy_consumption_joule", 0.0)) >= 0.0,
        "communication_non_negative": float(metrics.get("communication_overhead_kb", 0.0)) >= 0.0,
        "success_ratio_percent_range": 0.0 <= float(metrics.get("data_storage_retrieval_success_rate_percent", 0.0)) <= 100.0,
    }
