from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


DEFAULT_FEATURE_COLUMNS = [
    "record_count_norm",
    "data_size_mb_norm",
    "generation_rate_mbps_norm",
    "initial_popularity",
    "active_node_count_norm",
    "access_frequency",
    "workload",
    "estimated_residual_energy",
    "estimated_link_quality",
    "estimated_availability",
    "estimated_communication_cost_norm",
]


@dataclass
class FeatureScaler:
    min_values: Dict[str, float]
    max_values: Dict[str, float]

    def transform(self, df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
        out = df.copy()
        for col in columns:
            values = pd.to_numeric(out[col], errors="coerce").fillna(0.0).astype(float)
            mn = float(self.min_values.get(col, values.min() if len(values) else 0.0))
            mx = float(self.max_values.get(col, values.max() if len(values) else 1.0))
            if abs(mx - mn) < 1e-12:
                out[col] = 0.0
            else:
                out[col] = ((values - mn) / (mx - mn)).clip(0.0, 1.0)
        return out


@dataclass
class FederatedTable:
    table: pd.DataFrame
    feature_columns: List[str]
    target_column: str
    item_ids: List[int]
    scaler: FeatureScaler
    metadata: Dict[str, object]


def _safe_numeric(series: pd.Series, default: float = 0.0) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(default).astype(float)


def _normalize_column(df: pd.DataFrame, source: str, target: str) -> None:
    values = _safe_numeric(df[source], 0.0)
    mn, mx = float(values.min()) if len(values) else 0.0, float(values.max()) if len(values) else 1.0
    if abs(mx - mn) < 1e-12:
        df[target] = 0.0
    else:
        df[target] = ((values - mn) / (mx - mn)).clip(0.0, 1.0)


def build_federated_training_table(
    node_item_demand: pd.DataFrame,
    node_indicators: pd.DataFrame,
    item_metadata: pd.DataFrame,
    target_column: str = "p_hat_ij",
) -> FederatedTable:
    """Create node-item feature rows for the demand-prediction FL task."""
    required = {"node_id", "item_id", target_column}
    missing = sorted(required.difference(node_item_demand.columns))
    if missing:
        raise ValueError(f"node_item_demand is missing columns: {missing}")
    table = node_item_demand.copy()
    table["node_id"] = pd.to_numeric(table["node_id"], errors="coerce").fillna(-1).astype(int)
    table["item_id"] = pd.to_numeric(table["item_id"], errors="coerce").fillna(-1).astype(int)
    table = table[(table["node_id"] >= 0) & (table["item_id"] >= 0)].copy()

    indicators = node_indicators.copy() if node_indicators is not None and not node_indicators.empty else pd.DataFrame()
    if not indicators.empty:
        indicators["node_id"] = pd.to_numeric(indicators["node_id"], errors="coerce").fillna(-1).astype(int)
        indicators = indicators.groupby("node_id", as_index=False).first()
        table = table.merge(indicators, on="node_id", how="left")

    items = item_metadata.copy() if item_metadata is not None and not item_metadata.empty else pd.DataFrame()
    if not items.empty:
        items["item_id"] = pd.to_numeric(items["item_id"], errors="coerce").fillna(-1).astype(int)
        items = items.groupby("item_id", as_index=False).first()
        table = table.merge(items, on="item_id", how="left", suffixes=("", "_item"))

    defaults = {
        "record_count": 0.0,
        "data_size_mb": 0.0,
        "generation_rate_mbps": 0.0,
        "initial_popularity": 0.0,
        "active_node_count": 1.0,
        "access_frequency": 0.0,
        "workload": 0.0,
        "estimated_residual_energy": 0.5,
        "estimated_link_quality": 0.5,
        "estimated_availability": 0.5,
        "estimated_communication_cost_kb": 0.0,
    }
    for col, default in defaults.items():
        if col not in table.columns:
            alt = f"{col}_item"
            if alt in table.columns:
                table[col] = table[alt]
            else:
                table[col] = default
        table[col] = _safe_numeric(table[col], default)

    _normalize_column(table, "record_count", "record_count_norm")
    _normalize_column(table, "data_size_mb", "data_size_mb_norm")
    _normalize_column(table, "generation_rate_mbps", "generation_rate_mbps_norm")
    _normalize_column(table, "active_node_count", "active_node_count_norm")
    _normalize_column(table, "estimated_communication_cost_kb", "estimated_communication_cost_norm")

    # Keep resource-aware indicators clipped to their physical [0,1] range.
    for col in ["access_frequency", "workload", "estimated_residual_energy", "estimated_link_quality", "estimated_availability", "initial_popularity"]:
        table[col] = _safe_numeric(table[col], 0.0).clip(0.0, 1.0)

    table[target_column] = _safe_numeric(table[target_column], 0.0).clip(0.0, 1.0)
    table = table.sort_values(["node_id", "item_id"]).reset_index(drop=True)
    feature_columns = [col for col in DEFAULT_FEATURE_COLUMNS if col in table.columns]
    scaler = FeatureScaler(
        min_values={col: float(table[col].min()) for col in feature_columns},
        max_values={col: float(table[col].max()) for col in feature_columns},
    )
    table = scaler.transform(table, feature_columns)
    item_ids = sorted(int(x) for x in table["item_id"].unique().tolist())
    return FederatedTable(
        table=table,
        feature_columns=feature_columns,
        target_column=target_column,
        item_ids=item_ids,
        scaler=scaler,
        metadata={
            "row_count": int(len(table)),
            "client_count": int(table["node_id"].nunique()),
            "item_count": int(len(item_ids)),
            "feature_count": int(len(feature_columns)),
            "target_column": target_column,
        },
    )


def local_item_distribution(
    client_rows: pd.DataFrame,
    item_ids: Sequence[int],
    prediction_values: Optional[np.ndarray] = None,
    observed_weight: float = 0.5,
    target_column: str = "p_hat_ij",
) -> Dict[int, float]:
    """Return a normalized local p_hat_ij distribution for a client."""
    if client_rows.empty:
        return {int(item): 0.0 for item in item_ids}
    work = client_rows[["item_id", target_column]].copy()
    work[target_column] = _safe_numeric(work[target_column], 0.0).clip(0.0, 1.0)
    observed = work.groupby("item_id")[target_column].mean().to_dict()

    predicted: Dict[int, float] = {}
    if prediction_values is not None and len(prediction_values) == len(client_rows):
        tmp = client_rows[["item_id"]].copy()
        tmp["pred"] = np.asarray(prediction_values, dtype=float).clip(0.0, 1.0)
        predicted = tmp.groupby("item_id")["pred"].mean().to_dict()

    values = {}
    for item in item_ids:
        obs = float(observed.get(item, 0.0))
        pred = float(predicted.get(item, obs))
        values[int(item)] = max(observed_weight * obs + (1.0 - observed_weight) * pred, 0.0)
    total = float(sum(values.values()))
    if total <= 0.0:
        present = set(int(x) for x in client_rows["item_id"].unique().tolist())
        if present:
            values = {int(item): (1.0 / len(present) if int(item) in present else 0.0) for item in item_ids}
        else:
            values = {int(item): 1.0 / max(len(item_ids), 1) for item in item_ids}
    else:
        values = {int(k): float(v / total) for k, v in values.items()}
    return values


def compute_global_popularity(updates: Iterable[object], item_ids: Sequence[int]) -> np.ndarray:
    """Compute p_j^(t) as weighted average of client local demand estimates."""
    item_ids = [int(x) for x in item_ids]
    accum = np.zeros(len(item_ids), dtype=float)
    total_weight = 0.0
    index = {item: idx for idx, item in enumerate(item_ids)}
    for update in updates:
        weight = float(max(getattr(update, "num_samples", 0), 0))
        if weight <= 0:
            continue
        local = getattr(update, "p_hat_by_item", {})
        for item, value in local.items():
            item = int(item)
            if item in index:
                accum[index[item]] += weight * float(value)
        total_weight += weight
    if total_weight <= 0.0 or accum.sum() <= 0.0:
        return np.ones(len(item_ids), dtype=float) / max(len(item_ids), 1)
    popularity = accum / total_weight
    return popularity / max(float(popularity.sum()), 1e-12)


def smooth_popularity(previous: np.ndarray, current: np.ndarray, momentum: float = 0.25) -> np.ndarray:
    prev = np.asarray(previous, dtype=float)
    cur = np.asarray(current, dtype=float)
    if prev.shape != cur.shape:
        raise ValueError("previous and current popularity vectors must have the same shape.")
    momentum = float(np.clip(momentum, 0.0, 1.0))
    out = (1.0 - momentum) * cur + momentum * prev
    return out / max(float(out.sum()), 1e-12)
