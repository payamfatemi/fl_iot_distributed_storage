from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

DATA_ITEM_KEY_CANDIDATES = (
    "service",
    "proto",
    "protocol",
    "dst_ip",
    "destination_ip",
    "id_resp_h",
    "id_resp_p",
    "sensor",
    "sensor_id",
    "type",
    "label",
)


@dataclass
class DataItemResult:
    records: pd.DataFrame
    node_item_demand: pd.DataFrame
    node_indicators: pd.DataFrame
    item_metadata: pd.DataFrame
    metadata: Dict[str, object]


def _stable_hash(value: object, modulo: Optional[int] = None) -> int:
    digest = hashlib.md5(str(value).encode("utf-8", errors="ignore")).hexdigest()
    number = int(digest, 16)
    return number % modulo if modulo else number


def infer_data_item_key_columns(columns: Iterable[str]) -> List[str]:
    available = list(columns)
    keys = [c for c in DATA_ITEM_KEY_CANDIDATES if c in available]
    if keys:
        return keys[:3]
    fallback: List[str] = []
    for col in available:
        if any(token in col for token in ("proto", "service", "resp", "dst", "sensor", "type", "label")):
            fallback.append(col)
    return fallback[:3]


def assign_data_item_ids(
    df: pd.DataFrame,
    key_columns: Optional[Sequence[str]] = None,
    max_items: Optional[int] = None,
) -> pd.DataFrame:
    """Assign each record to a data item j.

    A data item is represented as a sensor stream, flow group, or record group,
    matching the article's implementation-oriented description.
    """
    out = df.copy()
    if key_columns is None:
        key_columns = infer_data_item_key_columns(out.columns)
    key_columns = [c for c in key_columns if c in out.columns]

    if key_columns:
        item_keys = out[list(key_columns)].astype("string").fillna("unknown").agg("|".join, axis=1)
        codes = pd.factorize(item_keys, sort=True)[0]
    else:
        # Fallback: divide the records into stable chunks.
        chunk_size = max(1, int(np.ceil(len(out) / float(max_items or 100))))
        codes = (np.arange(len(out), dtype=np.int64) // chunk_size).astype(np.int64)

    if max_items is not None and max_items > 0:
        codes = np.asarray([_stable_hash(code, max_items) for code in codes], dtype=np.int64)
    out["item_id"] = codes.astype(np.int64)
    return out


def _choose_size_column(df: pd.DataFrame) -> Optional[str]:
    if "raw_data_size_bytes" in df.columns:
        return "raw_data_size_bytes"
    for col in df.columns:
        if any(token in col for token in ("byte", "bytes", "size", "packet", "pkt")) and pd.api.types.is_numeric_dtype(df[col]):
            return col
    return None


def _choose_duration_column(df: pd.DataFrame) -> Optional[str]:
    if "raw_duration_seconds" in df.columns:
        return "raw_duration_seconds"
    for col in df.columns:
        if any(token in col for token in ("duration", "dur")) and pd.api.types.is_numeric_dtype(df[col]):
            return col
    return None


def build_node_item_demand(df: pd.DataFrame) -> pd.DataFrame:
    if "node_id" not in df.columns or "item_id" not in df.columns:
        raise ValueError("DataFrame must include node_id and item_id.")
    size_col = _choose_size_column(df)
    duration_col = _choose_duration_column(df)
    work = df.copy()
    if size_col is None:
        work["_data_size_bytes"] = 1024.0
        size_col = "_data_size_bytes"
    if duration_col is None:
        work["_duration_seconds"] = 1.0
        duration_col = "_duration_seconds"

    work[size_col] = pd.to_numeric(work[size_col], errors="coerce").fillna(1024.0).clip(lower=1.0)
    work[duration_col] = pd.to_numeric(work[duration_col], errors="coerce").fillna(1.0).clip(lower=1e-6)

    grouped = work.groupby(["node_id", "item_id"], as_index=False).agg(
        record_count=("record_id", "count"),
        total_data_size_bytes=(size_col, "sum"),
        total_duration_seconds=(duration_col, "sum"),
    )
    node_totals = grouped.groupby("node_id")["record_count"].transform("sum").replace(0, np.nan)
    grouped["p_hat_ij"] = (grouped["record_count"] / node_totals).fillna(0.0)
    grouped["data_size_mb"] = grouped["total_data_size_bytes"] / (1024.0 * 1024.0)
    grouped["generation_rate_mbps"] = (grouped["total_data_size_bytes"] * 8.0 / 1_000_000.0) / grouped[
        "total_duration_seconds"
    ].clip(lower=1e-6)
    return grouped.sort_values(["node_id", "item_id"]).reset_index(drop=True)


def build_node_indicators(records: pd.DataFrame, node_item_demand: pd.DataFrame) -> pd.DataFrame:
    node_records = records.groupby("node_id", as_index=False).agg(local_record_count=("record_id", "count"))
    node_sizes = node_item_demand.groupby("node_id", as_index=False).agg(
        total_data_size_mb=("data_size_mb", "sum"),
        mean_generation_rate_mbps=("generation_rate_mbps", "mean"),
        item_count=("item_id", "nunique"),
    )
    indicators = node_records.merge(node_sizes, on="node_id", how="left").fillna(0.0)

    max_records = max(float(indicators["local_record_count"].max()), 1.0)
    max_size = max(float(indicators["total_data_size_mb"].max()), 1e-9)
    max_rate = max(float(indicators["mean_generation_rate_mbps"].max()), 1e-9)

    indicators["access_frequency"] = indicators["local_record_count"] / max_records
    indicators["workload"] = np.clip(0.65 * indicators["access_frequency"] + 0.35 * (indicators["total_data_size_mb"] / max_size), 0, 1)
    indicators["estimated_residual_energy"] = np.clip(1.0 - 0.55 * indicators["workload"], 0.05, 1.0)
    indicators["estimated_link_quality"] = np.clip(1.0 - 0.40 * (indicators["mean_generation_rate_mbps"] / max_rate), 0.05, 1.0)
    indicators["estimated_availability"] = np.clip(
        0.70 + 0.20 * indicators["estimated_link_quality"] + 0.10 * indicators["estimated_residual_energy"],
        0.0,
        1.0,
    )
    indicators["estimated_communication_cost_kb"] = indicators["total_data_size_mb"] * 1024.0 * (1.0 + indicators["workload"])
    return indicators.sort_values("node_id").reset_index(drop=True)


def build_item_metadata(records: pd.DataFrame, node_item_demand: pd.DataFrame) -> pd.DataFrame:
    meta = records.groupby("item_id", as_index=False).agg(record_count=("record_id", "count"))
    demand = node_item_demand.groupby("item_id", as_index=False).agg(
        global_record_count=("record_count", "sum"),
        total_data_size_mb=("data_size_mb", "sum"),
        mean_generation_rate_mbps=("generation_rate_mbps", "mean"),
        active_node_count=("node_id", "nunique"),
    )
    meta = meta.merge(demand, on="item_id", how="left").fillna(0.0)
    total_records = max(float(meta["record_count"].sum()), 1.0)
    meta["initial_popularity"] = meta["record_count"] / total_records
    return meta.sort_values("item_id").reset_index(drop=True)


def construct_data_items(
    df: pd.DataFrame,
    key_columns: Optional[Sequence[str]] = None,
    max_items: Optional[int] = None,
) -> DataItemResult:
    records = assign_data_item_ids(df, key_columns=key_columns, max_items=max_items)
    node_item = build_node_item_demand(records)
    indicators = build_node_indicators(records, node_item)
    item_meta = build_item_metadata(records, node_item)
    metadata: Dict[str, object] = {
        "record_count": int(len(records)),
        "node_count": int(records["node_id"].nunique()) if "node_id" in records else 0,
        "data_item_count": int(records["item_id"].nunique()),
        "data_item_key_columns": list(key_columns) if key_columns else infer_data_item_key_columns(records.columns),
    }
    return DataItemResult(records=records, node_item_demand=node_item, node_indicators=indicators, item_metadata=item_meta, metadata=metadata)


def save_data_item_outputs(result: DataItemResult, dataset_name: str, processed_dir: str | Path) -> Dict[str, str]:
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    safe = dataset_name.lower().replace("-", "_").replace(" ", "_")
    paths = {
        "records_with_items": str(processed_dir / f"{safe}_records_with_nodes_items.csv"),
        "node_item_demand": str(processed_dir / f"{safe}_node_item_demand.csv"),
        "node_indicators": str(processed_dir / f"{safe}_node_indicators.csv"),
        "item_metadata": str(processed_dir / f"{safe}_data_items.csv"),
    }
    result.records.to_csv(paths["records_with_items"], index=False)
    result.node_item_demand.to_csv(paths["node_item_demand"], index=False)
    result.node_indicators.to_csv(paths["node_indicators"], index=False)
    result.item_metadata.to_csv(paths["item_metadata"], index=False)
    return paths
