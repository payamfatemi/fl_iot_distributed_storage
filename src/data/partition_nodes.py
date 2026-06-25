from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

NODE_KEY_CANDIDATES = (
    "device",
    "device_id",
    "sensor",
    "sensor_id",
    "src_ip",
    "source_ip",
    "id_orig_h",
    "id_resp_h",
    "ip_src",
    "srcaddr",
    "source",
    "host",
)


@dataclass
class NodePartitionResult:
    dataframe: pd.DataFrame
    node_summary: pd.DataFrame
    metadata: Dict[str, object]


def stable_hash_to_int(value: object, modulo: int) -> int:
    text = str(value).encode("utf-8", errors="ignore")
    digest = hashlib.md5(text).hexdigest()
    return int(digest, 16) % modulo


def infer_node_key_columns(columns: Iterable[str]) -> List[str]:
    available = list(columns)
    keys: List[str] = []
    for candidate in NODE_KEY_CANDIDATES:
        if candidate in available:
            keys.append(candidate)
    if keys:
        return keys[:2]
    # Weak fallback: any column containing ip/device/sensor/source.
    for col in available:
        if any(token in col for token in ("ip", "device", "sensor", "source", "host")):
            keys.append(col)
    return keys[:2]


def assign_node_ids(
    df: pd.DataFrame,
    node_count: int,
    key_columns: Optional[Sequence[str]] = None,
    strategy: str = "hash",
) -> pd.DataFrame:
    """Assign each record to an IoT/edge/fog node.

    When real device/source identifiers are present, records are hashed by those
    identifiers. If no such fields exist, records are distributed by row index.
    """
    if node_count <= 0:
        raise ValueError("node_count must be positive.")
    out = df.copy()
    if key_columns is None:
        key_columns = infer_node_key_columns(out.columns)
    key_columns = [c for c in key_columns if c in out.columns]

    if strategy == "round_robin" or not key_columns:
        out["node_id"] = np.arange(len(out), dtype=np.int64) % node_count
    elif strategy == "hash":
        key_values = out[list(key_columns)].astype("string").fillna("unknown").agg("|".join, axis=1)
        out["node_id"] = key_values.map(lambda v: stable_hash_to_int(v, node_count)).astype(np.int64)
    else:
        raise ValueError(f"Unknown node partition strategy: {strategy}")
    return out


def summarize_node_partitions(df: pd.DataFrame) -> pd.DataFrame:
    if "node_id" not in df.columns:
        raise ValueError("DataFrame must include node_id before summarization.")
    grouped = df.groupby("node_id", as_index=False).agg(record_count=("record_id", "count"))
    grouped["local_dataset_fraction"] = grouped["record_count"] / max(float(len(df)), 1.0)
    grouped["local_dataset_size"] = grouped["record_count"]
    return grouped.sort_values("node_id").reset_index(drop=True)


def partition_by_nodes(
    df: pd.DataFrame,
    node_count: int,
    key_columns: Optional[Sequence[str]] = None,
    strategy: str = "hash",
) -> NodePartitionResult:
    out = assign_node_ids(df=df, node_count=node_count, key_columns=key_columns, strategy=strategy)
    summary = summarize_node_partitions(out)
    metadata: Dict[str, object] = {
        "requested_node_count": int(node_count),
        "active_node_count": int(summary["node_id"].nunique()),
        "min_records_per_active_node": int(summary["record_count"].min()) if not summary.empty else 0,
        "max_records_per_active_node": int(summary["record_count"].max()) if not summary.empty else 0,
        "partition_strategy": strategy,
        "node_key_columns": list(key_columns) if key_columns else infer_node_key_columns(df.columns),
    }
    return NodePartitionResult(dataframe=out, node_summary=summary, metadata=metadata)
