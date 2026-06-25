from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class IoTNode:
    """Engineering representation of one IoT/edge/fog node.

    The article models heterogeneous nodes with different storage capacity,
    residual energy, workload, link quality, and availability. This class stores
    those quantities in a simulation-friendly format.
    """

    node_id: int
    node_type: str
    storage_capacity_mb: float
    residual_energy_j: float
    processing_power_mips: float
    link_quality: float
    workload: float
    availability: float
    data_generation_rate_mbps: float
    x: float
    y: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def validate_node_frame(nodes: pd.DataFrame) -> None:
    """Validate node-state table columns and ranges."""
    required = {
        "node_id",
        "node_type",
        "storage_capacity_mb",
        "residual_energy_j",
        "processing_power_mips",
        "link_quality",
        "workload",
        "availability",
        "data_generation_rate_mbps",
        "x",
        "y",
    }
    missing = sorted(required.difference(nodes.columns))
    if missing:
        raise ValueError(f"Node table is missing columns: {missing}")
    if nodes["node_id"].duplicated().any():
        raise ValueError("node_id values must be unique.")
    if (nodes["storage_capacity_mb"] <= 0).any():
        raise ValueError("storage_capacity_mb must be positive for every node.")
    if (nodes["residual_energy_j"] < 0).any():
        raise ValueError("residual_energy_j must be non-negative for every node.")
    for col in ["link_quality", "workload", "availability"]:
        if not nodes[col].between(0.0, 1.0).all():
            raise ValueError(f"{col} must be in [0, 1].")


def nodes_from_dataframe(nodes: pd.DataFrame) -> List[IoTNode]:
    """Convert a node DataFrame to dataclass objects."""
    validate_node_frame(nodes)
    output: List[IoTNode] = []
    for row in nodes.sort_values("node_id").itertuples(index=False):
        output.append(
            IoTNode(
                node_id=int(row.node_id),
                node_type=str(row.node_type),
                storage_capacity_mb=float(row.storage_capacity_mb),
                residual_energy_j=float(row.residual_energy_j),
                processing_power_mips=float(row.processing_power_mips),
                link_quality=float(row.link_quality),
                workload=float(row.workload),
                availability=float(row.availability),
                data_generation_rate_mbps=float(row.data_generation_rate_mbps),
                x=float(row.x),
                y=float(row.y),
            )
        )
    return output


def dataframe_from_nodes(nodes: Iterable[IoTNode]) -> pd.DataFrame:
    """Convert node objects to a sorted DataFrame."""
    df = pd.DataFrame([node.to_dict() for node in nodes])
    if df.empty:
        raise ValueError("At least one node is required.")
    df = df.sort_values("node_id").reset_index(drop=True)
    validate_node_frame(df)
    return df


def complete_node_indicators(
    node_indicators: Optional[pd.DataFrame],
    node_count: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Return one indicator row per requested node.

    Phase 1 may produce indicators only for active nodes. The network simulator
    needs a complete topology with N requested nodes. Missing nodes are filled
    with light-load synthetic indicators, while existing indicators are preserved.
    """
    if node_count <= 0:
        raise ValueError("node_count must be positive.")

    base = pd.DataFrame({"node_id": np.arange(node_count, dtype=np.int64)})
    if node_indicators is not None and not node_indicators.empty:
        incoming = node_indicators.copy()
        incoming["node_id"] = pd.to_numeric(incoming["node_id"], errors="coerce").fillna(-1).astype(int)
        incoming = incoming[(incoming["node_id"] >= 0) & (incoming["node_id"] < node_count)]
        # Keep one row per node. Phase 1 already aggregates, but be defensive.
        incoming = incoming.groupby("node_id", as_index=False).first()
        base = base.merge(incoming, on="node_id", how="left")

    defaults = {
        "access_frequency": lambda n: rng.uniform(0.05, 0.25, size=n),
        "workload": lambda n: rng.uniform(0.10, 0.35, size=n),
        "estimated_residual_energy": lambda n: rng.uniform(0.65, 0.95, size=n),
        "estimated_link_quality": lambda n: rng.uniform(0.60, 0.95, size=n),
        "estimated_availability": lambda n: rng.uniform(0.75, 0.99, size=n),
        "mean_generation_rate_mbps": lambda n: rng.uniform(0.5, 2.0, size=n),
        "total_data_size_mb": lambda n: rng.uniform(1.0, 10.0, size=n),
        "item_count": lambda n: rng.integers(1, 6, size=n),
        "local_record_count": lambda n: rng.integers(1, 50, size=n),
    }
    for col, generator in defaults.items():
        if col not in base.columns:
            base[col] = np.nan
        mask = base[col].isna()
        if mask.any():
            base.loc[mask, col] = generator(int(mask.sum()))

    for col in ["access_frequency", "workload", "estimated_residual_energy", "estimated_link_quality", "estimated_availability"]:
        base[col] = pd.to_numeric(base[col], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    for col in ["mean_generation_rate_mbps", "total_data_size_mb"]:
        base[col] = pd.to_numeric(base[col], errors="coerce").fillna(0.0).clip(lower=0.0)
    return base.sort_values("node_id").reset_index(drop=True)
