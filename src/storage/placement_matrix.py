from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd


def create_empty_placement(node_count: int, item_count: int, dtype: type = np.int8) -> np.ndarray:
    """Create the binary placement matrix x[i, j]."""
    if node_count <= 0:
        raise ValueError("node_count must be positive.")
    if item_count <= 0:
        raise ValueError("item_count must be positive.")
    return np.zeros((int(node_count), int(item_count)), dtype=dtype)


def validate_placement_matrix(x: np.ndarray, node_count: int | None = None, item_count: int | None = None) -> np.ndarray:
    """Validate x[i, j] as the article's binary storage-placement variable."""
    arr = np.asarray(x)
    if arr.ndim != 2:
        raise ValueError(f"placement matrix must be 2D; got shape {arr.shape}.")
    if node_count is not None and arr.shape[0] != int(node_count):
        raise ValueError(f"placement matrix has {arr.shape[0]} nodes, expected {node_count}.")
    if item_count is not None and arr.shape[1] != int(item_count):
        raise ValueError(f"placement matrix has {arr.shape[1]} items, expected {item_count}.")
    if not np.isin(arr, [0, 1]).all():
        raise ValueError("placement matrix must be binary with values 0 or 1.")
    return arr.astype(np.int8, copy=False)


def replica_counts(x: np.ndarray) -> np.ndarray:
    """Return the number of replicas for each data item."""
    arr = validate_placement_matrix(x)
    return arr.sum(axis=0).astype(int)


def node_storage_load_mb(x: np.ndarray, item_sizes_mb: Iterable[float]) -> np.ndarray:
    """Return total stored MB per node."""
    arr = validate_placement_matrix(x)
    sizes = np.asarray(list(item_sizes_mb), dtype=float)
    if sizes.ndim != 1 or sizes.shape[0] != arr.shape[1]:
        raise ValueError("item_sizes_mb must be a 1D array with one value per item.")
    if (sizes <= 0).any():
        raise ValueError("item sizes must be positive.")
    return arr @ sizes


def item_hosts(x: np.ndarray) -> Dict[int, List[int]]:
    """Return host-node ids for every item."""
    arr = validate_placement_matrix(x)
    return {int(j): np.where(arr[:, j] == 1)[0].astype(int).tolist() for j in range(arr.shape[1])}


def node_items(x: np.ndarray) -> Dict[int, List[int]]:
    """Return item ids hosted by every node."""
    arr = validate_placement_matrix(x)
    return {int(i): np.where(arr[i, :] == 1)[0].astype(int).tolist() for i in range(arr.shape[0])}


def placement_to_dataframe(x: np.ndarray) -> pd.DataFrame:
    """Convert x[i, j] to a long table of active placements."""
    arr = validate_placement_matrix(x)
    rows: List[Tuple[int, int]] = []
    active = np.argwhere(arr == 1)
    for i, j in active:
        rows.append((int(i), int(j)))
    return pd.DataFrame(rows, columns=["node_id", "item_id"])


def save_placement_matrix(x: np.ndarray, path: str | Path) -> str:
    """Save the binary placement matrix as .npy."""
    arr = validate_placement_matrix(x)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, arr)
    return str(p)


def load_placement_matrix(path: str | Path) -> np.ndarray:
    """Load a binary placement matrix from .npy."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Placement matrix not found: {p}")
    return validate_placement_matrix(np.load(p, allow_pickle=False))
