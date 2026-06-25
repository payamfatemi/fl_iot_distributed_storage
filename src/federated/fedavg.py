from __future__ import annotations

from typing import Dict, Iterable, List, Protocol

import numpy as np


class HasParameters(Protocol):
    num_samples: int
    parameters: Dict[str, np.ndarray]


def aggregate_parameters(updates: Iterable[HasParameters]) -> Dict[str, np.ndarray]:
    """FedAvg aggregation weighted by local data size."""
    updates = list(updates)
    if not updates:
        raise ValueError("FedAvg requires at least one client update.")
    total = float(sum(max(int(update.num_samples), 0) for update in updates))
    if total <= 0:
        total = float(len(updates))
        weights = [1.0 / total for _ in updates]
    else:
        weights = [max(float(update.num_samples), 0.0) / total for update in updates]

    keys = list(updates[0].parameters.keys())
    aggregated: Dict[str, np.ndarray] = {}
    for key in keys:
        first_shape = np.asarray(updates[0].parameters[key]).shape
        value = np.zeros(first_shape, dtype=float)
        for w, update in zip(weights, updates):
            arr = np.asarray(update.parameters[key], dtype=float)
            if arr.shape != first_shape:
                raise ValueError(f"Parameter {key} shape mismatch during FedAvg.")
            value += w * arr
        aggregated[key] = value
    return aggregated


def weighted_mean(values: Iterable[float], weights: Iterable[float]) -> float:
    values_arr = np.asarray(list(values), dtype=float)
    weights_arr = np.asarray(list(weights), dtype=float)
    if values_arr.size == 0:
        return 0.0
    if weights_arr.sum() <= 0:
        return float(values_arr.mean())
    return float(np.sum(values_arr * weights_arr) / weights_arr.sum())
