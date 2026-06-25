from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Optional

import numpy as np

from src.storage.placement_matrix import validate_placement_matrix


@dataclass(frozen=True)
class ObjectiveWeights:
    """Weights used in the article's multi-objective storage formulation."""

    alpha_latency: float = 0.35
    beta_energy: float = 0.25
    gamma_communication: float = 0.20
    lambda_node_suitability: float = 0.10
    mu_migration: float = 0.10

    def validate(self) -> None:
        vals = np.array(list(asdict(self).values()), dtype=float)
        if (vals < 0).any():
            raise ValueError("Objective weights must be non-negative.")
        if abs(float(vals.sum()) - 1.0) > 1e-6:
            raise ValueError(f"Objective weights must sum to 1.0; got {float(vals.sum())}")

    @classmethod
    def from_config(cls, config: Dict[str, float]) -> "ObjectiveWeights":
        obj = cls(
            alpha_latency=float(config.get("alpha_latency", 0.35)),
            beta_energy=float(config.get("beta_energy", 0.25)),
            gamma_communication=float(config.get("gamma_communication", 0.20)),
            lambda_node_suitability=float(config.get("lambda_node_suitability", 0.10)),
            mu_migration=float(config.get("mu_migration", 0.10)),
        )
        obj.validate()
        return obj


def _as_vector(values: np.ndarray, expected_length: int, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.shape[0] != expected_length:
        raise ValueError(f"{name} must be a 1D array with length {expected_length}; got {arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values.")
    return arr


def _as_matrix(values: np.ndarray, expected_shape: tuple[int, int], name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}; got {arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values.")
    return arr


def marginal_score_matrix(
    popularity: np.ndarray,
    node_suitability: np.ndarray,
    latency_ms: np.ndarray,
    energy_j: np.ndarray,
    communication_kb: np.ndarray,
    migration_cost: np.ndarray,
    weights: ObjectiveWeights,
    include_migration: bool = True,
) -> np.ndarray:
    """Compute Score_ij from the article's Eq. (12).

    Score_ij = alpha * p_j * T_ij + beta * E_ij + gamma * C_ij
               + lambda * (1 - q_i) + mu * M_ij
    """
    weights.validate()
    shape = np.asarray(latency_ms).shape
    if len(shape) != 2:
        raise ValueError("cost matrices must be 2D.")
    n, m = int(shape[0]), int(shape[1])
    p = _as_vector(popularity, m, "popularity").reshape(1, m)
    q = _as_vector(node_suitability, n, "node_suitability").reshape(n, 1)
    t = _as_matrix(latency_ms, (n, m), "latency_ms")
    e = _as_matrix(energy_j, (n, m), "energy_j")
    c = _as_matrix(communication_kb, (n, m), "communication_kb")
    mig = _as_matrix(migration_cost, (n, m), "migration_cost")

    score = (
        weights.alpha_latency * p * t
        + weights.beta_energy * e
        + weights.gamma_communication * c
        + weights.lambda_node_suitability * (1.0 - q)
    )
    if include_migration:
        score = score + weights.mu_migration * mig
    return np.asarray(score, dtype=float)


def storage_objective(
    x: np.ndarray,
    popularity: np.ndarray,
    node_suitability: np.ndarray,
    latency_ms: np.ndarray,
    energy_j: np.ndarray,
    communication_kb: np.ndarray,
    migration_cost: np.ndarray,
    weights: ObjectiveWeights,
    previous_x: Optional[np.ndarray] = None,
) -> float:
    """Compute J(x) from the article's Eq. (4)."""
    arr = validate_placement_matrix(x)
    n, m = arr.shape
    base_score = marginal_score_matrix(
        popularity=popularity,
        node_suitability=node_suitability,
        latency_ms=latency_ms,
        energy_j=energy_j,
        communication_kb=communication_kb,
        migration_cost=np.zeros((n, m), dtype=float),
        weights=weights,
        include_migration=False,
    )
    base_cost = float(np.sum(arr * base_score))
    if previous_x is None:
        return base_cost
    prev = validate_placement_matrix(previous_x, node_count=n, item_count=m)
    mig = _as_matrix(migration_cost, (n, m), "migration_cost")
    migration_penalty = float(weights.mu_migration * np.sum(mig * np.abs(arr - prev)))
    return base_cost + migration_penalty


def objective_breakdown(
    x: np.ndarray,
    popularity: np.ndarray,
    node_suitability: np.ndarray,
    latency_ms: np.ndarray,
    energy_j: np.ndarray,
    communication_kb: np.ndarray,
    migration_cost: np.ndarray,
    weights: ObjectiveWeights,
    previous_x: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Return named components of J(x) for logging and paper tables."""
    arr = validate_placement_matrix(x)
    n, m = arr.shape
    p = _as_vector(popularity, m, "popularity").reshape(1, m)
    q = _as_vector(node_suitability, n, "node_suitability").reshape(n, 1)
    t = _as_matrix(latency_ms, (n, m), "latency_ms")
    e = _as_matrix(energy_j, (n, m), "energy_j")
    c = _as_matrix(communication_kb, (n, m), "communication_kb")
    mig = _as_matrix(migration_cost, (n, m), "migration_cost")

    latency_term = float(weights.alpha_latency * np.sum(arr * p * t))
    energy_term = float(weights.beta_energy * np.sum(arr * e))
    communication_term = float(weights.gamma_communication * np.sum(arr * c))
    suitability_term = float(weights.lambda_node_suitability * np.sum(arr * (1.0 - q)))
    migration_term = 0.0
    if previous_x is not None:
        prev = validate_placement_matrix(previous_x, node_count=n, item_count=m)
        migration_term = float(weights.mu_migration * np.sum(mig * np.abs(arr - prev)))
    total = latency_term + energy_term + communication_term + suitability_term + migration_term
    return {
        "latency_term": latency_term,
        "energy_term": energy_term,
        "communication_term": communication_term,
        "node_suitability_penalty": suitability_term,
        "migration_term": migration_term,
        "total_objective": float(total),
    }
