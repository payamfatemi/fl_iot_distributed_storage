from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional

import numpy as np

from src.storage.placement_matrix import node_storage_load_mb, replica_counts, validate_placement_matrix


@dataclass(frozen=True)
class ConstraintBudgets:
    """Engineering budgets used by the storage feasibility checks."""

    storage_capacity_mb: np.ndarray
    required_replication: np.ndarray
    remaining_energy_j: np.ndarray
    communication_budget_kb: np.ndarray
    migration_budget: float
    fl_energy_j: Optional[np.ndarray] = None

    def validate(self, node_count: int, item_count: int) -> None:
        storage = np.asarray(self.storage_capacity_mb, dtype=float)
        repl = np.asarray(self.required_replication, dtype=int)
        energy = np.asarray(self.remaining_energy_j, dtype=float)
        comm = np.asarray(self.communication_budget_kb, dtype=float)
        if storage.shape != (node_count,):
            raise ValueError(f"storage_capacity_mb must have shape {(node_count,)}; got {storage.shape}")
        if repl.shape != (item_count,):
            raise ValueError(f"required_replication must have shape {(item_count,)}; got {repl.shape}")
        if energy.shape != (node_count,):
            raise ValueError(f"remaining_energy_j must have shape {(node_count,)}; got {energy.shape}")
        if comm.shape != (node_count,):
            raise ValueError(f"communication_budget_kb must have shape {(node_count,)}; got {comm.shape}")
        if self.fl_energy_j is not None and np.asarray(self.fl_energy_j, dtype=float).shape != (node_count,):
            raise ValueError(f"fl_energy_j must have shape {(node_count,)} when provided.")
        if (storage <= 0).any():
            raise ValueError("storage capacities must be positive.")
        if (repl <= 0).any():
            raise ValueError("replication requirements must be positive.")
        if (repl > node_count).any():
            raise ValueError("replication requirement cannot exceed node count.")
        if (energy < 0).any():
            raise ValueError("remaining energy must be non-negative.")
        if (comm < 0).any():
            raise ValueError("communication budgets must be non-negative.")
        if float(self.migration_budget) < 0:
            raise ValueError("migration budget must be non-negative.")


def check_capacity(x: np.ndarray, item_sizes_mb: Iterable[float], storage_capacity_mb: Iterable[float]) -> bool:
    arr = validate_placement_matrix(x)
    load = node_storage_load_mb(arr, item_sizes_mb)
    capacity = np.asarray(list(storage_capacity_mb), dtype=float)
    if capacity.shape != (arr.shape[0],):
        raise ValueError("storage_capacity_mb must have one value per node.")
    return bool(np.all(load <= capacity + 1e-9))


def check_replication(x: np.ndarray, required_replication: Iterable[int]) -> bool:
    arr = validate_placement_matrix(x)
    repl = np.asarray(list(required_replication), dtype=int)
    if repl.shape != (arr.shape[1],):
        raise ValueError("required_replication must have one value per item.")
    return bool(np.all(replica_counts(arr) >= repl))


def check_energy(x: np.ndarray, energy_j: np.ndarray, remaining_energy_j: Iterable[float], fl_energy_j: Optional[Iterable[float]] = None) -> bool:
    arr = validate_placement_matrix(x)
    e = np.asarray(energy_j, dtype=float)
    if e.shape != arr.shape:
        raise ValueError("energy_j must have the same shape as x.")
    budget = np.asarray(list(remaining_energy_j), dtype=float)
    if budget.shape != (arr.shape[0],):
        raise ValueError("remaining_energy_j must have one value per node.")
    fl = np.zeros(arr.shape[0], dtype=float) if fl_energy_j is None else np.asarray(list(fl_energy_j), dtype=float)
    if fl.shape != (arr.shape[0],):
        raise ValueError("fl_energy_j must have one value per node.")
    used = np.sum(arr * e, axis=1) + fl
    return bool(np.all(used <= budget + 1e-9))


def check_communication(x: np.ndarray, communication_kb: np.ndarray, communication_budget_kb: Iterable[float]) -> bool:
    arr = validate_placement_matrix(x)
    c = np.asarray(communication_kb, dtype=float)
    if c.shape != arr.shape:
        raise ValueError("communication_kb must have the same shape as x.")
    budget = np.asarray(list(communication_budget_kb), dtype=float)
    if budget.shape != (arr.shape[0],):
        raise ValueError("communication_budget_kb must have one value per node.")
    used = np.sum(arr * c, axis=1)
    return bool(np.all(used <= budget + 1e-9))


def check_migration(x: np.ndarray, previous_x: Optional[np.ndarray], migration_cost: np.ndarray, migration_budget: float) -> bool:
    arr = validate_placement_matrix(x)
    if previous_x is None:
        return True
    prev = validate_placement_matrix(previous_x, node_count=arr.shape[0], item_count=arr.shape[1])
    mig = np.asarray(migration_cost, dtype=float)
    if mig.shape != arr.shape:
        raise ValueError("migration_cost must have the same shape as x.")
    total = float(np.sum(mig * np.abs(arr - prev)))
    return bool(total <= float(migration_budget) + 1e-9)


def feasibility_report(
    x: np.ndarray,
    item_sizes_mb: Iterable[float],
    budgets: ConstraintBudgets,
    energy_j: np.ndarray,
    communication_kb: np.ndarray,
    migration_cost: np.ndarray,
    previous_x: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Evaluate all article constraints and return a detailed report."""
    arr = validate_placement_matrix(x)
    budgets.validate(arr.shape[0], arr.shape[1])
    sizes = np.asarray(list(item_sizes_mb), dtype=float)
    storage_load = node_storage_load_mb(arr, sizes)
    replicas = replica_counts(arr)
    energy_used = np.sum(arr * np.asarray(energy_j, dtype=float), axis=1)
    if budgets.fl_energy_j is not None:
        energy_used = energy_used + np.asarray(budgets.fl_energy_j, dtype=float)
    communication_used = np.sum(arr * np.asarray(communication_kb, dtype=float), axis=1)
    migration_used = 0.0
    if previous_x is not None:
        prev = validate_placement_matrix(previous_x, node_count=arr.shape[0], item_count=arr.shape[1])
        migration_used = float(np.sum(np.asarray(migration_cost, dtype=float) * np.abs(arr - prev)))

    capacity_ok = bool(np.all(storage_load <= np.asarray(budgets.storage_capacity_mb, dtype=float) + 1e-9))
    replication_ok = bool(np.all(replicas >= np.asarray(budgets.required_replication, dtype=int)))
    energy_ok = bool(np.all(energy_used <= np.asarray(budgets.remaining_energy_j, dtype=float) + 1e-9))
    communication_ok = bool(np.all(communication_used <= np.asarray(budgets.communication_budget_kb, dtype=float) + 1e-9))
    migration_ok = bool(migration_used <= float(budgets.migration_budget) + 1e-9)

    return {
        "capacity_ok": capacity_ok,
        "replication_ok": replication_ok,
        "energy_ok": energy_ok,
        "communication_ok": communication_ok,
        "migration_ok": migration_ok,
        "all_feasible": bool(capacity_ok and replication_ok and energy_ok and communication_ok and migration_ok),
        "max_storage_load_mb": float(np.max(storage_load)) if len(storage_load) else 0.0,
        "max_storage_capacity_mb": float(np.max(np.asarray(budgets.storage_capacity_mb, dtype=float))),
        "min_replica_count": int(np.min(replicas)) if len(replicas) else 0,
        "max_energy_used_j": float(np.max(energy_used)) if len(energy_used) else 0.0,
        "max_communication_used_kb": float(np.max(communication_used)) if len(communication_used) else 0.0,
        "migration_used": float(migration_used),
        "migration_budget": float(budgets.migration_budget),
    }


def is_feasible(
    x: np.ndarray,
    item_sizes_mb: Iterable[float],
    budgets: ConstraintBudgets,
    energy_j: np.ndarray,
    communication_kb: np.ndarray,
    migration_cost: np.ndarray,
    previous_x: Optional[np.ndarray] = None,
) -> bool:
    return bool(
        feasibility_report(
            x=x,
            item_sizes_mb=item_sizes_mb,
            budgets=budgets,
            energy_j=energy_j,
            communication_kb=communication_kb,
            migration_cost=migration_cost,
            previous_x=previous_x,
        )["all_feasible"]
    )
