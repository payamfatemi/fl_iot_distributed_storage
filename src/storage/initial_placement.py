from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional

import numpy as np

from src.storage.constraints import ConstraintBudgets, feasibility_report
from src.storage.objective import ObjectiveWeights, marginal_score_matrix, objective_breakdown, storage_objective
from src.storage.placement_matrix import create_empty_placement, node_storage_load_mb, replica_counts, validate_placement_matrix


@dataclass
class InitialPlacementResult:
    x: np.ndarray
    score_matrix: np.ndarray
    objective_value: float
    feasibility: Dict[str, object]
    breakdown: Dict[str, float]
    metadata: Dict[str, object]


def _remaining_after_assignment(load: np.ndarray, capacity: np.ndarray, item_size: float, node_id: int) -> bool:
    return bool(load[int(node_id)] + float(item_size) <= capacity[int(node_id)] + 1e-9)


def build_initial_feasible_placement(
    item_sizes_mb: Iterable[float],
    required_replication: Iterable[int],
    popularity: np.ndarray,
    node_suitability: np.ndarray,
    latency_ms: np.ndarray,
    energy_j: np.ndarray,
    communication_kb: np.ndarray,
    migration_cost: np.ndarray,
    budgets: ConstraintBudgets,
    weights: ObjectiveWeights,
    raise_infeasible: bool = True,
) -> InitialPlacementResult:
    """Implement Table 2: initial feasible data placement.

    Items are considered from most popular to least popular. Candidate nodes are
    ranked by the same learning-aware score used by the objective, without the
    migration term because no previous placement exists during initialization.
    """
    sizes = np.asarray(list(item_sizes_mb), dtype=float)
    repl = np.asarray(list(required_replication), dtype=int)
    latency = np.asarray(latency_ms, dtype=float)
    n, m = latency.shape
    if sizes.shape != (m,):
        raise ValueError("item_sizes_mb must contain one size per item.")
    if repl.shape != (m,):
        raise ValueError("required_replication must contain one value per item.")
    budgets.validate(n, m)
    weights.validate()

    x = create_empty_placement(n, m)
    score = marginal_score_matrix(
        popularity=popularity,
        node_suitability=node_suitability,
        latency_ms=latency,
        energy_j=energy_j,
        communication_kb=communication_kb,
        migration_cost=migration_cost,
        weights=weights,
        include_migration=False,
    )

    storage_load = np.zeros(n, dtype=float)
    energy_used = np.zeros(n, dtype=float)
    if budgets.fl_energy_j is not None:
        energy_used += np.asarray(budgets.fl_energy_j, dtype=float)
    communication_used = np.zeros(n, dtype=float)
    capacity = np.asarray(budgets.storage_capacity_mb, dtype=float)
    energy_budget = np.asarray(budgets.remaining_energy_j, dtype=float)
    comm_budget = np.asarray(budgets.communication_budget_kb, dtype=float)
    popularity_arr = np.asarray(popularity, dtype=float)

    # High-popularity items should get good hosts first.
    item_order = np.argsort(-popularity_arr)
    failed_items: list[int] = []
    for j in item_order:
        needed = int(repl[j])
        candidate_nodes = np.argsort(score[:, j])
        placed = 0
        for i in candidate_nodes:
            if placed >= needed:
                break
            if x[i, j] == 1:
                continue
            if not _remaining_after_assignment(storage_load, capacity, sizes[j], int(i)):
                continue
            if energy_used[i] + float(energy_j[i, j]) > energy_budget[i] + 1e-9:
                continue
            if communication_used[i] + float(communication_kb[i, j]) > comm_budget[i] + 1e-9:
                continue
            x[i, j] = 1
            storage_load[i] += float(sizes[j])
            energy_used[i] += float(energy_j[i, j])
            communication_used[i] += float(communication_kb[i, j])
            placed += 1
        if placed < needed:
            failed_items.append(int(j))

    feasibility = feasibility_report(
        x=x,
        item_sizes_mb=sizes,
        budgets=budgets,
        energy_j=energy_j,
        communication_kb=communication_kb,
        migration_cost=migration_cost,
        previous_x=None,
    )
    if failed_items or not feasibility["all_feasible"]:
        msg = f"Initial placement is infeasible. failed_items={failed_items}; report={feasibility}"
        if raise_infeasible:
            raise ValueError(msg)

    obj = storage_objective(
        x=x,
        popularity=popularity,
        node_suitability=node_suitability,
        latency_ms=latency_ms,
        energy_j=energy_j,
        communication_kb=communication_kb,
        migration_cost=migration_cost,
        weights=weights,
        previous_x=None,
    )
    breakdown = objective_breakdown(
        x=x,
        popularity=popularity,
        node_suitability=node_suitability,
        latency_ms=latency_ms,
        energy_j=energy_j,
        communication_kb=communication_kb,
        migration_cost=migration_cost,
        weights=weights,
        previous_x=None,
    )
    return InitialPlacementResult(
        x=validate_placement_matrix(x, n, m),
        score_matrix=score,
        objective_value=float(obj),
        feasibility=feasibility,
        breakdown=breakdown,
        metadata={
            "node_count": int(n),
            "data_item_count": int(m),
            "total_replicas": int(replica_counts(x).sum()),
            "min_replica_count": int(replica_counts(x).min()) if m else 0,
            "max_node_storage_load_mb": float(node_storage_load_mb(x, sizes).max()) if n else 0.0,
            "failed_items": failed_items,
            "algorithm": "learning_aware_greedy_initial_placement",
        },
    )
