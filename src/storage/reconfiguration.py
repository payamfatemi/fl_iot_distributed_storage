from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional

import numpy as np

from src.storage.constraints import ConstraintBudgets, feasibility_report, is_feasible
from src.storage.objective import ObjectiveWeights, marginal_score_matrix, objective_breakdown, storage_objective
from src.storage.placement_matrix import replica_counts, validate_placement_matrix
from src.storage.trigger import TriggerThresholds, should_reconfigure


@dataclass
class ReconfigurationResult:
    x: np.ndarray
    triggered: bool
    trigger_report: Dict[str, object]
    accepted_migrations: int
    attempted_migrations: int
    previous_objective: float
    candidate_objective: float
    final_objective: float
    feasibility: Dict[str, object]
    breakdown: Dict[str, float]
    metadata: Dict[str, object]


def _item_current_hosts(x: np.ndarray, item_id: int) -> list[int]:
    return np.where(x[:, int(item_id)] == 1)[0].astype(int).tolist()


def _try_reassign_item(
    x: np.ndarray,
    item_id: int,
    candidate_node: int,
    item_sizes_mb: np.ndarray,
    budgets: ConstraintBudgets,
    energy_j: np.ndarray,
    communication_kb: np.ndarray,
    migration_cost: np.ndarray,
    previous_x: np.ndarray,
    popularity: np.ndarray,
    node_suitability: np.ndarray,
    latency_ms: np.ndarray,
    weights: ObjectiveWeights,
    current_objective: float,
) -> tuple[np.ndarray, bool, float]:
    """Try one migration and accept it only if feasible and beneficial."""
    j = int(item_id)
    dst = int(candidate_node)
    if x[dst, j] == 1:
        return x, False, current_objective

    hosts = _item_current_hosts(x, j)
    if not hosts:
        return x, False, current_objective

    # Remove the most expensive existing replica for this item, then add dst.
    local_cost = (
        weights.alpha_latency * float(popularity[j]) * latency_ms[:, j]
        + weights.beta_energy * energy_j[:, j]
        + weights.gamma_communication * communication_kb[:, j]
        + weights.lambda_node_suitability * (1.0 - node_suitability)
    )
    src = int(max(hosts, key=lambda node: local_cost[int(node)]))
    if src == dst:
        return x, False, current_objective

    trial = x.copy()
    trial[src, j] = 0
    trial[dst, j] = 1

    # Replication count is preserved by one-for-one reassignment.
    if not is_feasible(
        x=trial,
        item_sizes_mb=item_sizes_mb,
        budgets=budgets,
        energy_j=energy_j,
        communication_kb=communication_kb,
        migration_cost=migration_cost,
        previous_x=previous_x,
    ):
        return x, False, current_objective

    trial_objective = storage_objective(
        x=trial,
        popularity=popularity,
        node_suitability=node_suitability,
        latency_ms=latency_ms,
        energy_j=energy_j,
        communication_kb=communication_kb,
        migration_cost=migration_cost,
        weights=weights,
        previous_x=previous_x,
    )
    gain = current_objective - trial_objective
    direct_migration = float(migration_cost[dst, j])
    if gain > direct_migration:
        return trial, True, float(trial_objective)
    return x, False, current_objective


def online_reconfigure(
    previous_x: np.ndarray,
    item_sizes_mb: Iterable[float],
    required_replication: Iterable[int],
    previous_popularity: np.ndarray,
    current_popularity: np.ndarray,
    node_suitability: np.ndarray,
    latency_ms: np.ndarray,
    energy_j: np.ndarray,
    communication_kb: np.ndarray,
    migration_cost: np.ndarray,
    budgets: ConstraintBudgets,
    weights: ObjectiveWeights,
    thresholds: TriggerThresholds,
    max_items_to_scan: Optional[int] = None,
) -> ReconfigurationResult:
    """Implement Table 4: trigger-based online joint reconfiguration."""
    prev_x = validate_placement_matrix(previous_x)
    n, m = prev_x.shape
    sizes = np.asarray(list(item_sizes_mb), dtype=float)
    repl = np.asarray(list(required_replication), dtype=int)
    if sizes.shape != (m,) or repl.shape != (m,):
        raise ValueError("item sizes and replication vectors must match item count.")
    budgets.validate(n, m)
    weights.validate()
    thresholds.validate()

    previous_objective = storage_objective(
        x=prev_x,
        popularity=previous_popularity,
        node_suitability=node_suitability,
        latency_ms=latency_ms,
        energy_j=energy_j,
        communication_kb=communication_kb,
        migration_cost=migration_cost,
        weights=weights,
        previous_x=None,
    )
    candidate_objective = storage_objective(
        x=prev_x,
        popularity=current_popularity,
        node_suitability=node_suitability,
        latency_ms=latency_ms,
        energy_j=energy_j,
        communication_kb=communication_kb,
        migration_cost=migration_cost,
        weights=weights,
        previous_x=None,
    )
    trigger_report = should_reconfigure(
        current_popularity=current_popularity,
        previous_popularity=previous_popularity,
        current_cost=candidate_objective,
        previous_cost=previous_objective,
        thresholds=thresholds,
    )
    if not trigger_report["triggered"]:
        feasibility = feasibility_report(
            x=prev_x,
            item_sizes_mb=sizes,
            budgets=budgets,
            energy_j=energy_j,
            communication_kb=communication_kb,
            migration_cost=migration_cost,
            previous_x=None,
        )
        breakdown = objective_breakdown(
            x=prev_x,
            popularity=current_popularity,
            node_suitability=node_suitability,
            latency_ms=latency_ms,
            energy_j=energy_j,
            communication_kb=communication_kb,
            migration_cost=migration_cost,
            weights=weights,
            previous_x=None,
        )
        return ReconfigurationResult(
            x=prev_x,
            triggered=False,
            trigger_report=trigger_report,
            accepted_migrations=0,
            attempted_migrations=0,
            previous_objective=float(previous_objective),
            candidate_objective=float(candidate_objective),
            final_objective=float(candidate_objective),
            feasibility=feasibility,
            breakdown=breakdown,
            metadata={"algorithm": "trigger_not_satisfied_keep_current_placement"},
        )

    score = marginal_score_matrix(
        popularity=current_popularity,
        node_suitability=node_suitability,
        latency_ms=latency_ms,
        energy_j=energy_j,
        communication_kb=communication_kb,
        migration_cost=migration_cost,
        weights=weights,
        include_migration=True,
    )
    x = prev_x.copy()
    current_objective = storage_objective(
        x=x,
        popularity=current_popularity,
        node_suitability=node_suitability,
        latency_ms=latency_ms,
        energy_j=energy_j,
        communication_kb=communication_kb,
        migration_cost=migration_cost,
        weights=weights,
        previous_x=prev_x,
    )

    item_order = np.argsort(-np.abs(np.asarray(current_popularity) - np.asarray(previous_popularity)))
    if max_items_to_scan is not None and max_items_to_scan > 0:
        item_order = item_order[: int(max_items_to_scan)]
    attempted = 0
    accepted = 0
    for j in item_order:
        candidate_nodes = np.argsort(score[:, int(j)])
        for node in candidate_nodes:
            if x[int(node), int(j)] == 1:
                continue
            attempted += 1
            x_new, ok, obj_new = _try_reassign_item(
                x=x,
                item_id=int(j),
                candidate_node=int(node),
                item_sizes_mb=sizes,
                budgets=budgets,
                energy_j=np.asarray(energy_j, dtype=float),
                communication_kb=np.asarray(communication_kb, dtype=float),
                migration_cost=np.asarray(migration_cost, dtype=float),
                previous_x=prev_x,
                popularity=np.asarray(current_popularity, dtype=float),
                node_suitability=np.asarray(node_suitability, dtype=float),
                latency_ms=np.asarray(latency_ms, dtype=float),
                weights=weights,
                current_objective=current_objective,
            )
            if ok:
                x = x_new
                current_objective = obj_new
                accepted += 1
                break

    feasibility = feasibility_report(
        x=x,
        item_sizes_mb=sizes,
        budgets=budgets,
        energy_j=energy_j,
        communication_kb=communication_kb,
        migration_cost=migration_cost,
        previous_x=prev_x,
    )
    breakdown = objective_breakdown(
        x=x,
        popularity=current_popularity,
        node_suitability=node_suitability,
        latency_ms=latency_ms,
        energy_j=energy_j,
        communication_kb=communication_kb,
        migration_cost=migration_cost,
        weights=weights,
        previous_x=prev_x,
    )
    return ReconfigurationResult(
        x=validate_placement_matrix(x, n, m),
        triggered=True,
        trigger_report=trigger_report,
        accepted_migrations=int(accepted),
        attempted_migrations=int(attempted),
        previous_objective=float(previous_objective),
        candidate_objective=float(candidate_objective),
        final_objective=float(current_objective),
        feasibility=feasibility,
        breakdown=breakdown,
        metadata={
            "algorithm": "trigger_based_online_greedy_reconfiguration",
            "replica_count_sum": int(replica_counts(x).sum()),
        },
    )
