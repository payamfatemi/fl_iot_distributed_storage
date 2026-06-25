from __future__ import annotations

import numpy as np

from src.storage.constraints import ConstraintBudgets, feasibility_report, is_feasible
from src.storage.initial_placement import build_initial_feasible_placement
from src.storage.objective import ObjectiveWeights, marginal_score_matrix, objective_breakdown, storage_objective
from src.storage.placement_matrix import create_empty_placement, replica_counts, validate_placement_matrix
from src.storage.reconfiguration import online_reconfigure
from src.storage.trigger import TriggerThresholds, should_reconfigure


def _toy_problem():
    n, m = 5, 4
    sizes = np.array([1.0, 1.2, 0.8, 1.5])
    required = np.array([2, 2, 2, 2])
    popularity = np.array([0.4, 0.3, 0.2, 0.1])
    q = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    latency = np.array(
        [
            [5, 8, 9, 12],
            [6, 7, 8, 10],
            [9, 6, 7, 8],
            [10, 9, 6, 7],
            [12, 10, 8, 6],
        ],
        dtype=float,
    )
    energy = np.full((n, m), 0.5, dtype=float)
    communication = np.array(
        [
            [10, 16, 18, 24],
            [12, 14, 16, 20],
            [18, 12, 14, 16],
            [20, 18, 12, 14],
            [24, 20, 16, 12],
        ],
        dtype=float,
    )
    migration = communication * 0.5 + latency * 0.5
    weights = ObjectiveWeights()
    budgets = ConstraintBudgets(
        storage_capacity_mb=np.full(n, 10.0),
        required_replication=required,
        remaining_energy_j=np.full(n, 100.0),
        communication_budget_kb=np.full(n, 200.0),
        migration_budget=500.0,
    )
    return sizes, required, popularity, q, latency, energy, communication, migration, weights, budgets


def test_placement_matrix_validation():
    x = create_empty_placement(3, 2)
    assert x.shape == (3, 2)
    assert validate_placement_matrix(x).dtype == np.int8
    x[0, 0] = 1
    assert replica_counts(x).tolist() == [1, 0]


def test_marginal_score_shape_and_objective_breakdown():
    sizes, required, popularity, q, latency, energy, communication, migration, weights, budgets = _toy_problem()
    score = marginal_score_matrix(popularity, q, latency, energy, communication, migration, weights)
    assert score.shape == latency.shape
    x = create_empty_placement(5, 4)
    x[0, 0] = 1
    x[1, 0] = 1
    x[1, 1] = 1
    x[2, 1] = 1
    x[2, 2] = 1
    x[3, 2] = 1
    x[3, 3] = 1
    x[4, 3] = 1
    obj = storage_objective(x, popularity, q, latency, energy, communication, migration, weights)
    breakdown = objective_breakdown(x, popularity, q, latency, energy, communication, migration, weights)
    assert obj > 0
    assert abs(obj - breakdown["total_objective"]) < 1e-9


def test_initial_feasible_placement_satisfies_constraints():
    sizes, required, popularity, q, latency, energy, communication, migration, weights, budgets = _toy_problem()
    result = build_initial_feasible_placement(
        item_sizes_mb=sizes,
        required_replication=required,
        popularity=popularity,
        node_suitability=q,
        latency_ms=latency,
        energy_j=energy,
        communication_kb=communication,
        migration_cost=migration,
        budgets=budgets,
        weights=weights,
    )
    assert result.x.shape == latency.shape
    assert result.feasibility["all_feasible"] is True
    assert is_feasible(result.x, sizes, budgets, energy, communication, migration)
    assert np.all(replica_counts(result.x) >= required)


def test_trigger_condition_detects_popularity_change():
    prev = np.array([0.25, 0.25, 0.25, 0.25])
    cur = np.array([0.70, 0.10, 0.10, 0.10])
    report = should_reconfigure(cur, prev, current_cost=100.0, previous_cost=100.0, thresholds=TriggerThresholds(0.1, 0.05))
    assert report["triggered"] is True
    assert report["triggered_by_popularity"] is True


def test_online_reconfiguration_keeps_feasibility():
    sizes, required, popularity, q, latency, energy, communication, migration, weights, budgets = _toy_problem()
    initial = build_initial_feasible_placement(
        item_sizes_mb=sizes,
        required_replication=required,
        popularity=popularity,
        node_suitability=q,
        latency_ms=latency,
        energy_j=energy,
        communication_kb=communication,
        migration_cost=migration,
        budgets=budgets,
        weights=weights,
    )
    current_pop = np.array([0.05, 0.10, 0.25, 0.60])
    result = online_reconfigure(
        previous_x=initial.x,
        item_sizes_mb=sizes,
        required_replication=required,
        previous_popularity=popularity,
        current_popularity=current_pop,
        node_suitability=q,
        latency_ms=latency,
        energy_j=energy,
        communication_kb=communication,
        migration_cost=migration,
        budgets=budgets,
        weights=weights,
        thresholds=TriggerThresholds(0.1, 0.05),
    )
    assert result.triggered is True
    assert result.feasibility["all_feasible"] is True
    assert np.all(replica_counts(result.x) >= required)


def test_feasibility_report_flags_capacity_violation():
    sizes, required, popularity, q, latency, energy, communication, migration, weights, budgets = _toy_problem()
    x = np.ones((5, 4), dtype=np.int8)
    tight = ConstraintBudgets(
        storage_capacity_mb=np.full(5, 1.0),
        required_replication=required,
        remaining_energy_j=np.full(5, 100.0),
        communication_budget_kb=np.full(5, 1000.0),
        migration_budget=500.0,
    )
    report = feasibility_report(x, sizes, tight, energy, communication, migration)
    assert report["capacity_ok"] is False
    assert report["all_feasible"] is False
