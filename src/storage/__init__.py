"""Storage-placement optimizer for the FL-aware IoT distributed storage project."""

from src.storage.constraints import ConstraintBudgets, feasibility_report, is_feasible
from src.storage.initial_placement import InitialPlacementResult, build_initial_feasible_placement
from src.storage.objective import ObjectiveWeights, marginal_score_matrix, objective_breakdown, storage_objective
from src.storage.placement_matrix import create_empty_placement, validate_placement_matrix
from src.storage.reconfiguration import ReconfigurationResult, online_reconfigure
from src.storage.trigger import TriggerThresholds, should_reconfigure

__all__ = [
    "ConstraintBudgets",
    "InitialPlacementResult",
    "ObjectiveWeights",
    "ReconfigurationResult",
    "TriggerThresholds",
    "build_initial_feasible_placement",
    "create_empty_placement",
    "feasibility_report",
    "is_feasible",
    "marginal_score_matrix",
    "objective_breakdown",
    "online_reconfigure",
    "should_reconfigure",
    "storage_objective",
    "validate_placement_matrix",
]
