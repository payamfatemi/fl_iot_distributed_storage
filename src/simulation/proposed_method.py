from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from scripts.prepare_data import run_phase1
from scripts.build_network_state import build_phase2_network_state
from src.federated.client import make_clients
from src.federated.model import DemandPredictionModel
from src.federated.popularity import build_federated_training_table
from src.federated.server import FederatedServer
from src.storage.constraints import ConstraintBudgets
from src.storage.initial_placement import build_initial_feasible_placement
from src.storage.objective import ObjectiveWeights, objective_breakdown, storage_objective
from src.storage.placement_matrix import placement_to_dataframe, replica_counts, save_placement_matrix, validate_placement_matrix
from src.storage.reconfiguration import online_reconfigure
from src.storage.trigger import TriggerThresholds
from src.utils.config import ensure_project_dirs, load_yaml, validate_phase0_config
from src.utils.io import save_json
from src.utils.seed import set_seed

ROOT = Path(__file__).resolve().parents[2]


def safe_dataset_name(dataset: str) -> str:
    return dataset.lower().replace("-", "_").replace(" ", "_")


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_md5(path: Path) -> str:
    digest = md5_file(path)
    md5_path = path.with_suffix(path.suffix + ".md5")
    md5_path.write_text(digest, encoding="utf-8")
    return str(md5_path)


def _load_required_table(path: Path, message: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(message + f" Missing: {path}")
    return pd.read_csv(path)


def _load_network_state(config: Dict[str, Any], dataset: str) -> Dict[str, Any]:
    safe = safe_dataset_name(dataset)
    matrix_dir = ROOT / config["paths"]["results_csv"] / "network"
    required = {
        "nodes": matrix_dir / f"{safe}_nodes.csv",
        "items": matrix_dir / f"{safe}_items_for_network.csv",
        "node_suitability": matrix_dir / f"{safe}_node_suitability.csv",
        "latency_ms": matrix_dir / f"{safe}_latency_ms.npy",
        "energy_j": matrix_dir / f"{safe}_energy_j.npy",
        "communication_kb": matrix_dir / f"{safe}_communication_kb.npy",
        "migration_cost": matrix_dir / f"{safe}_migration_cost.npy",
    }
    missing = [str(path) for path in required.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Run Phase 2 first or pass build_network=True. Missing: " + ", ".join(missing))
    return {
        "nodes": pd.read_csv(required["nodes"]),
        "items": pd.read_csv(required["items"]),
        "node_suitability": pd.read_csv(required["node_suitability"]),
        "latency_ms": np.load(required["latency_ms"], allow_pickle=False),
        "energy_j": np.load(required["energy_j"], allow_pickle=False),
        "communication_kb": np.load(required["communication_kb"], allow_pickle=False),
        "migration_cost": np.load(required["migration_cost"], allow_pickle=False),
    }


def _normalise(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1)
    arr = np.maximum(arr, 1e-12)
    return arr / max(float(arr.sum()), 1e-12)


def _build_budgets(
    state: Dict[str, Any],
    item_count: int,
    default_replication: int,
    migration_budget_fraction: float,
    fl_energy_j: Optional[np.ndarray] = None,
) -> ConstraintBudgets:
    communication_kb = np.asarray(state["communication_kb"], dtype=float)[:, :item_count]
    migration_cost = np.asarray(state["migration_cost"], dtype=float)[:, :item_count]
    communication_budget = np.maximum(
        np.percentile(communication_kb, 70, axis=1) * max(item_count, 1) * 2.5,
        communication_kb.mean() * max(item_count, 1),
    )
    return ConstraintBudgets(
        storage_capacity_mb=state["nodes"]["storage_capacity_mb"].to_numpy(dtype=float),
        required_replication=np.full(item_count, int(default_replication), dtype=int),
        remaining_energy_j=state["nodes"]["residual_energy_j"].to_numpy(dtype=float),
        communication_budget_kb=communication_budget.astype(float),
        migration_budget=float(migration_cost.sum() * float(migration_budget_fraction)),
        fl_energy_j=fl_energy_j,
    )


def _selected_client_energy(round_result: Any, node_count: int) -> np.ndarray:
    """Map FL computation cost to a per-node energy proxy for Eq. (7) logging.

    The article includes E_i,FL in the energy constraint but does not fix a conversion
    coefficient. The code uses a conservative small proxy so the constraint is represented
    without dominating storage energy in smoke-scale runs.
    """
    out = np.zeros(int(node_count), dtype=float)
    for update in getattr(round_result, "updates", []):
        cid = int(update.client_id)
        if 0 <= cid < len(out):
            out[cid] += float(update.computation_cost) * 1e-6
    return out


def compute_integrated_metrics(
    x: np.ndarray,
    popularity: np.ndarray,
    latency_ms: np.ndarray,
    energy_j: np.ndarray,
    communication_kb: np.ndarray,
    fl_communication_kb: float = 0.0,
    fl_computation_cost: float = 0.0,
    feasibility: Optional[Dict[str, object]] = None,
) -> Dict[str, float]:
    """Compute article-aligned round metrics for the integrated proposed method."""
    placement = validate_placement_matrix(x)
    n, m = placement.shape
    p = _normalise(popularity)[:m]
    latency = np.asarray(latency_ms, dtype=float)[:, :m]
    energy = np.asarray(energy_j, dtype=float)[:, :m]
    comm = np.asarray(communication_kb, dtype=float)[:, :m]

    per_item_latency = np.zeros(m, dtype=float)
    for j in range(m):
        hosts = np.where(placement[:, j] == 1)[0]
        if len(hosts) == 0:
            per_item_latency[j] = float(np.max(latency[:, j]))
        else:
            # Retrieval can use the nearest feasible replica.
            per_item_latency[j] = float(np.min(latency[hosts, j]))
    average_latency_ms = float(np.sum(p * per_item_latency))

    storage_energy_j = float(np.sum(placement * energy))
    # Tiny proxy converts computation steps to joules for a single integrated log.
    fl_energy_j = float(fl_computation_cost) * 1e-6
    total_energy_j = storage_energy_j + fl_energy_j

    storage_communication_kb = float(np.sum(placement * comm))
    total_communication_kb = storage_communication_kb + float(fl_communication_kb)

    replicas = replica_counts(placement)
    success_ratio = 100.0 * float(np.mean(replicas > 0)) if m else 100.0
    if feasibility is not None:
        if not bool(feasibility.get("capacity_ok", True)):
            success_ratio -= 1.0
        if not bool(feasibility.get("energy_ok", True)):
            success_ratio -= 1.0
        if not bool(feasibility.get("communication_ok", True)):
            success_ratio -= 1.0
        if not bool(feasibility.get("replication_ok", True)):
            success_ratio -= 2.0
    success_ratio = float(np.clip(success_ratio, 0.0, 100.0))

    return {
        "average_data_access_latency_ms": average_latency_ms,
        "total_energy_consumption_joule": total_energy_j,
        "storage_energy_joule": storage_energy_j,
        "fl_energy_proxy_joule": fl_energy_j,
        "communication_overhead_kb": total_communication_kb,
        "storage_communication_kb": storage_communication_kb,
        "fl_communication_kb": float(fl_communication_kb),
        "data_storage_retrieval_success_rate_percent": success_ratio,
    }


@dataclass
class ProposedSimulationResult:
    final_placement: np.ndarray
    final_popularity: np.ndarray
    round_logs: pd.DataFrame
    popularity_history: np.ndarray
    summary: Dict[str, object]


def run_proposed_method_simulation(
    dataset: str,
    config_path: str | Path,
    node_count: int,
    storage_capacity_mb: float,
    data_generation_rate_mbps: float,
    max_items: Optional[int] = None,
    rounds: Optional[int] = None,
    prepare_data: bool = False,
    build_network: bool = False,
    synthetic_smoke: bool = False,
    seed: Optional[int] = None,
    max_items_to_scan: Optional[int] = None,
    popularity_mode: str = "federated",
) -> ProposedSimulationResult:
    """Run Phase 5: integrated FL-aware storage simulation.

    This function connects the Phase 4 FedAvg demand estimator to the Phase 3
    trigger-based online storage optimizer. It implements the article workflow:
    initial placement -> FL round -> popularity update -> trigger check ->
    feasible/beneficial storage reconfiguration -> metric logging.
    """
    config = load_yaml(config_path)
    validate_phase0_config(config)
    ensure_project_dirs(config, base_dir=ROOT)
    seed_value = int(seed if seed is not None else config.get("project", {}).get("random_seed", 42))
    set_seed(seed_value)

    safe = safe_dataset_name(dataset)
    processed_dir = ROOT / config["paths"]["processed"]
    results_csv = ROOT / config["paths"]["results_csv"] / "proposed"
    results_json = ROOT / config["paths"]["results_json"]
    models_dir = ROOT / config["paths"]["models"]
    checkpoints_dir = ROOT / config["paths"]["checkpoints"]
    for path in [results_csv, results_json, models_dir, checkpoints_dir]:
        path.mkdir(parents=True, exist_ok=True)

    if prepare_data:
        phase1_args = argparse.Namespace(
            config=str(config_path),
            dataset=dataset,
            raw_dir=None,
            max_samples=None,
            node_count=int(node_count),
            max_items=max_items,
            node_strategy="hash",
            seed=seed_value,
            synthetic_smoke=bool(synthetic_smoke),
        )
        run_phase1(phase1_args)

    if build_network:
        build_phase2_network_state(
            dataset=dataset,
            config_path=config_path,
            node_count=node_count,
            storage_capacity_mb=storage_capacity_mb,
            data_generation_rate_mbps=data_generation_rate_mbps,
            max_items=max_items,
            seed=seed_value,
        )

    state = _load_network_state(config, dataset)
    node_item = _load_required_table(
        processed_dir / f"{safe}_node_item_demand.csv",
        "Run Phase 1 first or pass prepare_data=True.",
    )
    node_indicators = _load_required_table(
        processed_dir / f"{safe}_node_indicators.csv",
        "Run Phase 1 first or pass prepare_data=True.",
    )
    item_metadata = _load_required_table(
        processed_dir / f"{safe}_data_items.csv",
        "Run Phase 1 first or pass prepare_data=True.",
    )

    items = state["items"].copy().sort_values("item_id").reset_index(drop=True)
    if max_items is not None and max_items > 0:
        items = items.head(int(max_items)).copy()
    allowed_items = set(items["item_id"].astype(int).tolist())
    node_item = node_item[node_item["item_id"].astype(int).isin(allowed_items)].copy()
    item_metadata = item_metadata[item_metadata["item_id"].astype(int).isin(allowed_items)].copy()

    fed_table = build_federated_training_table(node_item, node_indicators, item_metadata)
    item_ids = [int(x) for x in fed_table.item_ids]
    # Align cost matrices and item table to FL item order.
    items = items[items["item_id"].astype(int).isin(item_ids)].copy()
    item_order = [int(x) for x in items["item_id"].tolist()]
    if item_order != item_ids:
        order_index = {int(item): pos for pos, item in enumerate(state["items"]["item_id"].astype(int).tolist())}
        cols = [order_index[int(item)] for item in item_ids]
        state["latency_ms"] = np.asarray(state["latency_ms"], dtype=float)[:, cols]
        state["energy_j"] = np.asarray(state["energy_j"], dtype=float)[:, cols]
        state["communication_kb"] = np.asarray(state["communication_kb"], dtype=float)[:, cols]
        state["migration_cost"] = np.asarray(state["migration_cost"], dtype=float)[:, cols]
        items = items.set_index("item_id").loc[item_ids].reset_index()
    else:
        m = len(item_ids)
        state["latency_ms"] = np.asarray(state["latency_ms"], dtype=float)[:, :m]
        state["energy_j"] = np.asarray(state["energy_j"], dtype=float)[:, :m]
        state["communication_kb"] = np.asarray(state["communication_kb"], dtype=float)[:, :m]
        state["migration_cost"] = np.asarray(state["migration_cost"], dtype=float)[:, :m]

    node_status = state["nodes"].merge(state["node_suitability"][["node_id", "q_i"]], on="node_id", how="left")
    clients = make_clients(
        training_table=fed_table.table,
        feature_columns=fed_table.feature_columns,
        target_column=fed_table.target_column,
        item_ids=item_ids,
        node_status=node_status,
    )
    if not clients:
        raise RuntimeError("No FL clients were created from the node-item demand table.")

    assumed = config["assumed_reproducibility_settings"]
    fixed_fl = config["article_fixed_settings"]["federated_learning"]
    fl_cfg = assumed["federated_learning"]
    weights = ObjectiveWeights.from_config(assumed["objective_weights"])
    thresholds = TriggerThresholds.from_config(assumed["reconfiguration_thresholds"])
    rounds_value = int(rounds if rounds is not None else fl_cfg["rounds"])
    max_scan = int(max_items_to_scan) if max_items_to_scan is not None else min(len(item_ids), 25)

    model = DemandPredictionModel.initialize(feature_count=len(fed_table.feature_columns), seed=seed_value)
    node_suitability_table = state["node_suitability"][["node_id", "q_i"]].copy()
    server = FederatedServer(
        model=model,
        clients=clients,
        item_ids=item_ids,
        node_suitability=node_suitability_table,
        participation_ratio=float(fl_cfg["client_participation_ratio"]),
        local_epochs=int(fl_cfg["local_epochs"]),
        batch_size=int(fl_cfg["batch_size"]),
        learning_rate=float(fl_cfg["learning_rate"]),
        aggregation=str(fixed_fl.get("aggregation", "FedAvg")),
        seed=seed_value,
        popularity_momentum=float(fl_cfg.get("popularity_momentum", 0.25)),
    )

    if "initial_popularity" in items.columns:
        popularity = _normalise(items["initial_popularity"].to_numpy(dtype=float))
    else:
        popularity = np.ones(len(item_ids), dtype=float) / max(len(item_ids), 1)
    item_sizes = items.get("total_data_size_mb", pd.Series(np.ones(len(item_ids)))).to_numpy(dtype=float)
    q = state["node_suitability"].sort_values("node_id")["q_i"].to_numpy(dtype=float)
    n = len(q)
    m = len(item_ids)

    budgets = _build_budgets(
        state=state,
        item_count=m,
        default_replication=int(assumed["storage"]["default_replication_level"]),
        migration_budget_fraction=float(assumed["migration"]["budget_fraction_per_round"]),
        fl_energy_j=None,
    )
    initial = build_initial_feasible_placement(
        item_sizes_mb=item_sizes,
        required_replication=budgets.required_replication,
        popularity=popularity,
        node_suitability=q,
        latency_ms=state["latency_ms"],
        energy_j=state["energy_j"],
        communication_kb=state["communication_kb"],
        migration_cost=state["migration_cost"],
        budgets=budgets,
        weights=weights,
    )

    x = initial.x.copy()
    previous_popularity = popularity.copy()
    history: List[np.ndarray] = [previous_popularity.copy()]
    rows: List[Dict[str, object]] = []

    initial_metrics = compute_integrated_metrics(
        x=x,
        popularity=previous_popularity,
        latency_ms=state["latency_ms"],
        energy_j=state["energy_j"],
        communication_kb=state["communication_kb"],
        fl_communication_kb=0.0,
        fl_computation_cost=0.0,
        feasibility=initial.feasibility,
    )

    rows.append(
        {
            "round": 0,
            "selected_clients": "",
            "update_count": 0,
            "total_samples": 0,
            "initial_average_loss": 0.0,
            "average_loss": 0.0,
            "fl_communication_cost_kb": 0.0,
            "fl_computation_cost": 0.0,
            "popularity_l1_change": 0.0,
            "triggered": False,
            "accepted_migrations": 0,
            "attempted_migrations": 0,
            "previous_objective": initial.objective_value,
            "candidate_objective": initial.objective_value,
            "final_objective": initial.objective_value,
            "feasible": bool(initial.feasibility["all_feasible"]),
            **initial_metrics,
            **{f"objective_{k}": float(v) for k, v in initial.breakdown.items()},
        }
    )

    for round_idx in range(1, rounds_value + 1):
        round_result = server.run_round(round_index=round_idx, previous_popularity=previous_popularity)
        current_popularity = round_result.popularity
        if popularity_mode == "uniform":
            current_popularity = np.ones(m, dtype=float) / max(m, 1)
        elif popularity_mode == "frozen_initial":
            current_popularity = history[0].copy()
        elif popularity_mode != "federated":
            raise ValueError("popularity_mode must be one of: federated, uniform, frozen_initial")
        fl_energy = _selected_client_energy(round_result, node_count=n)
        round_budgets = _build_budgets(
            state=state,
            item_count=m,
            default_replication=int(assumed["storage"]["default_replication_level"]),
            migration_budget_fraction=float(assumed["migration"]["budget_fraction_per_round"]),
            fl_energy_j=fl_energy,
        )
        reconfigured = online_reconfigure(
            previous_x=x,
            item_sizes_mb=item_sizes,
            required_replication=round_budgets.required_replication,
            previous_popularity=previous_popularity,
            current_popularity=current_popularity,
            node_suitability=q,
            latency_ms=state["latency_ms"],
            energy_j=state["energy_j"],
            communication_kb=state["communication_kb"],
            migration_cost=state["migration_cost"],
            budgets=round_budgets,
            weights=weights,
            thresholds=thresholds,
            max_items_to_scan=max_scan,
        )
        x = reconfigured.x.copy()
        metrics = compute_integrated_metrics(
            x=x,
            popularity=current_popularity,
            latency_ms=state["latency_ms"],
            energy_j=state["energy_j"],
            communication_kb=state["communication_kb"],
            fl_communication_kb=round_result.communication_cost_kb,
            fl_computation_cost=round_result.computation_cost,
            feasibility=reconfigured.feasibility,
        )
        rows.append(
            {
                "round": int(round_idx),
                "selected_clients": ";".join(str(x) for x in round_result.selected_client_ids),
                "update_count": int(round_result.update_count),
                "total_samples": int(round_result.total_samples),
                "initial_average_loss": float(round_result.initial_average_loss),
                "average_loss": float(round_result.average_loss),
                "fl_communication_cost_kb": float(round_result.communication_cost_kb),
                "fl_computation_cost": float(round_result.computation_cost),
                "popularity_l1_change": float(np.sum(np.abs(current_popularity - previous_popularity))),
                "triggered": bool(reconfigured.triggered),
                "accepted_migrations": int(reconfigured.accepted_migrations),
                "attempted_migrations": int(reconfigured.attempted_migrations),
                "previous_objective": float(reconfigured.previous_objective),
                "candidate_objective": float(reconfigured.candidate_objective),
                "final_objective": float(reconfigured.final_objective),
                "feasible": bool(reconfigured.feasibility["all_feasible"]),
                **metrics,
                **{f"objective_{k}": float(v) for k, v in reconfigured.breakdown.items()},
            }
        )
        previous_popularity = current_popularity.copy()
        history.append(previous_popularity.copy())

    round_logs = pd.DataFrame(rows)
    popularity_history = np.vstack(history)

    placement_npy = save_placement_matrix(x, results_csv / f"{safe}_phase5_final_placement.npy")
    placement_csv = results_csv / f"{safe}_phase5_final_placement.csv"
    placement_to_dataframe(x).to_csv(placement_csv, index=False)
    round_logs_csv = results_csv / f"{safe}_phase5_round_logs.csv"
    round_logs.to_csv(round_logs_csv, index=False)
    popularity_csv = results_csv / f"{safe}_phase5_popularity_history.csv"
    pd.DataFrame(popularity_history, columns=[f"item_{item}" for item in item_ids]).to_csv(popularity_csv, index=False)
    final_popularity_csv = results_csv / f"{safe}_phase5_final_popularity.csv"
    pd.DataFrame({"item_id": item_ids, "p_j": previous_popularity}).to_csv(final_popularity_csv, index=False)

    model_path = models_dir / f"{safe}_phase5_global_demand_model.npz"
    server.model.save_npz(model_path)
    checkpoint_path = checkpoints_dir / f"{safe}_phase5_final_checkpoint.npz"
    np.savez(
        checkpoint_path,
        weights=server.model.weights,
        bias=np.asarray([server.model.bias], dtype=float),
        final_popularity=previous_popularity,
        popularity_history=popularity_history,
        final_placement=x,
        item_ids=np.asarray(item_ids, dtype=int),
        round_logs=round_logs.to_numpy(dtype=object),
    )
    placement_md5 = write_md5(Path(placement_npy))
    model_md5 = write_md5(model_path)
    checkpoint_md5 = write_md5(checkpoint_path)

    final_breakdown = objective_breakdown(
        x=x,
        popularity=previous_popularity,
        node_suitability=q,
        latency_ms=state["latency_ms"],
        energy_j=state["energy_j"],
        communication_kb=state["communication_kb"],
        migration_cost=state["migration_cost"],
        weights=weights,
        previous_x=None,
    )
    final_objective = storage_objective(
        x=x,
        popularity=previous_popularity,
        node_suitability=q,
        latency_ms=state["latency_ms"],
        energy_j=state["energy_j"],
        communication_kb=state["communication_kb"],
        migration_cost=state["migration_cost"],
        weights=weights,
        previous_x=None,
    )
    final_metrics = compute_integrated_metrics(
        x=x,
        popularity=previous_popularity,
        latency_ms=state["latency_ms"],
        energy_j=state["energy_j"],
        communication_kb=state["communication_kb"],
        fl_communication_kb=float(round_logs["fl_communication_cost_kb"].sum()) if not round_logs.empty else 0.0,
        fl_computation_cost=float(round_logs["fl_computation_cost"].sum()) if not round_logs.empty else 0.0,
        feasibility={"capacity_ok": True, "energy_ok": True, "communication_ok": True, "replication_ok": True},
    )

    summary = {
        "dataset": dataset,
        "phase": 5,
        "method": "full_integrated_federated_learning_aware_distributed_storage",
        "scenario": {
            "node_count": int(node_count),
            "storage_capacity_mb": float(storage_capacity_mb),
            "data_generation_rate_mbps": float(data_generation_rate_mbps),
            "max_items": int(max_items) if max_items is not None else None,
            "rounds": int(rounds_value),
            "seed": int(seed_value),
            "synthetic_smoke": bool(synthetic_smoke),
            "popularity_mode": str(popularity_mode),
        },
        "configuration": {
            "aggregation": str(fixed_fl.get("aggregation", "FedAvg")),
            "objective_weights": assumed["objective_weights"],
            "node_suitability_weights": assumed["node_suitability_weights"],
            "reconfiguration_thresholds": assumed["reconfiguration_thresholds"],
            "default_replication_level": int(assumed["storage"]["default_replication_level"]),
        },
        "initial": {
            "objective": float(initial.objective_value),
            "feasibility": initial.feasibility,
            "breakdown": initial.breakdown,
            "metrics": initial_metrics,
            "metadata": initial.metadata,
        },
        "final": {
            "objective": float(final_objective),
            "breakdown": final_breakdown,
            "metrics": final_metrics,
            "total_triggered_rounds": int(round_logs["triggered"].sum()) if "triggered" in round_logs.columns else 0,
            "total_accepted_migrations": int(round_logs["accepted_migrations"].sum()) if "accepted_migrations" in round_logs.columns else 0,
            "final_average_loss": float(round_logs["average_loss"].iloc[-1]) if not round_logs.empty else 0.0,
            "total_fl_communication_cost_kb": float(round_logs["fl_communication_cost_kb"].sum()) if not round_logs.empty else 0.0,
            "total_fl_computation_cost": float(round_logs["fl_computation_cost"].sum()) if not round_logs.empty else 0.0,
        },
        "federated_training_table": fed_table.metadata,
        "client_count": int(len(clients)),
        "eligible_client_count": int(sum(client.is_eligible() for client in clients)),
        "outputs": {
            "round_logs_csv": str(round_logs_csv),
            "popularity_history_csv": str(popularity_csv),
            "final_popularity_csv": str(final_popularity_csv),
            "final_placement_npy": str(placement_npy),
            "final_placement_npy_md5": placement_md5,
            "final_placement_csv": str(placement_csv),
            "global_model_npz": str(model_path),
            "global_model_md5": model_md5,
            "final_checkpoint_npz": str(checkpoint_path),
            "final_checkpoint_md5": checkpoint_md5,
        },
    }
    summary_path = results_json / f"{safe}_phase5_proposed_summary.json"
    save_json(summary, summary_path)
    summary["outputs"]["summary_json"] = str(summary_path)

    return ProposedSimulationResult(
        final_placement=x,
        final_popularity=previous_popularity,
        round_logs=round_logs,
        popularity_history=popularity_history,
        summary=summary,
    )
