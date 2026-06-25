from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from src.federated.client import ClientUpdate, FederatedClient
from src.federated.client_selection import select_clients
from src.federated.fedavg import aggregate_parameters, weighted_mean
from src.federated.model import DemandPredictionModel
from src.federated.popularity import compute_global_popularity, smooth_popularity


@dataclass
class RoundResult:
    round_index: int
    selected_client_ids: List[int]
    update_count: int
    total_samples: int
    average_loss: float
    initial_average_loss: float
    communication_cost_kb: float
    computation_cost: float
    popularity: np.ndarray
    updates: List[ClientUpdate]


@dataclass
class FederatedRunResult:
    final_model: DemandPredictionModel
    final_popularity: np.ndarray
    round_logs: pd.DataFrame
    popularity_history: np.ndarray
    metadata: Dict[str, object]


class FederatedServer:
    def __init__(
        self,
        model: DemandPredictionModel,
        clients: Sequence[FederatedClient],
        item_ids: Sequence[int],
        node_suitability: pd.DataFrame | None = None,
        participation_ratio: float = 0.3,
        local_epochs: int = 3,
        batch_size: int = 64,
        learning_rate: float = 1e-3,
        aggregation: str = "FedAvg",
        seed: int = 42,
        popularity_momentum: float = 0.25,
    ) -> None:
        self.model = model.copy()
        self.clients = list(clients)
        self.item_ids = [int(x) for x in item_ids]
        self.node_suitability = node_suitability
        self.participation_ratio = float(participation_ratio)
        self.local_epochs = int(local_epochs)
        self.batch_size = int(batch_size)
        self.learning_rate = float(learning_rate)
        self.aggregation = str(aggregation)
        self.seed = int(seed)
        self.popularity_momentum = float(popularity_momentum)
        if self.aggregation.lower() != "fedavg":
            raise ValueError("Phase 4 implements FedAvg because it is the article-defined aggregation method.")

    def run_round(self, round_index: int, previous_popularity: np.ndarray) -> RoundResult:
        selected = select_clients(
            clients=self.clients,
            participation_ratio=self.participation_ratio,
            round_index=round_index,
            seed=self.seed,
            node_suitability=self.node_suitability,
            min_clients=1,
        )
        updates: List[ClientUpdate] = []
        for client in selected:
            updates.append(
                client.train(
                    global_model=self.model,
                    local_epochs=self.local_epochs,
                    batch_size=self.batch_size,
                    learning_rate=self.learning_rate,
                    round_index=round_index,
                    seed=self.seed,
                )
            )
        if updates:
            self.model.set_parameters(aggregate_parameters(updates))
            current_pop = compute_global_popularity(updates, self.item_ids)
            current_pop = smooth_popularity(previous=previous_popularity, current=current_pop, momentum=self.popularity_momentum)
        else:
            current_pop = np.asarray(previous_popularity, dtype=float)
            current_pop = current_pop / max(float(current_pop.sum()), 1e-12)

        weights = [update.num_samples for update in updates]
        avg_loss = weighted_mean([update.local_loss for update in updates], weights) if updates else 0.0
        init_loss = weighted_mean([update.initial_loss for update in updates], weights) if updates else 0.0
        return RoundResult(
            round_index=int(round_index),
            selected_client_ids=[int(client.client_id) for client in selected],
            update_count=int(len(updates)),
            total_samples=int(sum(update.num_samples for update in updates)),
            average_loss=float(avg_loss),
            initial_average_loss=float(init_loss),
            communication_cost_kb=float(sum(update.communication_cost_kb for update in updates)),
            computation_cost=float(sum(update.computation_cost for update in updates)),
            popularity=current_pop,
            updates=updates,
        )

    def run(self, rounds: int, initial_popularity: np.ndarray | None = None) -> FederatedRunResult:
        rounds = max(1, int(rounds))
        if initial_popularity is None:
            popularity = np.ones(len(self.item_ids), dtype=float) / max(len(self.item_ids), 1)
        else:
            popularity = np.asarray(initial_popularity, dtype=float)
            if popularity.shape != (len(self.item_ids),):
                raise ValueError("initial_popularity length must match item_ids.")
            popularity = popularity / max(float(popularity.sum()), 1e-12)

        log_rows: List[Dict[str, object]] = []
        history = [popularity.copy()]
        for r in range(1, rounds + 1):
            result = self.run_round(round_index=r, previous_popularity=popularity)
            popularity = result.popularity
            history.append(popularity.copy())
            log_rows.append(
                {
                    "round": int(r),
                    "selected_clients": ";".join(str(x) for x in result.selected_client_ids),
                    "update_count": int(result.update_count),
                    "total_samples": int(result.total_samples),
                    "initial_average_loss": float(result.initial_average_loss),
                    "average_loss": float(result.average_loss),
                    "communication_cost_kb": float(result.communication_cost_kb),
                    "computation_cost": float(result.computation_cost),
                    "popularity_l1_change": float(np.sum(np.abs(history[-1] - history[-2]))),
                }
            )
        logs = pd.DataFrame(log_rows)
        return FederatedRunResult(
            final_model=self.model.copy(),
            final_popularity=popularity,
            round_logs=logs,
            popularity_history=np.vstack(history),
            metadata={
                "rounds": int(rounds),
                "client_count": int(len(self.clients)),
                "item_count": int(len(self.item_ids)),
                "participation_ratio": float(self.participation_ratio),
                "local_epochs": int(self.local_epochs),
                "batch_size": int(self.batch_size),
                "learning_rate": float(self.learning_rate),
                "aggregation": self.aggregation,
                "total_communication_cost_kb": float(logs["communication_cost_kb"].sum()) if not logs.empty else 0.0,
                "total_computation_cost": float(logs["computation_cost"].sum()) if not logs.empty else 0.0,
                "final_average_loss": float(logs["average_loss"].iloc[-1]) if not logs.empty else 0.0,
            },
        )
