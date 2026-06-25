from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from src.federated.model import DemandPredictionModel, parameter_delta, parameter_l2_norm
from src.federated.popularity import local_item_distribution


@dataclass
class ClientUpdate:
    client_id: int
    num_samples: int
    parameters: Dict[str, np.ndarray]
    delta: Dict[str, np.ndarray]
    local_loss: float
    initial_loss: float
    p_hat_by_item: Dict[int, float]
    local_indicators: Dict[str, float]
    communication_cost_kb: float
    computation_cost: float


@dataclass
class FederatedClient:
    client_id: int
    rows: pd.DataFrame
    feature_columns: List[str]
    target_column: str
    item_ids: Sequence[int]
    link_ok: bool = True
    battery_ok: bool = True

    @property
    def num_samples(self) -> int:
        return int(len(self.rows))

    def is_eligible(self) -> bool:
        return bool(self.link_ok and self.battery_ok and self.num_samples > 0)

    def _features_and_target(self) -> tuple[np.ndarray, np.ndarray]:
        x = self.rows[self.feature_columns].to_numpy(dtype=float)
        y = pd.to_numeric(self.rows[self.target_column], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        y = np.clip(y, 0.0, 1.0)
        return x, y

    def train(
        self,
        global_model: DemandPredictionModel,
        local_epochs: int,
        batch_size: int,
        learning_rate: float,
        round_index: int,
        seed: int,
    ) -> ClientUpdate:
        if not self.is_eligible():
            raise ValueError(f"Client {self.client_id} is not eligible for training.")
        before = global_model.get_parameters()
        local_model = global_model.copy()
        x, y = self._features_and_target()
        history = local_model.train_local(
            x=x,
            y=y,
            epochs=local_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            seed=seed + int(round_index) * 1009 + int(self.client_id),
        )
        after = local_model.get_parameters()
        delta = parameter_delta(after=after, before=before)
        predictions = local_model.predict(x).reshape(-1) if len(x) else np.array([], dtype=float)
        p_hat = local_item_distribution(self.rows, item_ids=self.item_ids, prediction_values=predictions, target_column=self.target_column)

        local_indicators = {
            "mean_prediction": float(predictions.mean()) if predictions.size else 0.0,
            "mean_observed_demand": float(np.mean(y)) if y.size else 0.0,
            "local_error_trend": float(history["final_loss"] - history["initial_loss"]),
        }
        param_bytes = global_model.parameter_count * 8
        indicator_bytes = (len(local_indicators) + len(p_hat)) * 8
        # update + summarized indicators; this follows the article's transmitted-payload description.
        communication_cost_kb = float((param_bytes + indicator_bytes) / 1024.0)
        computation_cost = float(max(self.num_samples, 1) * max(local_epochs, 1) * max(len(self.feature_columns), 1))
        return ClientUpdate(
            client_id=int(self.client_id),
            num_samples=self.num_samples,
            parameters=after,
            delta=delta,
            local_loss=float(history["final_loss"]),
            initial_loss=float(history["initial_loss"]),
            p_hat_by_item=p_hat,
            local_indicators=local_indicators,
            communication_cost_kb=communication_cost_kb,
            computation_cost=computation_cost,
        )


def make_clients(
    training_table: pd.DataFrame,
    feature_columns: List[str],
    target_column: str,
    item_ids: Sequence[int],
    node_status: pd.DataFrame | None = None,
    min_link_quality: float = 0.05,
    min_residual_energy_j: float = 0.0,
) -> List[FederatedClient]:
    if "node_id" not in training_table.columns:
        raise ValueError("training_table must include node_id.")
    status = pd.DataFrame()
    if node_status is not None and not node_status.empty:
        status = node_status.copy()
        status["node_id"] = pd.to_numeric(status["node_id"], errors="coerce").fillna(-1).astype(int)
        status = status.groupby("node_id", as_index=False).first()

    clients: List[FederatedClient] = []
    for node_id, rows in training_table.groupby("node_id"):
        nid = int(node_id)
        link_ok = True
        battery_ok = True
        if not status.empty and nid in set(status["node_id"].astype(int).tolist()):
            row = status[status["node_id"].astype(int) == nid].iloc[0]
            if "link_quality" in row.index:
                link_ok = float(row["link_quality"]) >= float(min_link_quality)
            if "residual_energy_j" in row.index:
                battery_ok = float(row["residual_energy_j"]) >= float(min_residual_energy_j)
        clients.append(
            FederatedClient(
                client_id=nid,
                rows=rows.reset_index(drop=True),
                feature_columns=list(feature_columns),
                target_column=target_column,
                item_ids=list(item_ids),
                link_ok=bool(link_ok),
                battery_ok=bool(battery_ok),
            )
        )
    return sorted(clients, key=lambda c: c.client_id)
