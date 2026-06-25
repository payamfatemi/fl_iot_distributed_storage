from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))


@dataclass
class DemandPredictionModel:
    """Small NumPy model used for federated demand prediction.

    The article states that federated learning is used as a decision-support
    component for demand/popularity estimation and uses FedAvg aggregation.
    It does not define a neural architecture. This lightweight sigmoid-linear
    model is therefore the executable default for reproducing the article's
    FL role without adding heavy framework dependencies.
    """

    weights: np.ndarray
    bias: float = 0.0

    @classmethod
    def initialize(cls, feature_count: int, seed: int = 42, scale: float = 0.02) -> "DemandPredictionModel":
        if feature_count <= 0:
            raise ValueError("feature_count must be positive.")
        rng = np.random.default_rng(seed)
        weights = rng.normal(loc=0.0, scale=scale, size=int(feature_count)).astype(float)
        return cls(weights=weights, bias=0.0)

    @property
    def feature_count(self) -> int:
        return int(self.weights.shape[0])

    @property
    def parameter_count(self) -> int:
        return int(self.weights.size + 1)

    def copy(self) -> "DemandPredictionModel":
        return DemandPredictionModel(weights=self.weights.copy(), bias=float(self.bias))

    def get_parameters(self) -> Dict[str, np.ndarray]:
        return {"weights": self.weights.copy(), "bias": np.asarray([self.bias], dtype=float)}

    def set_parameters(self, parameters: Dict[str, np.ndarray]) -> None:
        weights = np.asarray(parameters["weights"], dtype=float)
        bias_arr = np.asarray(parameters["bias"], dtype=float).reshape(-1)
        if weights.ndim != 1:
            raise ValueError("weights must be a 1D vector.")
        if bias_arr.shape[0] != 1:
            raise ValueError("bias must contain exactly one scalar.")
        self.weights = weights.copy()
        self.bias = float(bias_arr[0])

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.shape[1] != self.feature_count:
            raise ValueError(f"Expected {self.feature_count} features, got {x.shape[1]}.")
        return _sigmoid(x @ self.weights + self.bias)

    def mse_loss(self, x: np.ndarray, y: np.ndarray) -> float:
        y = np.asarray(y, dtype=float).reshape(-1)
        pred = self.predict(x).reshape(-1)
        if pred.shape != y.shape:
            raise ValueError("Prediction and target shapes do not match.")
        return float(np.mean((pred - y) ** 2)) if y.size else 0.0

    def train_local(
        self,
        x: np.ndarray,
        y: np.ndarray,
        epochs: int = 3,
        batch_size: int = 64,
        learning_rate: float = 1e-3,
        seed: int = 42,
    ) -> Dict[str, float]:
        """Train the local model with mini-batch gradient descent on MSE."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        if x.ndim != 2:
            raise ValueError("x must be 2D.")
        if x.shape[0] != y.shape[0]:
            raise ValueError("x and y must contain the same number of rows.")
        if x.shape[1] != self.feature_count:
            raise ValueError(f"Expected {self.feature_count} features, got {x.shape[1]}.")
        if x.shape[0] == 0:
            return {"initial_loss": 0.0, "final_loss": 0.0, "samples": 0.0}
        epochs = max(1, int(epochs))
        batch_size = max(1, int(batch_size))
        lr = float(learning_rate)
        rng = np.random.default_rng(seed)

        initial_loss = self.mse_loss(x, y)
        n = x.shape[0]
        for _ in range(epochs):
            order = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = order[start : start + batch_size]
                xb = x[idx]
                yb = y[idx]
                pred = self.predict(xb).reshape(-1)
                # d/dz MSE(sigmoid(z), y) = 2/n * (pred-y) * pred * (1-pred)
                err = (pred - yb) * pred * (1.0 - pred)
                grad_w = (2.0 / max(len(idx), 1)) * (xb.T @ err)
                grad_b = float((2.0 / max(len(idx), 1)) * np.sum(err))
                self.weights -= lr * grad_w
                self.bias -= lr * grad_b
        final_loss = self.mse_loss(x, y)
        return {"initial_loss": float(initial_loss), "final_loss": float(final_loss), "samples": float(n)}

    def save_npz(self, path: str | Path) -> str:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, weights=self.weights, bias=np.asarray([self.bias], dtype=float))
        return str(path)

    @classmethod
    def load_npz(cls, path: str | Path) -> "DemandPredictionModel":
        data = np.load(path, allow_pickle=False)
        return cls(weights=np.asarray(data["weights"], dtype=float), bias=float(np.asarray(data["bias"]).reshape(-1)[0]))


def parameter_delta(after: Dict[str, np.ndarray], before: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    return {key: np.asarray(after[key], dtype=float) - np.asarray(before[key], dtype=float) for key in before}


def parameter_l2_norm(parameters: Dict[str, np.ndarray]) -> float:
    return float(np.sqrt(sum(float(np.sum(np.asarray(v, dtype=float) ** 2)) for v in parameters.values())))
