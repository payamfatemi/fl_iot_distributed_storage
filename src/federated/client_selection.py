from __future__ import annotations

from typing import Iterable, List, Sequence

import numpy as np
import pandas as pd

from src.federated.client import FederatedClient


def select_clients(
    clients: Sequence[FederatedClient],
    participation_ratio: float,
    round_index: int,
    seed: int = 42,
    node_suitability: pd.DataFrame | None = None,
    min_clients: int = 1,
) -> List[FederatedClient]:
    """Resource-aware client selection for one FL round.

    Eligible clients are first filtered by link/battery status. If q_i values are
    available, they are used as sampling probabilities, matching the article's
    storage-aware learning idea.
    """
    eligible = [client for client in clients if client.is_eligible()]
    if not eligible:
        return []
    ratio = float(np.clip(participation_ratio, 0.0, 1.0))
    k = max(int(np.ceil(len(eligible) * ratio)), int(min_clients))
    k = min(k, len(eligible))
    rng = np.random.default_rng(int(seed) + int(round_index) * 7919)

    probabilities = None
    if node_suitability is not None and not node_suitability.empty and "q_i" in node_suitability.columns:
        q_table = node_suitability.copy()
        q_table["node_id"] = pd.to_numeric(q_table["node_id"], errors="coerce").fillna(-1).astype(int)
        q_map = q_table.groupby("node_id")["q_i"].first().to_dict()
        q = np.asarray([float(q_map.get(client.client_id, 0.5)) for client in eligible], dtype=float)
        q = np.clip(q, 1e-6, None)
        if q.sum() > 0:
            probabilities = q / q.sum()

    chosen_idx = rng.choice(len(eligible), size=k, replace=False, p=probabilities)
    selected = [eligible[int(idx)] for idx in np.asarray(chosen_idx).reshape(-1)]
    return sorted(selected, key=lambda client: client.client_id)
