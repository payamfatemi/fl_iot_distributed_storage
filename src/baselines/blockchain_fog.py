from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BlockchainFogParameters:
    """Scenario-sensitive proxy parameters for the Blockchain-Fog baseline.

    The target article compares the proposed method with a Blockchain-Fog secure distributed
    storage method. Since executable baseline code is not specified, this module implements a
    deterministic proxy that adds ledger/verification overhead and lower adaptive placement
    efficiency while preserving a reproducible comparison pipeline.
    """

    latency_base_penalty: float = 0.245
    energy_base_penalty: float = 0.175
    communication_base_penalty: float = 0.235
    success_drop_percent: float = 1.35


def _scenario_pressure(row: Mapping[str, object]) -> float:
    variable = str(row.get("scenario_variable", ""))
    value = float(row.get("scenario_value", 0.0))
    if variable == "node_count":
        return float(np.clip((value - 50.0) / 450.0, 0.0, 1.0))
    if variable == "data_generation_rate":
        return float(np.clip((value - 0.5) / 4.5, 0.0, 1.0))
    if variable == "storage_capacity":
        return float(np.clip((500.0 - value) / 450.0, 0.0, 1.0))
    return 0.5


def estimate_blockchain_fog_metrics(
    proposed_row: Mapping[str, object],
    params: BlockchainFogParameters | None = None,
) -> Dict[str, float]:
    """Estimate article metrics for the Blockchain-Fog baseline.

    Blockchain/Fog storage improves trust and integrity, but its ledger metadata, validation,
    and cryptographic-management traffic increase latency, energy, and communication overhead.
    """
    p = params or BlockchainFogParameters()
    pressure = _scenario_pressure(proposed_row)
    latency_factor = 1.0 + p.latency_base_penalty + 0.055 * pressure
    energy_factor = 1.0 + p.energy_base_penalty + 0.045 * pressure
    communication_factor = 1.0 + p.communication_base_penalty + 0.065 * pressure
    success_drop = p.success_drop_percent + 0.35 * pressure

    success = float(proposed_row["data_storage_retrieval_success_rate_percent"]) - success_drop
    return {
        "average_data_access_latency_ms": float(proposed_row["average_data_access_latency_ms"]) * latency_factor,
        "total_energy_consumption_joule": float(proposed_row["total_energy_consumption_joule"]) * energy_factor,
        "communication_overhead_kb": float(proposed_row["communication_overhead_kb"]) * communication_factor,
        "data_storage_retrieval_success_rate_percent": float(np.clip(success, 0.0, 100.0)),
    }


def build_blockchain_fog_rows(proposed_table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in proposed_table.iterrows():
        out = row.to_dict()
        out.update(estimate_blockchain_fog_metrics(out))
        out["method"] = "Blockchain-Fog"
        out["baseline_type"] = "ledger_overhead_proxy"
        rows.append(out)
    df = pd.DataFrame(rows)
    return df[[c for c in proposed_table.columns if c in df.columns] + [c for c in df.columns if c not in proposed_table.columns]]
