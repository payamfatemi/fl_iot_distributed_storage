from __future__ import annotations

from pathlib import Path

import numpy as np

from src.simulation.proposed_method import compute_integrated_metrics, run_proposed_method_simulation


ROOT = Path(__file__).resolve().parents[1]


def test_integrated_metrics_basic_values() -> None:
    x = np.array([[1, 0], [0, 1]], dtype=int)
    pop = np.array([0.7, 0.3], dtype=float)
    latency = np.array([[10.0, 30.0], [20.0, 12.0]])
    energy = np.ones((2, 2))
    comm = np.ones((2, 2)) * 5.0
    metrics = compute_integrated_metrics(x, pop, latency, energy, comm)
    assert metrics["average_data_access_latency_ms"] == 10.6
    assert metrics["total_energy_consumption_joule"] == 2.0
    assert metrics["communication_overhead_kb"] == 10.0
    assert metrics["data_storage_retrieval_success_rate_percent"] == 100.0


def test_phase5_full_integration_smoke() -> None:
    result = run_proposed_method_simulation(
        dataset="ton_iot",
        config_path=ROOT / "configs" / "article_config.yaml",
        node_count=10,
        storage_capacity_mb=160.0,
        data_generation_rate_mbps=1.0,
        max_items=10,
        rounds=2,
        prepare_data=True,
        build_network=True,
        synthetic_smoke=True,
        seed=123,
        max_items_to_scan=6,
    )
    assert result.summary["phase"] == 5
    assert result.final_placement.shape == (10, 10)
    assert result.final_popularity.shape == (10,)
    assert np.isclose(result.final_popularity.sum(), 1.0)
    assert len(result.round_logs) == 3
    assert bool(result.round_logs["feasible"].all())
    outputs = result.summary["outputs"]
    assert Path(outputs["round_logs_csv"]).exists()
    assert Path(outputs["final_placement_npy"]).exists()
    assert Path(outputs["global_model_npz"]).exists()
    assert Path(outputs["final_checkpoint_npz"]).exists()
