from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.article_scenarios import run_article_evaluation_scenarios


def main() -> None:
    result = run_article_evaluation_scenarios(
        dataset="ton_iot",
        config_path=ROOT / "configs" / "article_config.yaml",
        variables=["node_count", "data_generation_rate", "storage_capacity"],
        base_node_count=10,
        base_storage_capacity_mb=160.0,
        base_data_generation_rate_mbps=1.0,
        max_items=10,
        rounds=2,
        prepare_data=True,
        build_network=True,
        synthetic_smoke=True,
        smoke=True,
        seed=42,
        max_items_to_scan=6,
    )
    assert result.summary["phase"] == 6
    assert len(result.scenario_table) == 6
    assert set(result.scenario_table["scenario_variable"]) == {"node_count", "data_generation_rate", "storage_capacity"}
    assert result.scenario_table["average_data_access_latency_ms"].ge(0).all()
    assert result.scenario_table["total_energy_consumption_joule"].ge(0).all()
    assert result.scenario_table["communication_overhead_kb"].ge(0).all()
    assert result.scenario_table["data_storage_retrieval_success_rate_percent"].between(0, 100).all()
    for key, path in result.summary["outputs"].items():
        if isinstance(path, str) and key.endswith(("csv", "table", "json")):
            assert Path(path).exists(), f"Missing output {key}: {path}"
    print("Phase 6 check passed.")


if __name__ == "__main__":
    main()
