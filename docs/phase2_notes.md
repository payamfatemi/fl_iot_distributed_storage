# Phase 2 Notes: Network and Cost Model

Phase 2 implements the engineering state used by the article's mathematical formulation.

The article defines the online storage objective using these per-node and per-item cost terms:

- `T_ij`: access latency
- `E_ij`: energy cost
- `C_ij`: communication cost
- `M_ij`: migration cost
- `q_i`: node suitability score

This phase creates the simulation layer that computes those quantities before the storage optimizer is implemented in Phase 3.

## Implemented modules

```text
src/network/node.py
src/network/topology.py
src/network/cost_models.py
src/network/state_update.py
```

## Main outputs

For each dataset, Phase 2 writes:

```text
outputs/results/csv/network/{dataset}_nodes.csv
outputs/results/csv/network/{dataset}_items_for_network.csv
outputs/results/csv/network/{dataset}_node_suitability.csv
outputs/results/csv/network/{dataset}_latency_ms.npy
outputs/results/csv/network/{dataset}_energy_j.npy
outputs/results/csv/network/{dataset}_communication_kb.npy
outputs/results/csv/network/{dataset}_migration_cost.npy
outputs/results/csv/network/{dataset}_distance_m.npy
outputs/results/csv/network/{dataset}_hop_proxy.npy
outputs/results/json/{dataset}_phase2_summary.json
```

## Engineering assumptions

The article states the cost variables but does not provide exact physical constants for propagation delay, radio energy, processing energy, or migration scaling. This phase implements explicit reproducibility assumptions in `CostModelConfig`.

These constants can be calibrated later to match the paper's reported Figure 3–10 ranges.

## Run

```bash
python scripts/check_phase2.py --config configs/article_config.yaml
```

Or build one dataset state:

```bash
python scripts/build_network_state.py --dataset ton_iot --config configs/article_config.yaml --node-count 50 --storage-capacity 100 --data-generation-rate 1.0 --max-items 100
```
