# Phase 0 Notes

This phase creates a reproducible foundation. No dataset-specific processing or mathematical optimization is implemented yet.

## Fixed from article

- Datasets: TON_IoT and IoT-23
- Split: 80% training and 20% testing
- Aggregation: FedAvg
- Core method: federated demand prediction plus distributed storage optimization
- Reconfiguration: trigger-based incremental migration
- Metrics: latency, energy, communication overhead, success ratio

## Assumed for implementation

The article does not provide numeric values for all hyperparameters. These are placed in `configs/article_config.yaml` under `assumed_reproducibility_settings`.

These values should be reviewed before final experiments.
