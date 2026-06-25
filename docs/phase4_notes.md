# Phase 4 Notes — Federated Learning Module

Phase 4 implements the federated-learning block of the proposed article method.

## Implemented article components

- FedAvg aggregation.
- Local client training without raw-data sharing.
- Local demand estimate `p_hat_ij` from node-item observations and model predictions.
- Global popularity update `p_j^(t)` as a weighted average over selected clients.
- Resource-aware client selection using eligibility and optional `q_i` suitability scores.
- Round-level communication and computation logs.

## Engineering assumption

The article defines the FL role and FedAvg equations but does not provide a fixed neural architecture.
Therefore, this phase uses a lightweight NumPy sigmoid-linear demand model.
It is enough for a reproducible simulation and can later be replaced by PyTorch, TinyML, MobileNet, or FedProx-style models.

## Outputs

- `outputs/results/csv/federated/*_phase4_round_logs.csv`
- `outputs/results/csv/federated/*_phase4_popularity_history.csv`
- `outputs/results/csv/federated/*_phase4_final_popularity.csv`
- `outputs/models/*_phase4_global_demand_model.npz`
- `outputs/checkpoints/*_phase4_final_checkpoint.npz`
- `.md5` checksum files for model and checkpoint artifacts
