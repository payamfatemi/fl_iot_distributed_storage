# Method Overview

This repository implements a federated learning-based distributed storage optimization framework for IoT networks.

The proposed method consists of four main stages:

1. IoT data preprocessing and node-level feature extraction.
2. Federated demand and popularity estimation using local client updates and FedAvg aggregation.
3. Resource-aware data placement and replication optimization under storage, energy, latency, and communication constraints.
4. Trigger-based online reconfiguration and evaluation using latency, energy consumption, communication overhead, and storage/retrieval success rate.

The main implementation modules are:

- `src/federated/`: federated learning, FedAvg, client/server logic, and popularity estimation.
- `src/storage/`: placement objective, constraints, initial placement, and reconfiguration.
- `src/network/`: IoT node modeling, topology, and cost matrices.
- `src/evaluation/`: article scenarios, baseline comparison, ablation, and validation.
