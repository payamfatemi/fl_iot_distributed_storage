# Phase 5 Notes — Full Proposed Method Integration

Phase 5 connects the previous engineering blocks into one round-by-round simulation:

1. Phase 1 prepares the dataset, node partitions, data items, node indicators, and local demand estimates.
2. Phase 2 builds the IoT topology and the cost matrices T_ij, E_ij, C_ij, and M_ij.
3. Phase 3 creates the initial feasible placement matrix and applies trigger-based online reconfiguration.
4. Phase 4 runs the FedAvg demand estimator and updates p_j at every federated round.
5. Phase 5 executes the article workflow end-to-end.

The loop is:

```text
initial placement x(0)
for each federated round t:
    select resource-aware clients
    train local demand models
    aggregate with FedAvg
    update global popularity p(t)
    check popularity/cost trigger
    reconfigure placement only if feasible and beneficial
    log objective, latency, energy, communication, success ratio
```

Outputs are saved under:

```text
outputs/results/csv/proposed/
outputs/results/json/
outputs/models/
outputs/checkpoints/
```

Model, checkpoint, and final placement artifacts also receive `.md5` checksum files.
