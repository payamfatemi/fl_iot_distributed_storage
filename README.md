# Federated Learning-Based Distributed Storage Optimization for IoT Networks

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20854081.svg)](https://doi.org/10.5281/zenodo.20854081)

Full simulation framework for **Optimized Distributed Data Storage in IoT Networks Using Federated Learning**.

This project implements a federated learning-aware distributed storage system for IoT networks. The goal is to simulate how IoT data can be placed, replicated, and reconfigured across IoT, edge, and fog nodes while using federated learning signals to reduce latency, energy consumption, and communication overhead.

The current package includes **Phases 0 to 8**:

- project setup and reproducibility
- dataset loading and preprocessing
- IoT node partitioning
- network and cost modeling
- storage placement optimization
- federated learning with FedAvg
- full proposed-method simulation
- article-style evaluation scenarios
- baseline comparison
- ablation study
- final validation report

---

## 1. What this project does

The project simulates the article's proposed method:

```text
IoT data generation
    ↓
Local preprocessing and node partitioning
    ↓
Initial distributed data placement
    ↓
Federated demand prediction
    ↓
Popularity and node suitability estimation
    ↓
Trigger-based storage reconfiguration
    ↓
Latency, energy, communication, and success-rate evaluation
    ↓
Comparison with baselines and ablation variants
```

The main idea is simple:

1. Raw IoT data stays local.
2. Each selected IoT node trains a local demand-prediction model.
3. Nodes send model updates and summarized indicators, not raw records.
4. The coordinator uses FedAvg to update a global model.
5. The system estimates data popularity and node suitability.
6. The storage layer places popular data on better nodes.
7. Data migration happens only when it is useful.
8. The final outputs are tables, CSV logs, figures, models, and validation reports.

---

## 2. Article-to-code mapping

| Article concept                   | Code implementation                                  |
| --------------------------------- | ---------------------------------------------------- |
| IoT/edge/fog nodes                | `src/network/node.py`, `src/network/topology.py`     |
| TON_IoT and IoT-23 datasets       | `src/data/load_ton_iot.py`, `src/data/load_iot23.py` |
| 80/20 train-test split            | `src/data/preprocess.py`                             |
| Local data partitions             | `src/data/partition_nodes.py`                        |
| Data items                        | `src/data/build_data_items.py`                       |
| Node suitability score `q_i`      | `src/network/cost_models.py`                         |
| Latency matrix `T_ij`             | `src/network/cost_models.py`                         |
| Energy matrix `E_ij`              | `src/network/cost_models.py`                         |
| Communication matrix `C_ij`       | `src/network/cost_models.py`                         |
| Migration matrix `M_ij`           | `src/network/cost_models.py`                         |
| Binary placement matrix `x[i][j]` | `src/storage/placement_matrix.py`                    |
| Objective function `J(x)`         | `src/storage/objective.py`                           |
| Placement constraints             | `src/storage/constraints.py`                         |
| Initial placement algorithm       | `src/storage/initial_placement.py`                   |
| Trigger condition                 | `src/storage/trigger.py`                             |
| Online reconfiguration            | `src/storage/reconfiguration.py`                     |
| Local FL clients                  | `src/federated/client.py`                            |
| FL server                         | `src/federated/server.py`                            |
| FedAvg                            | `src/federated/fedavg.py`                            |
| Popularity update                 | `src/federated/popularity.py`                        |
| Full proposed method              | `src/simulation/proposed_method.py`                  |
| Evaluation metrics                | `src/evaluation/metrics.py`                          |
| Article scenarios                 | `src/evaluation/article_scenarios.py`                |
| Baseline comparison               | `src/evaluation/compare_methods.py`                  |
| Ablation study                    | `src/evaluation/ablation.py`                         |
| Final validation                  | `src/evaluation/final_validation.py`                 |

---

## 3. Mathematical model implemented

### 3.1 Placement variable

The storage placement matrix is binary:

```text
x[i][j] = 1  means data item j is stored on node i
x[i][j] = 0  means data item j is not stored on node i
```

The matrix is saved as CSV and NumPy files after the proposed-method run.

---

### 3.2 Federated popularity estimate

Each selected client estimates local demand for item `j`.

The coordinator combines local estimates into global popularity:

```text
p_j(t) = weighted average of local p_hat_ij(t)
```

The weight is based on local dataset size.

Code location:

```text
src/federated/popularity.py
```

---

### 3.3 Node suitability score

Each node receives a suitability score based on:

- residual energy
- link quality
- inverse workload
- availability

Conceptually:

```text
q_i = omega_1 * residual_energy
    + omega_2 * link_quality
    + omega_3 * (1 - workload)
    + omega_4 * availability
```

Higher `q_i` means a node is better for storage and FL participation.

Code location:

```text
src/network/cost_models.py
```

---

### 3.4 Multi-objective storage objective

The objective balances:

- popularity-aware latency
- energy cost
- communication overhead
- node suitability penalty
- migration penalty

Conceptually:

```text
J(x) = latency term
     + energy term
     + communication term
     + node suitability penalty
     + migration penalty
```

Code location:

```text
src/storage/objective.py
```

---

### 3.5 Feasibility constraints

The optimizer checks these constraints:

| Constraint       | Meaning                                                   |
| ---------------- | --------------------------------------------------------- |
| Capacity         | A node cannot store more data than its storage capacity.  |
| Replication      | Each data item must have the required number of replicas. |
| Energy           | Node energy use must not exceed remaining energy.         |
| Communication    | Node communication load must stay within its budget.      |
| Migration        | Total migration cost must stay within migration budget.   |
| Binary placement | Placement values must be only 0 or 1.                     |

Code location:

```text
src/storage/constraints.py
```

---

### 3.6 Trigger-based reconfiguration

The system does not migrate data in every round.

Reconfiguration is activated only when:

```text
popularity changed enough
OR
objective cost changed enough
```

This avoids unnecessary data movement.

Code locations:

```text
src/storage/trigger.py
src/storage/reconfiguration.py
```

---

## 4. Project structure

```text
fl_iot_distributed_storage/
├── configs/
│   ├── article_config.yaml
│   ├── default.yaml
│   ├── ton_iot.yaml
│   └── iot23.yaml
│
├── data/
│   ├── raw/
│   │   ├── ton_iot/
│   │   └── iot23/
│   ├── interim/
│   ├── processed/
│   └── splits/
│
├── docs/
│   ├── phase0_notes.md
│   ├── phase1_notes.md
│   ├── phase2_notes.md
│   ├── phase3_notes.md
│   ├── phase4_notes.md
│   ├── phase5_notes.md
│   ├── phase6_notes.md
│   ├── phase7_notes.md
│   └── phase8_notes.md
│
├── outputs/
│   ├── checkpoints/
│   ├── figures/
│   ├── logs/
│   ├── models/
│   └── results/
│       ├── csv/
│       ├── json/
│       └── tables/
│
├── scripts/
│   ├── check_phase0.py
│   ├── check_phase1.py
│   ├── check_phase2.py
│   ├── check_phase3.py
│   ├── check_phase4.py
│   ├── check_phase5.py
│   ├── check_phase6.py
│   ├── check_phase7.py
│   ├── check_phase8.py
│   ├── prepare_data.py
│   ├── build_network_state.py
│   ├── run_storage_optimizer.py
│   ├── run_federated_learning.py
│   ├── run_proposed_method.py
│   ├── run_article_scenarios.py
│   ├── run_method_comparison.py
│   ├── run_ablation.py
│   ├── run_phase8_final.py
│   └── make_figures.py
│
├── src/
│   ├── baselines/
│   ├── data/
│   ├── evaluation/
│   ├── federated/
│   ├── network/
│   ├── simulation/
│   ├── storage/
│   └── utils/
│
├── tests/
├── requirements.txt
├── environment.yml
├── pytest.ini
└── README.md
```

---

## 5. Installation

### 5.1 Windows with `venv`

```bash
cd fl_iot_distributed_storage
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Run the full check:

```bash
python scripts/check_phase8.py --config configs/article_config.yaml
pytest tests
```

Expected result:

```text
Phase 8 check passed.
33 passed
```

---

### 5.2 Linux/macOS with `venv`

```bash
cd fl_iot_distributed_storage
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run tests:

```bash
python scripts/check_phase8.py --config configs/article_config.yaml
pytest tests
```

---

### 5.3 Conda environment

```bash
cd fl_iot_distributed_storage
conda env create -f environment.yml
conda activate fl-iot-storage
python scripts/check_phase8.py --config configs/article_config.yaml
pytest tests
```

---

## 6. Dataset placement

Place raw dataset files here:

```text
data/raw/ton_iot/
data/raw/iot23/
```

Supported input formats:

```text
.csv
.csv.gz
.tsv
.tsv.gz
.json
.jsonl
.ndjson
.log
.log.labeled
.txt
```

For IoT-23, Zeek-style logs with a `#fields` header are supported.

The article uses:

| Dataset | Approximate subset size | Train/test split |
| ------- | ----------------------: | ---------------: |
| TON_IoT |          65,000 samples |            80/20 |
| IoT-23  |          55,000 samples |            80/20 |

The project can run without real data by using synthetic smoke mode. This is only for testing code flow. Real article-level results require real dataset files.

---

## 7. Configuration file

Main config:

```text
configs/article_config.yaml
```

The config is divided into two important sections.

### 7.1 Article-fixed settings

These settings come from the article structure:

```yaml
article_fixed_settings:
  datasets:
    - TON_IoT
    - IoT-23
  train_test_split:
    train_ratio: 0.8
    test_ratio: 0.2
  federated_learning:
    aggregation: FedAvg
  evaluation_variables:
    node_count: 50 to 500
    data_generation_rate: 0.5 to 5.0 Mbps
    storage_capacity: 50 to 500 MB
  evaluation_metrics:
    - average_data_access_latency_ms
    - total_energy_consumption_joule
    - communication_overhead_kb
    - data_storage_retrieval_success_rate_percent
```

### 7.2 Assumed reproducibility settings

The article does not numerically fix every simulation hyperparameter. These values are stored separately:

```yaml
assumed_reproducibility_settings:
  federated_learning:
    rounds: 50
    local_epochs: 3
    client_participation_ratio: 0.3
  objective_weights:
    alpha_latency: 0.35
    beta_energy: 0.25
    gamma_communication: 0.20
    lambda_node_suitability: 0.10
    mu_migration: 0.10
  reconfiguration_thresholds:
    tau_popularity: 0.10
    tau_cost: 0.05
```

Change this section to test different simulation assumptions.

---

## 8. How to run the project from zero

### 8.1 Fast code-only smoke run

This validates the whole pipeline without real data:

```bash
python scripts/check_phase8.py --config configs/article_config.yaml
pytest tests
```

A second smoke option runs a tiny synthetic final pipeline:

```bash
python scripts/run_phase8_final.py ^
  --dataset ton_iot ^
  --config configs/article_config.yaml ^
  --variables all ^
  --ablation-scope fixed ^
  --synthetic-smoke ^
  --smoke ^
  --max-items 10 ^
  --rounds 2
```

Linux/macOS version:

```bash
python scripts/run_phase8_final.py \
  --dataset ton_iot \
  --config configs/article_config.yaml \
  --variables all \
  --ablation-scope fixed \
  --synthetic-smoke \
  --smoke \
  --max-items 10 \
  --rounds 2
```

---

### 8.2 Real data run for TON_IoT

Put TON_IoT files in:

```text
data/raw/ton_iot/
```

Run:

```bash
python scripts/run_phase8_final.py ^
  --dataset ton_iot ^
  --config configs/article_config.yaml ^
  --variables all ^
  --ablation-scope fixed ^
  --prepare-data ^
  --build-network ^
  --max-items 100 ^
  --rounds 50
```

Linux/macOS:

```bash
python scripts/run_phase8_final.py \
  --dataset ton_iot \
  --config configs/article_config.yaml \
  --variables all \
  --ablation-scope fixed \
  --prepare-data \
  --build-network \
  --max-items 100 \
  --rounds 50
```

---

### 8.3 Real data run for IoT-23

Put IoT-23 files in:

```text
data/raw/iot23/
```

Run:

```bash
python scripts/run_phase8_final.py ^
  --dataset iot23 ^
  --config configs/article_config.yaml ^
  --variables all ^
  --ablation-scope fixed ^
  --prepare-data ^
  --build-network ^
  --max-items 100 ^
  --rounds 50
```

Linux/macOS:

```bash
python scripts/run_phase8_final.py \
  --dataset iot23 \
  --config configs/article_config.yaml \
  --variables all \
  --ablation-scope fixed \
  --prepare-data \
  --build-network \
  --max-items 100 \
  --rounds 50
```

---

## 9. Running each phase manually

### 9.1 Phase 0: configuration check

```bash
python scripts/check_phase0.py --config configs/article_config.yaml
```

Purpose:

- verifies config loading
- checks required folders
- checks reproducibility sections

---

### 9.2 Phase 1: prepare data

TON_IoT:

```bash
python scripts/prepare_data.py ^
  --dataset ton_iot ^
  --config configs/article_config.yaml ^
  --node-count 50 ^
  --max-samples 65000 ^
  --max-items 100
```

IoT-23:

```bash
python scripts/prepare_data.py ^
  --dataset iot23 ^
  --config configs/article_config.yaml ^
  --node-count 50 ^
  --max-samples 55000 ^
  --max-items 100
```

Outputs:

```text
outputs/results/json/{dataset}_phase1_summary.json
data/processed/{dataset}_processed.csv
data/processed/{dataset}_records_with_nodes_items.csv
data/processed/{dataset}_node_item_demand.csv
data/processed/{dataset}_node_indicators.csv
data/processed/{dataset}_data_items.csv
data/splits/{dataset}_train.csv
data/splits/{dataset}_test.csv
```

---

### 9.3 Phase 2: build network state

```bash
python scripts/build_network_state.py ^
  --dataset ton_iot ^
  --config configs/article_config.yaml ^
  --node-count 50 ^
  --storage-capacity 100 ^
  --data-generation-rate 1.0 ^
  --max-items 100
```

Outputs:

```text
outputs/results/csv/network/{dataset}_nodes.csv
outputs/results/csv/network/{dataset}_node_suitability.csv
outputs/results/csv/network/{dataset}_latency_ms.npy
outputs/results/csv/network/{dataset}_energy_j.npy
outputs/results/csv/network/{dataset}_communication_kb.npy
outputs/results/csv/network/{dataset}_migration_cost.npy
outputs/results/csv/network/{dataset}_phase2_network_summary.json
```

---

### 9.4 Phase 3: run storage optimizer

```bash
python scripts/run_storage_optimizer.py ^
  --dataset ton_iot ^
  --config configs/article_config.yaml ^
  --node-count 50 ^
  --storage-capacity 100 ^
  --data-generation-rate 1.0 ^
  --max-items 100 ^
  --build-network
```

Purpose:

- builds initial placement matrix
- checks constraints
- calculates objective value
- tests online reconfiguration logic

---

### 9.5 Phase 4: run federated learning only

```bash
python scripts/run_federated_learning.py ^
  --dataset ton_iot ^
  --config configs/article_config.yaml ^
  --node-count 50 ^
  --storage-capacity 100 ^
  --data-generation-rate 1.0 ^
  --max-items 100 ^
  --rounds 50 ^
  --prepare-data ^
  --build-network
```

Purpose:

- runs local demand models
- aggregates with FedAvg
- updates popularity estimates
- saves model and logs

Outputs:

```text
outputs/models/{dataset}_phase5_global_demand_model.npz
outputs/models/{dataset}_phase5_global_demand_model.npz.md5
outputs/checkpoints/{dataset}_phase5_final_checkpoint.npz
outputs/checkpoints/{dataset}_phase5_final_checkpoint.npz.md5
```

---

### 9.6 Phase 5: run the full proposed method

```bash
python scripts/run_proposed_method.py ^
  --dataset ton_iot ^
  --config configs/article_config.yaml ^
  --node-count 50 ^
  --storage-capacity 100 ^
  --data-generation-rate 1.0 ^
  --max-items 100 ^
  --rounds 50 ^
  --prepare-data ^
  --build-network
```

Outputs:

```text
outputs/results/csv/proposed/{dataset}_phase5_round_logs.csv
outputs/results/csv/proposed/{dataset}_phase5_final_placement.csv
outputs/results/csv/proposed/{dataset}_phase5_final_placement.npy
outputs/results/csv/proposed/{dataset}_phase5_final_popularity.csv
outputs/results/csv/proposed/{dataset}_phase5_popularity_history.csv
outputs/results/json/{dataset}_phase5_proposed_summary.json
```

---

### 9.7 Phase 6: run article scenarios

Run all article variables:

```bash
python scripts/run_article_scenarios.py ^
  --dataset ton_iot ^
  --config configs/article_config.yaml ^
  --variables all ^
  --prepare-data ^
  --build-network ^
  --max-items 100 ^
  --rounds 50
```

Run only node-count scenario:

```bash
python scripts/run_article_scenarios.py ^
  --dataset ton_iot ^
  --variables node_count ^
  --prepare-data ^
  --build-network ^
  --max-items 100 ^
  --rounds 50
```

Run only data-rate scenario:

```bash
python scripts/run_article_scenarios.py ^
  --dataset ton_iot ^
  --variables data_generation_rate ^
  --prepare-data ^
  --build-network ^
  --max-items 100 ^
  --rounds 50
```

Run only storage-capacity scenario:

```bash
python scripts/run_article_scenarios.py ^
  --dataset ton_iot ^
  --variables storage_capacity ^
  --prepare-data ^
  --build-network ^
  --max-items 100 ^
  --rounds 50
```

Outputs:

```text
outputs/results/csv/article_scenarios/{dataset}_phase6_article_scenarios.csv
outputs/results/csv/article_scenarios/{dataset}_phase6_node_count.csv
outputs/results/csv/article_scenarios/{dataset}_phase6_data_generation_rate.csv
outputs/results/csv/article_scenarios/{dataset}_phase6_storage_capacity.csv
outputs/results/tables/{dataset}_phase6_article_scenarios.md
outputs/results/json/{dataset}_phase6_article_scenarios_summary.json
```

---

### 9.8 Phase 7: run method comparison

```bash
python scripts/run_method_comparison.py ^
  --dataset ton_iot ^
  --config configs/article_config.yaml ^
  --variables all ^
  --prepare-data ^
  --build-network ^
  --max-items 100 ^
  --rounds 50
```

This compares:

1. Proposed FL-Aware Distributed Storage
2. Hierarchical Distributed Storage
3. Blockchain-Fog

Outputs:

```text
outputs/results/csv/comparisons/{dataset}_phase7_method_comparison.csv
outputs/results/csv/comparisons/{dataset}_phase7_improvement_summary.csv
outputs/results/tables/{dataset}_phase7_method_comparison.md
outputs/results/json/{dataset}_phase7_method_comparison_summary.json
outputs/figures/phase7/*.png
outputs/figures/phase7/*.pdf
```

---

### 9.9 Phase 8: run ablation study

Fixed-scenario ablation:

```bash
python scripts/run_ablation.py ^
  --dataset ton_iot ^
  --config configs/article_config.yaml ^
  --scope fixed ^
  --prepare-data ^
  --build-network ^
  --max-items 100 ^
  --rounds 50
```

Article-variable ablation:

```bash
python scripts/run_ablation.py ^
  --dataset ton_iot ^
  --config configs/article_config.yaml ^
  --scope article_variables ^
  --variables all ^
  --prepare-data ^
  --build-network ^
  --max-items 100 ^
  --rounds 50
```

Run selected ablation variants only:

```bash
python scripts/run_ablation.py ^
  --dataset ton_iot ^
  --scope fixed ^
  --variants full_proposed,no_federated_popularity,static_placement ^
  --prepare-data ^
  --build-network ^
  --max-items 100 ^
  --rounds 50
```

Ablation variants:

| Variant key               | Meaning                                                 |
| ------------------------- | ------------------------------------------------------- |
| `full_proposed`           | Complete method.                                        |
| `no_federated_popularity` | Uses uniform popularity instead of FL demand estimates. |
| `no_node_suitability`     | Removes node suitability penalty.                       |
| `no_communication_term`   | Removes communication term from objective.              |
| `no_migration_penalty`    | Removes migration penalty.                              |
| `no_trigger_control`      | Reconfigures without trigger control.                   |
| `static_placement`        | Keeps initial placement fixed.                          |

Outputs:

```text
outputs/results/csv/ablation/{dataset}_phase8_ablation.csv
outputs/results/csv/ablation/{dataset}_phase8_ablation_degradation_summary.csv
outputs/results/tables/{dataset}_phase8_ablation.md
outputs/results/json/{dataset}_phase8_ablation_summary.json
outputs/results/json/ablation_configs/*.yaml
outputs/figures/phase8_ablation/*.png
outputs/figures/phase8_ablation/*.pdf
```

---

### 9.10 Phase 8 final run

This is the main command for final outputs:

```bash
python scripts/run_phase8_final.py ^
  --dataset ton_iot ^
  --config configs/article_config.yaml ^
  --variables all ^
  --ablation-scope fixed ^
  --prepare-data ^
  --build-network ^
  --max-items 100 ^
  --rounds 50
```

For IoT-23:

```bash
python scripts/run_phase8_final.py ^
  --dataset iot23 ^
  --config configs/article_config.yaml ^
  --variables all ^
  --ablation-scope fixed ^
  --prepare-data ^
  --build-network ^
  --max-items 100 ^
  --rounds 50
```

---

## 10. How to get different runs

### 10.1 Change dataset

```bash
--dataset ton_iot
--dataset iot23
```

---

### 10.2 Change number of FL rounds

Fast:

```bash
--rounds 5
```

Article-style default:

```bash
--rounds 50
```

Heavier run:

```bash
--rounds 100
```

---

### 10.3 Change number of data items

Fast:

```bash
--max-items 25
```

Balanced:

```bash
--max-items 100
```

Larger:

```bash
--max-items 300
```

Larger values increase runtime and memory use.

---

### 10.4 Change node count

Single proposed-method run:

```bash
python scripts/run_proposed_method.py ^
  --dataset ton_iot ^
  --node-count 200 ^
  --storage-capacity 100 ^
  --data-generation-rate 1.0 ^
  --max-items 100 ^
  --rounds 50 ^
  --prepare-data ^
  --build-network
```

---

### 10.5 Change storage capacity

```bash
--storage-capacity 50
--storage-capacity 100
--storage-capacity 250
--storage-capacity 500
```

---

### 10.6 Change data generation rate

```bash
--data-generation-rate 0.5
--data-generation-rate 1.0
--data-generation-rate 3.0
--data-generation-rate 5.0
```

---

### 10.7 Change random seed

```bash
--seed 42
--seed 123
--seed 2026
```

Use the same seed to reproduce the same run.

---

### 10.8 Change scenario aggregation

Some scenario scripts support:

```bash
--aggregate final
--aggregate mean
--aggregate best
```

Meaning:

| Option  | Meaning                         |
| ------- | ------------------------------- |
| `final` | Use the final round result.     |
| `mean`  | Use mean value across rounds.   |
| `best`  | Use best observed round result. |

---

### 10.9 Skip figures

```bash
--no-figures
```

Use this for faster CSV-only runs.

---

### 10.10 Small debug run

```bash
python scripts/run_phase8_final.py ^
  --dataset ton_iot ^
  --synthetic-smoke ^
  --smoke ^
  --max-items 10 ^
  --rounds 2
```

Use this before long runs.

---

### 10.11 Article-style run

```bash
python scripts/run_phase8_final.py ^
  --dataset ton_iot ^
  --variables all ^
  --ablation-scope fixed ^
  --prepare-data ^
  --build-network ^
  --max-items 100 ^
  --rounds 50
```

Repeat for IoT-23:

```bash
python scripts/run_phase8_final.py ^
  --dataset iot23 ^
  --variables all ^
  --ablation-scope fixed ^
  --prepare-data ^
  --build-network ^
  --max-items 100 ^
  --rounds 50
```

---

## 11. What results should look like

The exact numeric values depend on:

- selected dataset
- number of nodes
- number of data items
- FL rounds
- random seed
- objective weights
- baseline proxy settings

The general behavior should follow these patterns.

### 11.1 Node-count scenario

As node count increases from 50 to 500:

| Metric                 | Expected trend                      |
| ---------------------- | ----------------------------------- |
| Average latency        | Increases gradually.                |
| Total energy           | Increases gradually.                |
| Communication overhead | Increases gradually.                |
| Success rate           | Slightly decreases or stays stable. |

The proposed method should remain better than both baselines in most runs.

---

### 11.2 Data-generation-rate scenario

As data rate increases from 0.5 to 5 Mbps:

| Metric                 | Expected trend                      |
| ---------------------- | ----------------------------------- |
| Average latency        | Increases.                          |
| Total energy           | Increases.                          |
| Communication overhead | Increases.                          |
| Success rate           | Slightly decreases or stays stable. |

The proposed method should grow more slowly than the baselines because it uses FL-aware placement and adaptive client selection.

---

### 11.3 Storage-capacity scenario

As storage capacity increases from 50 to 500 MB:

| Metric                 | Expected trend           |
| ---------------------- | ------------------------ |
| Average latency        | Decreases.               |
| Total energy           | Decreases.               |
| Communication overhead | Decreases.               |
| Success rate           | Increases or stays high. |

Higher capacity allows more local storage and fewer data movements.

---

### 11.4 Method comparison results

In comparison tables, the proposed method should generally show:

- lower `average_data_access_latency_ms`
- lower `total_energy_consumption_joule`
- lower `communication_overhead_kb`
- higher `data_storage_retrieval_success_rate_percent`

The article-level target trends are approximately:

| Metric                 | Expected article-level improvement direction |
| ---------------------- | -------------------------------------------- |
| Latency                | Proposed is lower.                           |
| Energy                 | Proposed is lower.                           |
| Communication overhead | Proposed is lower.                           |
| Success rate           | Proposed is higher.                          |

Exact percentages are not guaranteed unless the same data subset, assumptions, and baseline implementations are used.

---

### 11.5 Ablation results

The full proposed method should be the best or near-best variant.

Typical degradation patterns:

| Ablation                  | Expected effect                                |
| ------------------------- | ---------------------------------------------- |
| `no_federated_popularity` | Worse latency, energy, and communication.      |
| `no_node_suitability`     | Worse energy and stability.                    |
| `no_communication_term`   | Higher communication overhead.                 |
| `no_migration_penalty`    | More migration and possible overhead increase. |
| `no_trigger_control`      | More frequent reconfiguration.                 |
| `static_placement`        | Weaker adaptation under changing conditions.   |

A good ablation output should show positive degradation values for removed components.

---

## 12. Output files explained

### 12.1 Data outputs

```text
data/processed/{dataset}_processed.csv
```

Cleaned and normalized dataset.

```text
data/processed/{dataset}_records_with_nodes_items.csv
```

Records after node and item assignment.

```text
data/processed/{dataset}_node_item_demand.csv
```

Local demand table used for FL popularity estimation.

```text
data/processed/{dataset}_node_indicators.csv
```

Node-level indicators such as energy, workload, link quality, and availability.

```text
data/processed/{dataset}_data_items.csv
```

Data-item metadata used by the storage optimizer.

---

### 12.2 Network outputs

```text
outputs/results/csv/network/{dataset}_nodes.csv
```

Simulated IoT/edge/fog node table.

```text
outputs/results/csv/network/{dataset}_node_suitability.csv
```

Suitability score `q_i` for each node.

```text
outputs/results/csv/network/{dataset}_latency_ms.npy
outputs/results/csv/network/{dataset}_energy_j.npy
outputs/results/csv/network/{dataset}_communication_kb.npy
outputs/results/csv/network/{dataset}_migration_cost.npy
```

Cost matrices used by the optimizer.

---

### 12.3 Proposed-method outputs

```text
outputs/results/csv/proposed/{dataset}_phase5_round_logs.csv
```

Round-by-round simulation log.

Important columns:

| Column                                        | Meaning                                |
| --------------------------------------------- | -------------------------------------- |
| `round`                                       | Federated round number.                |
| `objective`                                   | Current storage objective value.       |
| `triggered`                                   | Whether reconfiguration was activated. |
| `accepted_migrations`                         | Number of accepted migrations.         |
| `average_data_access_latency_ms`              | Latency metric.                        |
| `total_energy_consumption_joule`              | Energy metric.                         |
| `communication_overhead_kb`                   | Communication metric.                  |
| `data_storage_retrieval_success_rate_percent` | Reliability metric.                    |

```text
outputs/results/csv/proposed/{dataset}_phase5_final_placement.csv
```

Final binary placement matrix.

```text
outputs/results/csv/proposed/{dataset}_phase5_final_popularity.csv
```

Final global popularity estimate.

```text
outputs/results/csv/proposed/{dataset}_phase5_popularity_history.csv
```

Popularity values across rounds.

---

### 12.4 Scenario outputs

```text
outputs/results/csv/article_scenarios/{dataset}_phase6_article_scenarios.csv
```

All article scenario results in one CSV.

```text
outputs/results/tables/{dataset}_phase6_article_scenarios.md
```

Markdown table for reports.

---

### 12.5 Comparison outputs

```text
outputs/results/csv/comparisons/{dataset}_phase7_method_comparison.csv
```

Proposed method and baseline results.

```text
outputs/results/csv/comparisons/{dataset}_phase7_improvement_summary.csv
```

Mean, minimum, and maximum improvement summary.

```text
outputs/results/tables/{dataset}_phase7_method_comparison.md
```

Markdown comparison table.

---

### 12.6 Ablation outputs

```text
outputs/results/csv/ablation/{dataset}_phase8_ablation.csv
```

Full ablation results.

```text
outputs/results/csv/ablation/{dataset}_phase8_ablation_degradation_summary.csv
```

How much each removed component hurts performance.

```text
outputs/results/tables/{dataset}_phase8_ablation.md
```

Markdown ablation table.

---

### 12.7 Figures

Comparison figures:

```text
outputs/figures/phase7/*.png
outputs/figures/phase7/*.pdf
```

Ablation figures:

```text
outputs/figures/phase8_ablation/*.png
outputs/figures/phase8_ablation/*.pdf
```

Each figure also has an `.md5` checksum.

---

## 13. Result sanity checks

After a run, check these items.

### 13.1 All validation flags should be true

In scenario and comparison CSV files, these columns should be `True`:

```text
check_latency_non_negative
check_energy_non_negative
check_communication_non_negative
check_success_ratio_percent_range
```

### 13.2 Metrics should be in valid ranges

| Metric                 | Valid range |
| ---------------------- | ----------- |
| Latency                | `>= 0`      |
| Energy                 | `>= 0`      |
| Communication overhead | `>= 0`      |
| Success rate           | `0 to 100`  |

### 13.3 Placement matrix should be binary

Final placement values should be only:

```text
0 or 1
```

### 13.4 Replication should be satisfied

Each item should have at least the required number of replicas.

Default:

```text
replication_level = 2
```

### 13.5 Proposed method should beat proxy baselines

In most article-style runs, proposed should have:

```text
lower latency
lower energy
lower communication overhead
higher success rate
```

Proxy baseline behavior can be replaced later with exact baseline implementations.

---

## 14. Baseline policy

The article compares the proposed method against:

1. Hierarchical Distributed Storage
2. Blockchain-Fog

The article does not provide executable source code for these baselines. This project therefore implements deterministic article-aligned proxy baselines:

```text
src/baselines/hierarchical_storage.py
src/baselines/blockchain_fog.py
```

These proxies are useful for reproducing the article-style comparison pipeline. For a stronger journal-grade reproducibility package, replace them with exact implementations from the original reference papers.

---

## 15. Privacy and security scope

This project follows the article's conservative privacy claim.

The implemented framework reduces raw-data exposure because raw data stays local and only model updates or summarized indicators are sent.

It does not provide formal cryptographic privacy by default.

Not included by default:

- secure aggregation
- differential privacy
- homomorphic encryption
- poisoning defense
- robust aggregation
- formal membership-inference protection

These can be added later as extensions.

---

## 16. Important limitations

1. Some hyperparameters are not numerically fixed in the article.
   They are placed under `assumed_reproducibility_settings`.

2. The FL model architecture is not exactly specified in the article.
   The project uses a lightweight NumPy sigmoid-linear demand model.

3. Baselines are proxy implementations.
   They are separated so they can be replaced.

4. Synthetic smoke data is only for code testing.
   Real results require real TON_IoT and IoT-23 files.

5. Exact article numbers may require tuning the same subset, seed, weights, and baseline behavior.

---

## 17. Recommended final experimental workflow

Run these steps for a clean final experiment.

### Step 1: clean old outputs

```bash
rmdir /s /q outputs
mkdir outputs
```

Linux/macOS:

```bash
rm -rf outputs
mkdir -p outputs
```

### Step 2: run tests

```bash
python scripts/check_phase8.py --config configs/article_config.yaml
pytest tests
```

### Step 3: run TON_IoT final package

```bash
python scripts/run_phase8_final.py ^
  --dataset ton_iot ^
  --variables all ^
  --ablation-scope fixed ^
  --prepare-data ^
  --build-network ^
  --max-items 100 ^
  --rounds 50 ^
  --seed 42
```

### Step 4: run IoT-23 final package

```bash
python scripts/run_phase8_final.py ^
  --dataset iot23 ^
  --variables all ^
  --ablation-scope fixed ^
  --prepare-data ^
  --build-network ^
  --max-items 100 ^
  --rounds 50 ^
  --seed 42
```

### Step 5: inspect results

Check:

```text
outputs/results/tables/
outputs/results/csv/comparisons/
outputs/results/csv/ablation/
outputs/figures/phase7/
outputs/figures/phase8_ablation/
```

### Step 6: copy outputs into the article

Use:

```text
*.md tables for article tables
*.png figures for draft editing
*.pdf figures for high-quality publication export
*.csv files for reproducibility
*.json files for summary reporting
```

---

## 18. Troubleshooting

### Problem: `ModuleNotFoundError: No module named src`

Run commands from the project root:

```bash
cd fl_iot_distributed_storage
```

Then rerun the script.

---

### Problem: `pytest` is not recognized

Install requirements:

```bash
pip install -r requirements.txt
```

Then:

```bash
pytest tests
```

---

### Problem: no raw dataset files found

Place files in:

```text
data/raw/ton_iot/
data/raw/iot23/
```

For code testing without real files, use:

```bash
--synthetic-smoke
```

---

### Problem: run is too slow

Use smaller settings:

```bash
--max-items 25 --rounds 5 --smoke
```

Then scale up:

```bash
--max-items 100 --rounds 50
```

---

### Problem: figures are not generated

Check that `matplotlib` is installed:

```bash
pip install matplotlib
```

Do not use `--no-figures` when figures are needed.

---

### Problem: success rate is outside valid range

Check the source CSV file and run:

```bash
python scripts/check_phase8.py --config configs/article_config.yaml
pytest tests
```

The validation flags should catch invalid metric values.

---

### Problem: result numbers do not match the article exactly

Check:

- dataset subset size
- random seed
- objective weights
- number of rounds
- number of data items
- baseline proxy settings
- aggregation mode

The article does not give all numeric hyperparameters. Exact reproduction requires those missing values to be fixed.

---

## 19. Reproducibility checklist

Before reporting final results, save these items:

```text
configs/article_config.yaml
outputs/results/csv/
outputs/results/json/
outputs/results/tables/
outputs/figures/
outputs/models/
outputs/checkpoints/
outputs/logs/
```

Also save:

```text
requirements.txt
environment.yml
README.md
```

The project generates `.md5` checksum files for important configs, models, checkpoints, tables, and figures.

---

## 20. Suggested wording for reporting the implementation

Use wording like this in a paper or report:

```text
The proposed method was implemented as a federated learning-aware distributed storage simulator. The simulator includes local IoT data partitioning, FedAvg-based demand estimation, node suitability scoring, multi-objective placement, trigger-based online reconfiguration, and evaluation under node density, data-rate, and storage-capacity scenarios. Since the original article does not provide executable baseline code or all numerical hyperparameters, baseline methods were reconstructed as deterministic article-aligned proxy implementations, and unspecified values were stored separately as reproducibility assumptions.
```

---

## 21. Developer notes

### Main entry points

| Task                  | Script                              |
| --------------------- | ----------------------------------- |
| Check full package    | `scripts/check_phase8.py`           |
| Prepare data          | `scripts/prepare_data.py`           |
| Build network         | `scripts/build_network_state.py`    |
| Run storage only      | `scripts/run_storage_optimizer.py`  |
| Run FL only           | `scripts/run_federated_learning.py` |
| Run proposed method   | `scripts/run_proposed_method.py`    |
| Run article scenarios | `scripts/run_article_scenarios.py`  |
| Run comparison        | `scripts/run_method_comparison.py`  |
| Run ablation          | `scripts/run_ablation.py`           |
| Run final package     | `scripts/run_phase8_final.py`       |
| Make figures          | `scripts/make_figures.py`           |

### Main source modules

| Module            | Responsibility                                                  |
| ----------------- | --------------------------------------------------------------- |
| `src/data/`       | Reads and prepares datasets.                                    |
| `src/network/`    | Builds nodes, topology, and cost matrices.                      |
| `src/storage/`    | Implements objective, constraints, and reconfiguration.         |
| `src/federated/`  | Implements local clients, server, FedAvg, and popularity.       |
| `src/simulation/` | Connects FL and storage into the full proposed method.          |
| `src/evaluation/` | Runs metrics, scenarios, comparisons, ablation, and validation. |
| `src/baselines/`  | Contains proxy baseline methods.                                |
| `src/utils/`      | Config, logging, seed, I/O, plotting helpers.                   |

---

## 22. Final note

This repository is ready for full simulation runs. The code structure is modular, so each part can be tested, replaced, or extended independently. The strongest next improvement is to run the package on the real TON_IoT and IoT-23 files, inspect the generated tables and plots, then tune the assumed reproducibility settings to match the article's reported trends as closely as possible.
