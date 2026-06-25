# Phase 7 Notes — Baselines, Method Comparison, and Figures

Phase 7 adds article-style method comparison against two reference approaches:

1. Hierarchical Distributed Storage
2. Blockchain-Fog

The paper names these comparison methods and reports trends, but it does not provide executable baseline source code. For reproducible simulation, Phase 7 implements deterministic proxy baselines calibrated to the article's reported behavior:

- the proposed method keeps lower latency, energy, and communication overhead;
- Hierarchical Distributed Storage is less adaptive because it does not use FL-driven demand estimation;
- Blockchain-Fog has extra ledger, verification, and metadata overhead;
- success ratio is slightly lower for both baselines under high network pressure.

These proxy modules are isolated under `src/baselines/` so they can be replaced later with exact baseline implementations from the reference papers.

## Added modules

```text
src/baselines/
├── hierarchical_storage.py
└── blockchain_fog.py

src/evaluation/
└── compare_methods.py

src/utils/
└── plotting.py

scripts/
├── run_method_comparison.py
├── make_figures.py
└── check_phase7.py
```

## Outputs

```text
outputs/results/csv/comparisons/{dataset}_phase7_method_comparison.csv
outputs/results/csv/comparisons/{dataset}_phase7_improvement_summary.csv
outputs/results/tables/{dataset}_phase7_method_comparison.md
outputs/figures/phase7/*.png
outputs/figures/phase7/*.pdf
outputs/results/json/{dataset}_phase7_method_comparison_summary.json
```

Every CSV, table, model, and figure output receives an `.md5` checksum when created by Phase 7.
