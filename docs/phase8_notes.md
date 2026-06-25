# Phase 8 Notes — Final Validation and Ablation Study

Phase 8 adds the final research-validation layer on top of the Phase 7 comparison pipeline.

## Added capabilities

1. Ablation study for the proposed method.
2. Component-level variants:
   - Full proposed method.
   - Without federated popularity estimation.
   - Without node suitability score.
   - Without communication term.
   - Without migration penalty.
   - Without trigger control.
   - Static placement without online reconfiguration.
3. Degradation analysis against the full proposed method.
4. Ablation CSV, Markdown, JSON, PNG, and PDF outputs.
5. Final validation report for generated metric tables.

## Why these ablations matter

The article's proposed method has several coupled components: federated demand prediction, node suitability estimation, multi-objective placement, migration-aware online updates, and trigger-based reconfiguration. The ablation module isolates these components so the final simulation can show which part contributes most to latency, energy, communication overhead, and storage/retrieval success rate.

## Important reproducibility note

The article defines the mathematical structure and evaluation variables, but it does not numerically fix every hyperparameter. Phase 8 keeps all assumptions in the YAML configuration and writes variant-specific config files for every ablation run.
