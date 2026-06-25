# Phase 1 notes

Phase 1 adds the data engineering layer required before the storage and federated-learning modules.

Implemented components:

- TON_IoT loader
- IoT-23 loader
- generic CSV/JSON/TSV/Zeek-log reader
- preprocessing and feature construction
- article-style 80/20 train/test split
- node partitioning for IoT/fog/edge nodes
- data item construction for flow groups or sensor streams
- local demand estimate `p_hat_ij`
- node-level indicators used later for suitability score `q_i`

The generated smoke-test dataset is only for checking code execution. Final article results must use the real TON_IoT and IoT-23 raw files.
