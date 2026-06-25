# Dataset Preparation

This repository does not redistribute raw TON_IoT or IoT-23 datasets unless permitted by their original licenses.

Place the raw datasets in the following directories:

```text
data/raw/ton_iot/
data/raw/iot23/
```

Then run:

```bash
python scripts/run_phase1_data.py --config configs/article_config.yaml
```

Processed files will be generated under:

```text
data/processed/
data/splits/
```

Small processed or synthetic files may be included only for smoke testing and reproducibility validation.
