from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from src.data.raw_loader import load_tabular_directory


def load_ton_iot(raw_dir: str | Path = "data/raw/ton_iot", max_samples: Optional[int] = None, seed: int = 42) -> pd.DataFrame:
    """Load TON_IoT raw files from a directory.

    The article uses TON_IoT for network behavior modeling, latency, and energy
    analysis. This loader accepts common TON_IoT tabular releases such as CSV and
    JSON files.
    """
    return load_tabular_directory(raw_dir=raw_dir, dataset_name="TON_IoT", max_samples=max_samples, seed=seed)


__all__ = ["load_ton_iot"]
