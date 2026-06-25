from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from src.data.raw_loader import load_tabular_directory


def load_iot23(raw_dir: str | Path = "data/raw/iot23", max_samples: Optional[int] = None, seed: int = 42) -> pd.DataFrame:
    """Load IoT-23 raw files from a directory.

    IoT-23 is often provided as Zeek connection logs, but CSV exports are also
    common. The shared raw loader supports both styles.
    """
    return load_tabular_directory(raw_dir=raw_dir, dataset_name="IoT-23", max_samples=max_samples, seed=seed)


__all__ = ["load_iot23"]
