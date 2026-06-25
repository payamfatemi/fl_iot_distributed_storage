from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

LABEL_CANDIDATES = (
    "label",
    "type",
    "attack",
    "category",
    "class",
    "detailed_label",
    "detailed-label",
)

TIME_HINTS = ("time", "timestamp", "ts", "date")
BYTE_HINTS = ("byte", "bytes", "size", "packet", "pkt")
DURATION_HINTS = ("duration", "dur", "elapsed")


@dataclass
class PreprocessResult:
    dataframe: pd.DataFrame
    feature_columns: List[str]
    label_column: Optional[str]
    metadata: Dict[str, object]


def clean_column_name(name: object) -> str:
    text = str(name).strip().replace(" ", "_").replace("-", "_").replace(".", "_")
    text = "".join(ch.lower() if ch.isalnum() or ch == "_" else "_" for ch in text)
    while "__" in text:
        text = text.replace("__", "_")
    return text.strip("_") or "unnamed"


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    seen: Dict[str, int] = {}
    columns: List[str] = []
    for col in out.columns:
        base = clean_column_name(col)
        count = seen.get(base, 0)
        seen[base] = count + 1
        columns.append(base if count == 0 else f"{base}_{count}")
    out.columns = columns
    return out


def infer_label_column(columns: Iterable[str]) -> Optional[str]:
    lowered = list(columns)
    for candidate in LABEL_CANDIDATES:
        c = clean_column_name(candidate)
        if c in lowered:
            return c
    return None


def _safe_to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.replace({"-": np.nan, "(empty)": np.nan, "null": np.nan, "None": np.nan}), errors="coerce")


def _maybe_parse_time(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().mean() > 0.80:
        # Unix timestamps or already numeric time values.
        return numeric.astype(float)
    parsed = pd.to_datetime(series, errors="coerce", utc=True)
    if parsed.notna().mean() < 0.50:
        return pd.Series(np.nan, index=series.index, dtype="float64")
    return parsed.view("int64") / 1_000_000_000


def add_engineered_raw_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add raw data size and duration estimates before normalization.

    These columns help later phases estimate communication and generation-rate
    terms when exact dataset-specific fields differ between releases.
    """
    out = df.copy()
    numeric_candidates = {col: _safe_to_numeric(out[col]) for col in out.columns}

    byte_cols = [col for col in out.columns if any(h in col for h in BYTE_HINTS)]
    if byte_cols:
        values = []
        for col in byte_cols:
            s = numeric_candidates[col].clip(lower=0)
            if s.notna().any():
                values.append(s.fillna(0))
        if values:
            out["raw_data_size_bytes"] = np.vstack([v.to_numpy(dtype=float) for v in values]).sum(axis=0)

    if "raw_data_size_bytes" not in out.columns:
        out["raw_data_size_bytes"] = 1024.0

    duration_cols = [col for col in out.columns if any(h in col for h in DURATION_HINTS)]
    if duration_cols:
        duration = numeric_candidates[duration_cols[0]].clip(lower=0)
        out["raw_duration_seconds"] = duration.fillna(duration.median() if duration.notna().any() else 1.0)
    else:
        out["raw_duration_seconds"] = 1.0

    time_cols = [col for col in out.columns if any(h == col or h in col for h in TIME_HINTS)]
    for col in time_cols[:3]:
        parsed = _maybe_parse_time(out[col])
        if parsed.notna().mean() > 0.30:
            out[f"{col}_unix"] = parsed

    return out


def preprocess_dataframe(
    df: pd.DataFrame,
    dataset_name: str,
    max_missing_ratio: float = 0.95,
    normalize: bool = True,
) -> PreprocessResult:
    """Clean a raw IoT table and create model-ready feature columns.

    The original columns are preserved where practical. Numeric feature columns
    receive normalized copies named 'norm_*'. Categorical columns receive encoded
    copies named 'enc_*'. Later phases can use those feature columns for local FL
    demand prediction.
    """
    if df.empty:
        raise ValueError("Cannot preprocess an empty DataFrame.")

    out = clean_column_names(df)
    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.dropna(axis=1, how="all")

    missing_ratio = out.isna().mean()
    keep_cols = [col for col in out.columns if missing_ratio[col] <= max_missing_ratio]
    out = out[keep_cols].copy()
    out = add_engineered_raw_columns(out)

    if "record_id" not in out.columns:
        out.insert(0, "record_id", np.arange(len(out), dtype=np.int64))

    label_column = infer_label_column(out.columns)
    feature_columns: List[str] = []

    # Try numeric conversion for object columns that are mostly numeric.
    for col in list(out.columns):
        if col == label_column or col == "source_file":
            continue
        if out[col].dtype == object:
            converted = _safe_to_numeric(out[col])
            if converted.notna().mean() >= 0.80:
                out[col] = converted

    numeric_cols = [col for col in out.select_dtypes(include=[np.number, "bool"]).columns if col not in {"record_id"}]
    for col in numeric_cols:
        values = pd.to_numeric(out[col], errors="coerce")
        median = values.median() if values.notna().any() else 0.0
        values = values.fillna(median).astype(float)
        out[col] = values
        if normalize:
            min_v = float(values.min())
            max_v = float(values.max())
            norm_col = f"norm_{col}"
            if max_v > min_v:
                out[norm_col] = (values - min_v) / (max_v - min_v)
            else:
                out[norm_col] = 0.0
            feature_columns.append(norm_col)
        else:
            feature_columns.append(col)

    categorical_cols = [
        col
        for col in out.columns
        if col not in {label_column, "source_file"}
        and col != "record_id"
        and not pd.api.types.is_numeric_dtype(out[col])
    ]
    # Encode only moderately sized categorical columns to avoid exploding huge IDs.
    for col in categorical_cols:
        filled = out[col].astype("string").fillna("unknown")
        unique_count = filled.nunique(dropna=False)
        if unique_count <= max(1000, int(0.20 * len(out))):
            enc_col = f"enc_{col}"
            out[enc_col] = pd.factorize(filled, sort=True)[0].astype(float)
            if out[enc_col].max() > 0:
                out[enc_col] = out[enc_col] / out[enc_col].max()
            feature_columns.append(enc_col)

    metadata: Dict[str, object] = {
        "dataset_name": dataset_name,
        "rows": int(len(out)),
        "columns": int(out.shape[1]),
        "label_column": label_column,
        "feature_count": len(feature_columns),
        "feature_columns": feature_columns,
    }
    return PreprocessResult(dataframe=out, feature_columns=feature_columns, label_column=label_column, metadata=metadata)


def split_train_test(
    df: pd.DataFrame,
    train_ratio: float = 0.80,
    seed: int = 42,
    stratify_column: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return shuffled train/test DataFrames using the article's 80/20 policy."""
    if not 0.0 < train_ratio < 1.0:
        raise ValueError(f"train_ratio must be between 0 and 1, got {train_ratio}")
    stratify = None
    if stratify_column and stratify_column in df.columns and df[stratify_column].nunique() > 1:
        counts = df[stratify_column].value_counts()
        if counts.min() >= 2:
            stratify = df[stratify_column]
    train_df, test_df = train_test_split(
        df,
        train_size=train_ratio,
        random_state=seed,
        shuffle=True,
        stratify=stratify,
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def save_phase1_tables(
    processed: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    dataset_name: str,
    processed_dir: str | Path,
    splits_dir: str | Path,
) -> Dict[str, str]:
    processed_dir = Path(processed_dir)
    splits_dir = Path(splits_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)
    safe = clean_column_name(dataset_name)
    paths = {
        "processed": str(processed_dir / f"{safe}_processed.csv"),
        "train": str(splits_dir / f"{safe}_train.csv"),
        "test": str(splits_dir / f"{safe}_test.csv"),
    }
    processed.to_csv(paths["processed"], index=False)
    train_df.to_csv(paths["train"], index=False)
    test_df.to_csv(paths["test"], index=False)
    return paths
