from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable, List, Optional

import pandas as pd

SUPPORTED_SUFFIXES = (
    ".csv",
    ".csv.gz",
    ".tsv",
    ".tsv.gz",
    ".json",
    ".jsonl",
    ".ndjson",
    ".log",
    ".log.labeled",
    ".txt",
)


class DataLoadError(RuntimeError):
    """Raised when no usable raw dataset files can be loaded."""


def discover_tabular_files(raw_dir: str | Path, suffixes: Iterable[str] = SUPPORTED_SUFFIXES) -> List[Path]:
    """Return supported raw files from a dataset directory, recursively.

    The article uses TON_IoT and IoT-23. Their released files may appear as CSV,
    JSON/JSONL, TSV, or Zeek-style connection logs. This function intentionally
    accepts several tabular forms and lets the reader decide the exact parser.
    """
    root = Path(raw_dir)
    if not root.exists():
        return []
    suffixes = tuple(s.lower() for s in suffixes)
    files: List[Path] = []
    for path in root.rglob("*"):
        if path.is_file() and path.name.lower().endswith(suffixes):
            if path.name.startswith("."):
                continue
            files.append(path)
    return sorted(files)


def read_any_table(path: str | Path, max_rows: Optional[int] = None) -> pd.DataFrame:
    """Read one supported raw tabular file into a DataFrame.

    IoT-23 often uses Zeek log files with a '#fields' metadata line. TON_IoT is
    commonly distributed as CSV files. This reader supports both patterns.
    """
    p = Path(path)
    name = p.name.lower()

    if name.endswith((".csv", ".csv.gz")):
        return pd.read_csv(p, nrows=max_rows, low_memory=False)

    if name.endswith((".tsv", ".tsv.gz")):
        return pd.read_csv(p, sep="\t", nrows=max_rows, low_memory=False)

    if name.endswith((".jsonl", ".ndjson")):
        return pd.read_json(p, lines=True, nrows=max_rows)

    if name.endswith(".json"):
        try:
            return pd.read_json(p, lines=True, nrows=max_rows)
        except ValueError:
            return pd.read_json(p)

    if name.endswith((".log", ".log.labeled", ".txt")):
        return read_zeek_or_delimited_log(p, max_rows=max_rows)

    raise DataLoadError(f"Unsupported raw file type: {p}")


def read_zeek_or_delimited_log(path: Path, max_rows: Optional[int] = None) -> pd.DataFrame:
    """Read Zeek-style logs or generic whitespace/tab-delimited logs.

    IoT-23 connection logs can contain lines such as:
    #fields ts uid id.orig_h id.orig_p id.resp_h ... label detailed-label
    The data records below that header are tab-separated. If the header is absent,
    a generic delimiter parser is used as a fallback.
    """
    field_names = None
    data_rows = []

    with path.open("r", encoding="utf-8", errors="ignore", newline="") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            if line.startswith("#fields"):
                field_names = line.split("\t")[1:]
                continue
            if line.startswith("#"):
                continue
            if field_names is not None:
                data_rows.append(line.split("\t"))
                if max_rows is not None and len(data_rows) >= max_rows:
                    break

    if field_names is not None and data_rows:
        width = len(field_names)
        normalized_rows = [row[:width] + [None] * max(0, width - len(row)) for row in data_rows]
        return pd.DataFrame(normalized_rows, columns=field_names)

    # Generic fallback for whitespace, comma, or tab separated text.
    try:
        return pd.read_csv(path, sep=None, engine="python", nrows=max_rows, low_memory=False)
    except Exception as exc:
        try:
            return pd.read_csv(
                path,
                sep=r"\s+|\t|,",
                engine="python",
                quoting=csv.QUOTE_NONE,
                nrows=max_rows,
                low_memory=False,
            )
        except Exception as exc2:
            raise DataLoadError(f"Could not parse log file {path}: {exc2}") from exc


def load_tabular_directory(
    raw_dir: str | Path,
    dataset_name: str,
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Load and concatenate all supported raw files from a dataset directory."""
    files = discover_tabular_files(raw_dir)
    if not files:
        raise DataLoadError(
            f"No supported raw files found for {dataset_name} in {raw_dir}. "
            "Place CSV/JSON/Zeek log files there, or run the prepare script with --synthetic-smoke."
        )

    frames: List[pd.DataFrame] = []
    remaining = max_samples
    for file_path in files:
        nrows = remaining if remaining is not None else None
        try:
            frame = read_any_table(file_path, max_rows=nrows)
        except Exception as exc:
            raise DataLoadError(f"Failed to load {file_path}: {exc}") from exc
        if frame.empty:
            continue
        frame["source_file"] = str(file_path)
        frames.append(frame)
        if remaining is not None:
            remaining -= len(frame)
            if remaining <= 0:
                break

    if not frames:
        raise DataLoadError(f"Raw files were found for {dataset_name}, but all parsed DataFrames were empty.")

    data = pd.concat(frames, axis=0, ignore_index=True, sort=False)
    if max_samples is not None and len(data) > max_samples:
        data = data.sample(n=max_samples, random_state=seed).reset_index(drop=True)
    return data
