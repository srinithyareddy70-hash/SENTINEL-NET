"""Ingest labeled CIC-IDS2017-style CSV flow files."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import BENIGN, LABEL_COL, META_COLS


def normalize_label(label) -> str:
    """Clean CIC-IDS2017 labels (stray whitespace, broken '–' characters, casing)."""
    s = str(label).strip()
    s = re.sub(r"\s*[^\x20-\x7e]+\s*", " - ", s)  # "Web Attack � XSS" -> "Web Attack - XSS"
    s = re.sub(r"\s+", " ", s).strip()
    return BENIGN if s.upper() == BENIGN else s


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Strip column names, normalise labels, coerce features to numeric, remove inf."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    if LABEL_COL in df.columns:
        df[LABEL_COL] = df[LABEL_COL].map(normalize_label)
    feature_like = [c for c in df.columns if c not in META_COLS and c != LABEL_COL]
    for c in feature_like:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df[feature_like] = df[feature_like].replace([np.inf, -np.inf], np.nan)
    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Numeric columns usable as ML features (everything but metadata and label)."""
    return [
        c for c in df.columns
        if c not in META_COLS and c != LABEL_COL and pd.api.types.is_numeric_dtype(df[c])
    ]


def _cap_per_class(chunk: pd.DataFrame, counts: dict, max_per_class: int, seed: int) -> pd.DataFrame:
    parts = []
    for label, g in chunk.groupby(LABEL_COL, sort=False):
        room = max_per_class - counts.get(label, 0)
        if room <= 0:
            continue
        take = g if len(g) <= room else g.sample(room, random_state=seed)
        counts[label] = counts.get(label, 0) + len(take)
        parts.append(take)
    return pd.concat(parts) if parts else chunk.iloc[0:0]


def load_csvs(
    sources: Iterable,
    max_per_class: int | None = None,
    nrows: int | None = None,
    chunksize: int = 200_000,
    seed: int = 42,
) -> pd.DataFrame:
    """Load one or more CSVs (paths or file-like objects) into one clean DataFrame.

    ``max_per_class`` caps rows per label while streaming, so the full 2.8M-row
    CIC-IDS2017 set can be loaded on a laptop.
    """
    counts: dict[str, int] = {}
    frames = []
    for src in sources:
        reader = pd.read_csv(
            src, chunksize=chunksize, nrows=nrows, low_memory=False,
            encoding_errors="replace", skipinitialspace=True,
        )
        for chunk in reader:
            chunk = clean_dataframe(chunk)
            if max_per_class and LABEL_COL in chunk.columns:
                chunk = _cap_per_class(chunk, counts, max_per_class, seed)
            if len(chunk):
                frames.append(chunk)
    if not frames:
        raise ValueError("No rows could be loaded from the provided source(s).")
    return pd.concat(frames, ignore_index=True)


def load_dataset(path, **kwargs) -> pd.DataFrame:
    """Load a CSV file, or every *.csv inside a directory."""
    if hasattr(path, "read"):  # uploaded file object
        return load_csvs([path], **kwargs)
    p = Path(path)
    if p.is_dir():
        files = sorted(p.glob("*.csv"))
        if not files:
            raise FileNotFoundError(f"No CSV files found in {p}")
        return load_csvs(files, **kwargs)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")
    return load_csvs([p], **kwargs)
