"""Turn raw flow rows into a model-ready numeric matrix."""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_matrix(df: pd.DataFrame, features: list[str], medians: pd.Series) -> pd.DataFrame:
    """Align ``df`` to the training feature list; fill gaps with training medians."""
    X = df.reindex(columns=features).apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(medians.reindex(features)).fillna(0.0)
    return X.astype(float)
