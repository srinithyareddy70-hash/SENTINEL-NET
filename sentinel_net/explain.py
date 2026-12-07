"""Explainable predictions: which features pushed a flow toward 'malicious'?

Uses SHAP's TreeExplainer when the optional `shap` package is installed and
falls back to a model-agnostic occlusion method (replace one feature by its
benign median and measure the drop in malicious probability).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .predict import SentinelDetector


def _shap_values(det: SentinelDetector, x: pd.Series) -> np.ndarray:
    import shap  # optional dependency

    if det._explainer is None:
        det._explainer = shap.TreeExplainer(det.binary_model)
    sv = det._explainer.shap_values(x.to_frame().T.to_numpy(), check_additivity=False)
    if isinstance(sv, list):          # older SHAP: list of per-class arrays
        return np.asarray(sv[1])[0]
    sv = np.asarray(sv)
    return sv[0, :, 1] if sv.ndim == 3 else sv[0]  # newer SHAP: (n, features, classes)


def _occlusion_values(det: SentinelDetector, x: pd.Series) -> np.ndarray:
    base = x.to_numpy(dtype=float)
    n = len(base)
    M = np.tile(base, (n, 1))
    np.fill_diagonal(M, det.benign_medians.reindex(det.features).to_numpy(dtype=float))
    p0 = det.binary_model.predict_proba(pd.DataFrame([base], columns=det.features))[0, 1]
    p = det.binary_model.predict_proba(pd.DataFrame(M, columns=det.features))[:, 1]
    return p0 - p


def explain_flow(det: SentinelDetector, X: pd.DataFrame, position: int,
                 top_k: int = 10, method: str = "auto") -> pd.DataFrame:
    """Explain one flow (row ``position`` of the feature matrix ``X``).

    Positive ``contribution`` pushes toward MALICIOUS, negative toward BENIGN.
    The method used is stored in ``result.attrs['method']``.
    """
    x = X.iloc[position]
    used, values = "occlusion", None
    if method in ("auto", "shap"):
        try:
            values, used = _shap_values(det, x), "shap"
        except Exception:
            if method == "shap":
                raise
    if values is None:
        values = _occlusion_values(det, x)
    out = pd.DataFrame({
        "feature": det.features,
        "value": x.to_numpy(dtype=float),
        "benign_median": det.benign_medians.reindex(det.features).to_numpy(dtype=float),
        "contribution": values,
    })
    out = out.reindex(out["contribution"].abs().sort_values(ascending=False).index).head(top_k)
    out = out.reset_index(drop=True)
    out.attrs["method"] = used
    return out
