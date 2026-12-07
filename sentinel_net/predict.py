"""Inference: flag malicious flows and categorise the attack type."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import (BENIGN, BUNDLE_PATH, DEFAULT_ATTACK_SEVERITY, LABEL_COL, META_RENAME,
                     PROTOCOL_NAMES, SEVERITY)
from .data_loader import clean_dataframe
from .preprocess import make_matrix

RESULT_META = ["flow_id", "src_ip", "src_port", "dst_ip", "dst_port", "protocol", "timestamp"]


def severity_for(attack: str) -> str:
    return SEVERITY.get(attack, DEFAULT_ATTACK_SEVERITY if attack != BENIGN else "None")


def _protocol_name(v) -> str | float:
    if pd.isna(v):
        return np.nan
    try:
        return PROTOCOL_NAMES.get(int(float(v)), f"IP-{int(float(v))}")
    except (TypeError, ValueError):
        return str(v)


class SentinelDetector:
    """Two-stage detector wrapping the trained model bundle."""

    def __init__(self, bundle: dict):
        self.bundle = bundle
        self.binary_model = bundle["binary_model"]
        self.attack_model = bundle.get("attack_model")
        self.single_attack = bundle.get("single_attack")
        self.features: list[str] = bundle["features"]
        self.medians: pd.Series = bundle["medians"]
        self.benign_medians: pd.Series = bundle["benign_medians"]
        self.metrics: dict = bundle.get("metrics", {})
        self._explainer = None  # lazily created SHAP explainer

    @classmethod
    def load(cls, path: Path | str = BUNDLE_PATH) -> "SentinelDetector":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"No trained model at {path}. Run scripts/train_model.py first.")
        return cls(joblib.load(path))

    def matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        return make_matrix(clean_dataframe(df), self.features, self.medians)

    def predict_matrix(self, X: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
        prob = self.binary_model.predict_proba(X)[:, 1]
        is_mal = prob >= threshold
        attack = np.full(len(X), BENIGN, dtype=object)
        conf = 1.0 - prob
        if is_mal.any():
            if self.attack_model is not None:
                p = self.attack_model.predict_proba(X[is_mal])
                attack[is_mal] = self.attack_model.classes_[p.argmax(axis=1)]
                conf[is_mal] = p.max(axis=1)
            else:
                attack[is_mal] = self.single_attack
                conf[is_mal] = prob[is_mal]
        return pd.DataFrame({
            "malicious_prob": prob, "is_malicious": is_mal, "attack_type": attack,
            "attack_confidence": conf,
            "severity": [severity_for(a) for a in attack],
        }, index=X.index)

    def predict(self, df: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
        """Return one row per flow: metadata + prediction (aligned to ``df`` positions)."""
        df = clean_dataframe(df).reset_index(drop=True)
        X = make_matrix(df, self.features, self.medians)
        pred = self.predict_matrix(X, threshold)
        meta = pd.DataFrame(index=df.index)
        for raw, name in META_RENAME.items():
            meta[name] = df[raw] if raw in df.columns else np.nan
        meta["protocol"] = meta["protocol"].map(_protocol_name)
        meta["timestamp"] = pd.to_datetime(meta["timestamp"], errors="coerce")
        meta["true_label"] = df[LABEL_COL] if LABEL_COL in df.columns else np.nan
        return pd.concat([meta[RESULT_META + ["true_label"]], pred], axis=1)
