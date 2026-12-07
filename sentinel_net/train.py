"""Train the two-stage Random Forest detector.

Stage 1 (binary):   BENIGN vs MALICIOUS
Stage 2 (category): which attack class a malicious flow belongs to
"""
from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

from .config import BENIGN, BUNDLE_PATH, LABEL_COL, MIN_CLASS_ROWS, RANDOM_STATE
from .data_loader import clean_dataframe, get_feature_columns
from .predict import SentinelDetector
from .preprocess import make_matrix


def _rf(n_estimators: int, max_depth, seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth, n_jobs=-1,
        class_weight="balanced_subsample", random_state=seed,
    )


def train_models(
    df: pd.DataFrame,
    n_estimators: int = 150,
    max_depth: int | None = None,
    test_size: float = 0.25,
    seed: int = RANDOM_STATE,
    save_path: Path | str | None = BUNDLE_PATH,
) -> dict:
    """Train on a labeled DataFrame, evaluate on a hold-out split and save a bundle."""
    df = clean_dataframe(df)
    if LABEL_COL not in df.columns:
        raise ValueError(f"Training data needs a '{LABEL_COL}' column.")
    df = df.dropna(subset=[LABEL_COL]).reset_index(drop=True)

    counts = df[LABEL_COL].value_counts()
    rare = counts[counts < MIN_CLASS_ROWS].index.tolist()
    if rare:
        warnings.warn(f"Dropping classes with < {MIN_CLASS_ROWS} rows: {rare}")
        df = df[~df[LABEL_COL].isin(rare)].reset_index(drop=True)
    if BENIGN not in set(df[LABEL_COL]) or (df[LABEL_COL] != BENIGN).sum() == 0:
        raise ValueError("Training data must contain both BENIGN and at least one attack class.")

    features = get_feature_columns(df)
    medians = df[features].median().fillna(0.0)
    X = make_matrix(df, features, medians)
    features = [c for c in features if X[c].nunique() > 1]  # drop constant columns
    X, medians = X[features], medians[features]

    y = df[LABEL_COL].to_numpy()
    y_bin = (y != BENIGN).astype(int)
    X_tr, X_te, y_tr, y_te, yb_tr, yb_te = train_test_split(
        X, y, y_bin, test_size=test_size, stratify=y, random_state=seed)

    # ---- Stage 1: benign vs malicious
    bin_model = _rf(n_estimators, max_depth, seed).fit(X_tr, yb_tr)
    prob = bin_model.predict_proba(X_te)[:, 1]
    pred = (prob >= 0.5).astype(int)
    binary_metrics = {
        "accuracy": accuracy_score(yb_te, pred),
        "precision": precision_score(yb_te, pred, zero_division=0),
        "recall": recall_score(yb_te, pred, zero_division=0),
        "f1": f1_score(yb_te, pred, zero_division=0),
        "roc_auc": roc_auc_score(yb_te, prob),
        "confusion_matrix": confusion_matrix(yb_te, pred, labels=[0, 1]).tolist(),
    }

    # ---- Stage 2: attack category (trained on malicious rows only)
    mal_tr = y_tr != BENIGN
    attack_classes = sorted(set(y_tr[mal_tr]))
    attack_model, single_attack = None, None
    if len(attack_classes) > 1:
        attack_model = _rf(n_estimators, max_depth, seed).fit(X_tr[mal_tr], y_tr[mal_tr])
    else:
        single_attack = attack_classes[0]

    bundle = {
        "binary_model": bin_model, "attack_model": attack_model, "single_attack": single_attack,
        "features": features, "medians": medians,
        "benign_medians": X_tr[y_tr == BENIGN].median(),
        "metrics": {},
    }
    det = SentinelDetector(bundle)

    # ---- End-to-end evaluation of the full pipeline on the hold-out set
    out = det.predict_matrix(X_te)
    final = out["attack_type"].to_numpy()
    labels = sorted(set(y_te) | set(final), key=lambda s: (s != BENIGN, s))
    mal_te = y_te != BENIGN
    attack_only_acc = float((final[mal_te] == y_te[mal_te]).mean()) if mal_te.any() else None

    bundle["metrics"] = {
        "n_rows": int(len(df)), "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
        "n_features": len(features), "n_estimators": n_estimators,
        "class_counts": {k: int(v) for k, v in df[LABEL_COL].value_counts().items()},
        "binary": {k: (float(v) if not isinstance(v, list) else v) for k, v in binary_metrics.items()},
        "multiclass": {
            "accuracy": float(accuracy_score(y_te, final)),
            "attack_category_accuracy": attack_only_acc,
            "labels": labels,
            "confusion_matrix": confusion_matrix(y_te, final, labels=labels).tolist(),
            "report": classification_report(y_te, final, labels=labels, output_dict=True, zero_division=0),
        },
        "feature_importance": dict(sorted(
            zip(features, map(float, bin_model.feature_importances_)), key=lambda kv: -kv[1])),
    }

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, save_path, compress=3)
    return bundle
