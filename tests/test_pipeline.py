import numpy as np
import pandas as pd
import pytest

from sentinel_net.config import BENIGN
from sentinel_net.data_loader import load_dataset, normalize_label
from sentinel_net.database import delete_run, list_runs, load_run, save_run
from sentinel_net.explain import explain_flow
from sentinel_net.predict import SentinelDetector
from sentinel_net.report import build_report
from sentinel_net.synthetic import generate_sample
from sentinel_net.train import train_models


@pytest.fixture(scope="module")
def sample_csv(tmp_path_factory):
    p = tmp_path_factory.mktemp("d") / "flows.csv"
    generate_sample(2500, seed=1).to_csv(p, index=False)
    return p


@pytest.fixture(scope="module")
def bundle(sample_csv, tmp_path_factory):
    df = load_dataset(sample_csv)
    return train_models(df, n_estimators=40, save_path=tmp_path_factory.mktemp("m") / "b.joblib")


def test_label_normalization():
    assert normalize_label("Web Attack \ufffd Brute Force") == "Web Attack - Brute Force"
    assert normalize_label(" benign ") == BENIGN


def test_loader_handles_inf_and_caps(sample_csv, tmp_path):
    df = pd.read_csv(sample_csv)
    df.loc[0, "Flow Bytes/s"] = np.inf
    df.columns = [f" {c}" for c in df.columns]  # CIC files have leading spaces
    p = tmp_path / "x.csv"
    df.to_csv(p, index=False)
    out = load_dataset(p, max_per_class=50)
    assert out["Label"].value_counts().max() <= 50
    assert np.isfinite(out["Flow Bytes/s"].dropna()).all()


def test_model_quality(bundle):
    assert bundle["metrics"]["binary"]["f1"] > 0.9
    assert bundle["metrics"]["multiclass"]["accuracy"] > 0.9


def test_predict_and_explain(bundle, sample_csv, tmp_path):
    det = SentinelDetector(bundle)
    raw = load_dataset(sample_csv)
    res = det.predict(raw)
    assert len(res) == len(raw)
    assert {"attack_type", "malicious_prob", "severity", "src_ip", "dst_port"} <= set(res.columns)
    assert res["is_malicious"].sum() > 0
    X = det.matrix(raw)
    pos = int(res["malicious_prob"].idxmax())
    for method in ("occlusion", "auto"):
        exp = explain_flow(det, X, pos, top_k=5, method=method)
        assert len(exp) == 5 and exp.attrs["method"] in ("shap", "occlusion")
        assert exp["contribution"].abs().iloc[0] > 0


def test_missing_columns_are_tolerated(bundle):
    det = SentinelDetector(bundle)
    res = det.predict(pd.DataFrame({"Destination Port": [80, 22], "Flow Duration": [10, 20]}))
    assert len(res) == 2


def test_database_and_report(bundle, sample_csv, tmp_path):
    det = SentinelDetector(bundle)
    res = det.predict(load_dataset(sample_csv))
    db = tmp_path / "t.db"
    rid = save_run(res, "test", 0.5, db_path=db)
    assert int(list_runs(db).loc[0, "n_flows"]) == len(res)
    back = load_run(rid, db_path=db)
    assert len(back) == len(res) and back["is_malicious"].sum() == res["is_malicious"].sum()
    md = build_report(res, "test", 0.5, det.metrics)
    assert "Executive summary" in md and "Recommended actions" in md
    delete_run(rid, db_path=db)
    assert list_runs(db).empty
