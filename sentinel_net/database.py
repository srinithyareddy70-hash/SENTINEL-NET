"""SQLite persistence for analysis runs and per-flow predictions."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd

from .config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS analysis_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    source TEXT,
    threshold REAL,
    n_flows INTEGER,
    n_malicious INTEGER
);
CREATE TABLE IF NOT EXISTS flow_predictions (
    run_id INTEGER NOT NULL REFERENCES analysis_runs(id) ON DELETE CASCADE,
    flow_index INTEGER,
    flow_id TEXT, src_ip TEXT, src_port REAL, dst_ip TEXT, dst_port REAL,
    protocol TEXT, timestamp TEXT, true_label TEXT,
    malicious_prob REAL, is_malicious INTEGER,
    attack_type TEXT, attack_confidence REAL, severity TEXT
);
CREATE INDEX IF NOT EXISTS idx_fp_run ON flow_predictions(run_id);
CREATE INDEX IF NOT EXISTS idx_fp_run_mal ON flow_predictions(run_id, is_malicious);
"""

FLOW_COLUMNS = [
    "flow_id", "src_ip", "src_port", "dst_ip", "dst_port", "protocol", "timestamp",
    "true_label", "malicious_prob", "is_malicious", "attack_type", "attack_confidence", "severity",
]


@contextmanager
def connect(db_path: Path | str = DB_PATH):
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        conn.executescript(SCHEMA)
        yield conn
        conn.commit()
    finally:
        conn.close()


def save_run(results: pd.DataFrame, source: str = "", threshold: float = 0.5,
             db_path: Path | str = DB_PATH) -> int:
    """Persist an analysis run and all of its flow predictions; returns the run id."""
    with connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO analysis_runs (created_at, source, threshold, n_flows, n_malicious) VALUES (?,?,?,?,?)",
            (datetime.now().isoformat(timespec="seconds"), source, float(threshold),
             int(len(results)), int(results["is_malicious"].sum())),
        )
        run_id = cur.lastrowid
        out = results.reindex(columns=FLOW_COLUMNS).copy()
        out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce").dt.strftime("%Y-%m-%d %H:%M:%S")
        out["is_malicious"] = out["is_malicious"].astype(int)
        out.insert(0, "flow_index", range(len(out)))
        out.insert(0, "run_id", run_id)
        out = out.astype(object).where(out.notna(), None)
        out.to_sql("flow_predictions", conn, if_exists="append", index=False, chunksize=5000)
    return run_id


def list_runs(db_path: Path | str = DB_PATH) -> pd.DataFrame:
    with connect(db_path) as conn:
        return pd.read_sql_query("SELECT * FROM analysis_runs ORDER BY id DESC", conn)


def load_run(run_id: int, only_malicious: bool = False, db_path: Path | str = DB_PATH) -> pd.DataFrame:
    sql = "SELECT * FROM flow_predictions WHERE run_id = ?"
    if only_malicious:
        sql += " AND is_malicious = 1"
    sql += " ORDER BY flow_index"
    with connect(db_path) as conn:
        df = pd.read_sql_query(sql, conn, params=(int(run_id),))
    df["is_malicious"] = df["is_malicious"].astype(bool)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    return df


def delete_run(run_id: int, db_path: Path | str = DB_PATH) -> None:
    with connect(db_path) as conn:
        conn.execute("DELETE FROM analysis_runs WHERE id = ?", (int(run_id),))
