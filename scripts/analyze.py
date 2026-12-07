"""Command-line analysis: score a CSV, store results in SQLite, write a Markdown report."""
import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from sentinel_net.config import BUNDLE_PATH, DB_PATH, REPORT_DIR
from sentinel_net.data_loader import load_dataset
from sentinel_net.database import save_run
from sentinel_net.predict import SentinelDetector
from sentinel_net.report import build_report

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--data", required=True)
ap.add_argument("--model", default=str(BUNDLE_PATH))
ap.add_argument("--threshold", type=float, default=0.5)
ap.add_argument("--max-rows", type=int, default=None, help="per-class row cap while loading")
ap.add_argument("--db", default=str(DB_PATH))
ap.add_argument("--report", default=str(REPORT_DIR / "security_report.md"))
a = ap.parse_args()

det = SentinelDetector.load(a.model)
df = load_dataset(a.data, max_per_class=a.max_rows)
res = det.predict(df, a.threshold)
run_id = save_run(res, source=str(a.data), threshold=a.threshold, db_path=a.db)
Path(a.report).parent.mkdir(parents=True, exist_ok=True)
Path(a.report).write_text(build_report(res, str(a.data), a.threshold, det.metrics), encoding="utf-8")
print(f"{len(res):,} flows analysed, {int(res.is_malicious.sum()):,} flagged. Run #{run_id} saved to {a.db}")
print(f"Report -> {a.report}")
