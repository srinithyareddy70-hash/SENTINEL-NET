"""Train the detector on a CIC-IDS2017 CSV file or a folder of CSVs."""
import argparse
import json

import _bootstrap  # noqa: F401
from sentinel_net.config import BUNDLE_PATH, SAMPLE_CSV
from sentinel_net.data_loader import load_dataset
from sentinel_net.train import train_models

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--data", default=str(SAMPLE_CSV), help="CSV file or folder of CSVs")
ap.add_argument("--max-per-class", type=int, default=20000, help="row cap per label (keeps memory low)")
ap.add_argument("--trees", type=int, default=150)
ap.add_argument("--out", default=str(BUNDLE_PATH))
a = ap.parse_args()

print(f"Loading {a.data} ...")
df = load_dataset(a.data, max_per_class=a.max_per_class)
print(f"Loaded {len(df):,} rows. Training ({a.trees} trees) ...")
b = train_models(df, n_estimators=a.trees, save_path=a.out)
m = b["metrics"]
print(json.dumps({"binary": {k: round(v, 4) for k, v in m["binary"].items() if k != "confusion_matrix"},
                  "multiclass_accuracy": round(m["multiclass"]["accuracy"], 4)}, indent=2))
print(f"Model saved -> {a.out}")
