"""Create the bundled synthetic demo CSV (CIC-IDS2017-shaped)."""
import argparse

import _bootstrap  # noqa: F401
from sentinel_net.config import SAMPLE_CSV
from sentinel_net.synthetic import generate_sample

ap = argparse.ArgumentParser()
ap.add_argument("--rows", type=int, default=6000)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", default=str(SAMPLE_CSV))
a = ap.parse_args()

df = generate_sample(a.rows, a.seed)
from pathlib import Path
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
df.to_csv(a.out, index=False)
print(f"Wrote {len(df):,} rows -> {a.out}")
print(df["Label"].value_counts().to_string())
