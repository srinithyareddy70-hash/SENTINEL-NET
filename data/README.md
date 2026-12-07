# Data

## Bundled demo data
`sample/sample_flows.csv` is a **synthetic** 6,000-row file that mimics the CIC-IDS2017
"TrafficLabelling" layout (flow metadata + flow features + `Label`). It exists so the project
runs out of the box. Regenerate it with `python scripts/generate_sample_data.py`.
**Do not report its metrics as real-world performance.**

## Real data: CIC-IDS2017
1. Download from the Canadian Institute for Cybersecurity:
   <https://www.unb.ca/cic/datasets/ids-2017.html>
2. Put the CSV files in `data/raw/` (this folder is git-ignored). Two variants are supported:
   - **MachineLearningCVE** – 78 flow features + `Label` (no IPs; IP-level dashboard views are hidden).
   - **TrafficLabelling** – the same plus `Flow ID`, `Source IP`, `Source Port`, `Destination IP`,
     `Protocol`, `Timestamp` (enables IP/time dashboards).
3. Train: `python scripts/train_model.py --data data/raw --max-per-class 20000`

Please cite: Sharafaldin, Lashkari, Ghorbani, *"Toward Generating a New Intrusion Detection Dataset
and Intrusion Traffic Characterization"*, ICISSP 2018.

Cleaning is automatic: header whitespace, `inf`/`NaN` values, and the garbled "Web Attack � …"
labels are normalized on load.
