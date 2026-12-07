# 🛡️ SENTINEL-NET
### AI Network Intrusion Detection & Threat Intelligence

SENTINEL-NET is a machine learning-powered application that analyzes network flow data, identifies potentially malicious traffic, classifies attack types, explains predictions, and generates security reports.

It is designed to work with labeled CIC-IDS2017-style network traffic datasets.

---

## 🚀 Features

- **Dataset Ingestion:** Load labeled CSV files with automatic data cleaning and per-class row limits.
- **Traffic Analysis:** Explore network traffic, ports, services, and available protocol and IP information.
- **Intrusion Detection:** Two-stage Random Forest models distinguish benign traffic from malicious traffic.
- **Attack Categorization:** Classify detected attacks such as DDoS, PortScan, DoS Hulk, FTP/SSH-Patator, Bot, and Web Brute Force.
- **Anomaly Dashboard:** View KPIs, suspicious traffic, severity breakdowns, and high-risk flows.
- **Explainable Predictions:** Understand individual predictions through SHAP feature contributions, with a built-in fallback.
- **Security Reports:** Generate downloadable Markdown reports with attack breakdowns, observed patterns, and recommended actions.
- **SQLite History:** Save and review previous traffic analysis runs.

---

## 🧰 Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas & NumPy | Data processing |
| Scikit-learn | Random Forest machine learning models |
| SHAP | Prediction explanations (optional) |
| Plotly | Interactive visualizations |
| Streamlit | Web application interface |
| SQLite | Analysis history storage |
| Joblib | Model serialization |
| Pytest | Automated testing |

---

## 🧠 Model Evaluation

The following results were obtained using the **bundled synthetic demo dataset**.

**Dataset and training details:**
- Total generated flows: 6,000
- Training records: 4,500
- Hold-out test records: 1,500
- Input features: 23
- Trees per forest: 150

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 99.33% |
| Precision | 100% |
| Recall | 97.78% |
| F1-score | 98.88% |
| ROC-AUC | 98.84% |

> ⚠️ **Important:** These results are based on synthetic demonstration data and do not represent real-world network detection performance. Real network traffic is more complex. For meaningful evaluation, train and test using the [CIC-IDS2017 dataset](https://www.unb.ca/cic/datasets/ids-2017.html).

---

## 📁 Project Structure

```text
sentinel-net/
│
├── app.py
│
├── sentinel_net/
│   └── Core application modules
│
├── scripts/
│   ├── train_model.py
│   ├── analyze.py
│   └── generate_sample_data.py
│
├── tests/
│   └── test_pipeline.py
│
├── data/
│   ├── sample/
│   └── README.md
│
├── models/
├── reports/
│
├── .github/
│   └── workflows/
│
├── requirements.txt
├── requirements-dev.txt
├── pytest.ini
├── .gitignore
├── LICENSE
└── README.md
```

---

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd sentinel-net
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
```

### 3. Activate the virtual environment

**macOS / Linux:**

```bash
source .venv/bin/activate
```

**Windows:**

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Start the application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in your terminal, usually:

`http://localhost:8501`

---

## ▶️ Getting Started

After launching the application:

1. Select a traffic data source from the sidebar.
2. Choose the bundled sample dataset or upload a supported CSV file.
3. Train or retrain the model if required.
4. Click **Analyze traffic** to process network flows.
5. Explore the Dashboard, Traffic Analysis, and Attack Categories pages.
6. Inspect individual predictions using Explain a Flow.
7. Generate a Security Report.
8. Review previous analysis runs in History.

### Using Real CIC-IDS2017 Data

1. Download the dataset from the [Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/ids-2017.html).
2. Place the downloaded CSV files inside `data/raw/`.
3. Train using the provided script:

```bash
python scripts/train_model.py --data data/raw --max-per-class 20000
```

Refer to `data/README.md` for dataset preparation instructions.

---

## 🧪 Automated Testing

Install development dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

Run the automated test suite:

```bash
python -m pytest
```

**Latest test result:**

```text
tests/test_pipeline.py ...... [100%]

6 passed in 1.35s
```

All six currently collected automated tests passed.

---

## 📊 Application Modules

| Module | Description |
|---|---|
| 📊 Dashboard | Network traffic overview and detection statistics |
| 🌐 Traffic Analysis | Explore and filter analyzed traffic |
| 🎯 Attack Categories | View detected attack classifications |
| 🔍 Explain a Flow | Inspect individual flow predictions |
| 📝 Security Report | Generate security analysis reports |
| 🧠 Model | View model evaluation metrics |
| 🗄️ History | Review previously saved analysis runs |

---

## ⚠️ Limitations

- The bundled dataset is synthetic and intended for demonstration.
- IP addresses, ports, protocols, and timestamps are not used as model features.
- Some CSV variants may not contain source/destination IP or protocol columns.
- Rare CIC-IDS2017 attack categories may have limited training examples, affecting detection performance.
- Model predictions are decision-support results, not proof of compromise. Validate findings before taking security actions.

---

## 🔮 Future Improvements

- PCAP-to-flow extraction using CICFlowMeter.
- Real-time network traffic monitoring.
- Support for additional network intrusion datasets.
- Comparison with other machine learning algorithms.
- Model drift monitoring and alerting.
- PDF security report generation.

---

## 📄 License

This project is licensed under the MIT License.

The CIC-IDS2017 dataset is provided by the Canadian Institute for Cybersecurity. Please acknowledge the original dataset authors when using the dataset.

---

**SENTINEL-NET · AI-Powered Network Security Analysis**

*Built with Python, Machine Learning, and Streamlit.*