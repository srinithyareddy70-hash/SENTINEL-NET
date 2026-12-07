"""SENTINEL-NET — Streamlit dashboard.  Run:  streamlit run app.py"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sentinel_net import __version__
from sentinel_net.config import BENIGN, BUNDLE_PATH, DB_PATH, LABEL_COL, SAMPLE_CSV, SEVERITY_ORDER
from sentinel_net.data_loader import load_dataset
from sentinel_net.database import delete_run, list_runs, load_run, save_run
from sentinel_net.explain import explain_flow
from sentinel_net.predict import SentinelDetector
from sentinel_net.report import build_report, highest_severity, service_name
from sentinel_net.synthetic import generate_sample
from sentinel_net.train import train_models

st.set_page_config(page_title="SENTINEL-NET", page_icon="🛡️", layout="wide")

SEV_COLORS = {"None": "#2e9e6b", "Medium": "#e0b63a", "High": "#e8833a", "Critical": "#d64545"}


# ----------------------------------------------------------------- helpers
def show_chart(fig) -> None:
    fig.update_layout(margin=dict(l=10, r=10, t=45, b=10))
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:  # older Streamlit
        st.plotly_chart(fig, use_container_width=True)


def show_table(df: pd.DataFrame, **kw) -> None:
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


@st.cache_resource(show_spinner=False)
def get_detector(mtime: float) -> SentinelDetector:  # mtime busts the cache after retraining
    return SentinelDetector.load(BUNDLE_PATH)


def detector() -> SentinelDetector | None:
    if not BUNDLE_PATH.exists():
        return None
    return get_detector(BUNDLE_PATH.stat().st_mtime)


def ensure_sample_csv() -> None:
    if not SAMPLE_CSV.exists():
        SAMPLE_CSV.parent.mkdir(parents=True, exist_ok=True)
        generate_sample().to_csv(SAMPLE_CSV, index=False)


def timeline_freq(ts: pd.Series) -> str:
    span = ts.max() - ts.min()
    return "1min" if span < pd.Timedelta("2h") else ("15min" if span < pd.Timedelta("2D") else "1h")


# ----------------------------------------------------------------- sidebar
st.sidebar.title("🛡️ SENTINEL-NET")
st.sidebar.caption(f"AI Network Intrusion & Threat Intelligence · v{__version__}")

source_kind = st.sidebar.radio("Traffic data source", ["Bundled sample", "Upload CSV", "Local path / folder"])
threshold = st.sidebar.slider("Detection threshold", 0.05, 0.95, 0.50, 0.05,
                              help="Lower = more sensitive (more alerts, more false positives).")
max_per_class = st.sidebar.number_input("Max rows per label to load", 1000, 2_000_000, 20_000, 1000,
                                        help="Caps memory use when loading large CIC-IDS2017 files.")
persist = st.sidebar.checkbox("Save analysis to SQLite", value=True)

upload, path_in = None, ""
if source_kind == "Upload CSV":
    upload = st.sidebar.file_uploader("CIC-IDS2017 flow CSV", type="csv")
elif source_kind == "Local path / folder":
    path_in = st.sidebar.text_input("CSV file or folder", "data/raw")

det = detector()
st.sidebar.divider()
if det:
    m = det.metrics
    st.sidebar.success(f"Model ready · {m.get('n_features', '?')} features")
    st.sidebar.caption(f"Hold-out accuracy: {m.get('multiclass', {}).get('accuracy', float('nan')):.3f}")
else:
    st.sidebar.warning("No trained model yet.")

with st.sidebar.expander("Train / retrain model"):
    train_src = st.radio("Train on", ["Bundled sample", "Current data source"], key="train_src")
    trees = st.slider("Trees", 25, 400, 150, 25)
    if st.button("Train model"):
        with st.spinner("Training Random Forest models…"):
            try:
                if train_src == "Bundled sample" or source_kind == "Bundled sample":
                    ensure_sample_csv()
                    train_df = load_dataset(SAMPLE_CSV)
                elif source_kind == "Upload CSV" and upload is not None:
                    train_df = load_dataset(upload, max_per_class=int(max_per_class))
                elif source_kind == "Local path / folder":
                    train_df = load_dataset(path_in, max_per_class=int(max_per_class))
                else:
                    raise ValueError("Select a data source first.")
                bundle = train_models(train_df, n_estimators=trees)
                st.success(f"Trained on {bundle['metrics']['n_rows']:,} rows.")
                st.rerun()
            except Exception as e:  # surface any problem to the user
                st.error(str(e))

# ----------------------------------------------------------------- main
st.title("SENTINEL-NET · Network Intrusion & Threat Intelligence")

if det is None:
    st.info("No trained model found. Use **Train / retrain model** in the sidebar "
            "(the bundled sample works out of the box), or run `python scripts/train_model.py`.")
    st.stop()

if st.button("▶ Analyze traffic", type="primary"):
    try:
        with st.spinner("Loading flows and scoring…"):
            if source_kind == "Bundled sample":
                ensure_sample_csv()
                raw = load_dataset(SAMPLE_CSV)
                src_name = "bundled sample"
            elif source_kind == "Upload CSV":
                if upload is None:
                    raise ValueError("Upload a CSV first.")
                raw = load_dataset(upload, max_per_class=int(max_per_class))
                src_name = upload.name
            else:
                raw = load_dataset(path_in, max_per_class=int(max_per_class))
                src_name = path_in
            res = det.predict(raw, threshold)
            st.session_state.update(raw=raw, results=res, source=src_name, threshold=threshold,
                                    X=det.matrix(raw))
            if persist:
                st.session_state["run_id"] = save_run(res, src_name, threshold)
    except Exception as e:
        st.error(f"Could not analyze: {e}")

results: pd.DataFrame | None = st.session_state.get("results")
tabs = st.tabs(["📊 Dashboard", "🌐 Traffic analysis", "🎯 Attack categories",
                "🔍 Explain a flow", "📝 Security report", "🧠 Model", "🗄️ History"])

if results is None:
    for t in tabs[:5]:
        with t:
            st.info("Pick a data source and press **Analyze traffic**.")
else:
    flagged = results[results["is_malicious"]]
    src = st.session_state.get("source", "")

    # ---------------- Dashboard
    with tabs[0]:
        c = st.columns(5)
        c[0].metric("Flows analysed", f"{len(results):,}")
        c[1].metric("Flagged malicious", f"{len(flagged):,}")
        c[2].metric("Flagged share", f"{100 * len(flagged) / max(len(results), 1):.1f}%")
        c[3].metric("Attack types", flagged["attack_type"].nunique())
        c[4].metric("Highest severity", highest_severity(results))
        if "run_id" in st.session_state:
            st.caption(f"Saved to SQLite as run #{st.session_state['run_id']} ({DB_PATH.name}).")

        left, right = st.columns(2)
        with left:
            dist = results["attack_type"].value_counts().rename_axis("Class").reset_index(name="Flows")
            fig = px.bar(dist, x="Flows", y="Class", orientation="h", log_x=True,
                         title="Traffic by predicted class (log scale)", color="Class")
            fig.update_layout(showlegend=False, yaxis={"categoryorder": "total ascending"})
            show_chart(fig)
        with right:
            if len(flagged):
                sev = flagged["severity"].value_counts().rename_axis("Severity").reset_index(name="Flows")
                fig = px.pie(sev, names="Severity", values="Flows", hole=0.5, title="Flagged flows by severity",
                             color="Severity", color_discrete_map=SEV_COLORS)
                show_chart(fig)
            else:
                st.success("No malicious flows detected.")

        ts = flagged.dropna(subset=["timestamp"])
        if len(ts):
            tl = (ts.groupby([pd.Grouper(key="timestamp", freq=timeline_freq(ts["timestamp"])), "attack_type"])
                  .size().reset_index(name="Flows"))
            show_chart(px.bar(tl, x="timestamp", y="Flows", color="attack_type", title="Suspicious traffic over time"))
        fig = px.histogram(results, x="malicious_prob", nbins=40, color="is_malicious",
                           title="Distribution of malicious probability", log_y=True)
        show_chart(fig)

        st.subheader("Highest-risk flows")
        cols = ["src_ip", "src_port", "dst_ip", "dst_port", "protocol", "timestamp",
                "attack_type", "severity", "malicious_prob", "attack_confidence"]
        top = flagged.sort_values("malicious_prob", ascending=False).head(200)[cols]
        show_table(top)

    # ---------------- Traffic analysis
    with tabs[1]:
        st.caption("Source, destination, port and protocol view of all analysed flows.")
        view = st.radio("Show", ["All flows", "Flagged only"], horizontal=True)
        d = results if view == "All flows" else flagged
        a, b = st.columns(2)
        with a:
            if d["protocol"].notna().any():
                pr = d["protocol"].value_counts().rename_axis("Protocol").reset_index(name="Flows")
                show_chart(px.pie(pr, names="Protocol", values="Flows", title="Protocol mix", hole=0.4))
            else:
                st.info("No protocol column in this dataset.")
        with b:
            if d["dst_port"].notna().any():
                pt = d["dst_port"].dropna().astype(int).value_counts().head(12).rename_axis("Port").reset_index(name="Flows")
                pt["Label"] = pt["Port"].astype(str) + " (" + pt["Port"].map(service_name) + ")"
                show_chart(px.bar(pt, x="Label", y="Flows", title="Top destination ports"))
        a, b = st.columns(2)
        with a:
            if d["src_ip"].notna().any():
                s = d["src_ip"].value_counts().head(10).rename_axis("Source IP").reset_index(name="Flows")
                show_chart(px.bar(s, x="Flows", y="Source IP", orientation="h", title="Top source IPs")
                           .update_layout(yaxis={"categoryorder": "total ascending"}))
            else:
                st.info("Source/destination IPs are not part of this CSV variant "
                        "(use the CIC-IDS2017 'TrafficLabelling' files for IP-level views).")
        with b:
            if d["dst_ip"].notna().any():
                s = d["dst_ip"].value_counts().head(10).rename_axis("Destination IP").reset_index(name="Flows")
                show_chart(px.bar(s, x="Flows", y="Destination IP", orientation="h", title="Top destination IPs")
                           .update_layout(yaxis={"categoryorder": "total ascending"}))
        st.subheader("Flow explorer")
        f1, f2 = st.columns(2)
        sel_types = f1.multiselect("Attack type", sorted(results["attack_type"].unique()))
        min_p = f2.slider("Min malicious probability", 0.0, 1.0, 0.0, 0.05)
        ex = results[results["malicious_prob"] >= min_p]
        if sel_types:
            ex = ex[ex["attack_type"].isin(sel_types)]
        st.caption(f"{len(ex):,} flows match (showing first 1,000)")
        show_table(ex.head(1000))
        st.download_button("Download filtered results (CSV)", ex.to_csv(index=False).encode(),
                           "sentinel_flows.csv", "text/csv")

    # ---------------- Attack categories
    with tabs[2]:
        if flagged.empty:
            st.success("No attacks to categorize.")
        else:
            g = (flagged.groupby(["attack_type", "severity"])
                 .agg(flows=("attack_type", "size"), avg_confidence=("attack_confidence", "mean"),
                      sources=("src_ip", "nunique"), targets=("dst_ip", "nunique"))
                 .reset_index().sort_values("flows", ascending=False))
            show_table(g)
            show_chart(px.treemap(flagged, path=["severity", "attack_type"], title="Attack taxonomy",
                                  color="severity", color_discrete_map=SEV_COLORS))
        if results["true_label"].notna().any():
            st.subheader("Predicted vs. actual labels")
            labels = sorted(set(results["true_label"]) | set(results["attack_type"]), key=lambda s: (s != BENIGN, s))
            cm = pd.crosstab(results["true_label"], results["attack_type"]).reindex(index=labels, columns=labels, fill_value=0)
            fig = px.imshow(cm, text_auto=True, aspect="auto", color_continuous_scale="Blues",
                            labels=dict(x="Predicted", y="Actual", color="Flows"))
            show_chart(fig)
            acc = (results["true_label"] == results["attack_type"]).mean()
            st.caption(f"Overall multi-class accuracy on this data: **{acc:.2%}** "
                       "(optimistic if the data was also used for training).")

    # ---------------- Explain
    with tabs[3]:
        X = st.session_state.get("X")
        if X is None or len(X) != len(results):
            st.info("Run an analysis in this session to enable per-flow explanations.")
        else:
            pool = flagged.sort_values("malicious_prob", ascending=False).head(300)
            mode = st.radio("Pick a flow", ["From top flagged flows", "By row number"], horizontal=True)
            if mode == "From top flagged flows" and len(pool):
                pos = st.selectbox(
                    "Flagged flow", pool.index.tolist(),
                    format_func=lambda i: f"#{i} · {pool.at[i, 'src_ip']} → {pool.at[i, 'dst_ip']}:{pool.at[i, 'dst_port']} "
                                          f"· {pool.at[i, 'attack_type']} ({pool.at[i, 'malicious_prob']:.2f})")
            else:
                pos = st.number_input("Row number", 0, len(results) - 1, 0)
            pos = int(pos)
            row = results.iloc[pos]
            k = st.columns(4)
            k[0].metric("Prediction", row["attack_type"])
            k[1].metric("Malicious probability", f"{row['malicious_prob']:.3f}")
            k[2].metric("Severity", row["severity"])
            k[3].metric("Category confidence", f"{row['attack_confidence']:.3f}")
            topk = st.slider("Features to show", 5, 25, 12)
            exp = explain_flow(det, X, pos, top_k=topk)
            colors = ["#d64545" if v > 0 else "#2e9e6b" for v in exp["contribution"]]
            fig = go.Figure(go.Bar(x=exp["contribution"], y=exp["feature"], orientation="h", marker_color=colors))
            fig.update_layout(title=f"What drove this prediction ({exp.attrs['method'].upper()})",
                              xaxis_title="← toward BENIGN        toward MALICIOUS →",
                              yaxis={"autorange": "reversed"})
            show_chart(fig)
            show_table(exp.round(4))
            st.caption("Red bars raise the malicious score; green bars lower it. "
                       "'benign_median' is the typical value in normal traffic for comparison.")

    # ---------------- Report
    with tabs[4]:
        md = build_report(results, src, st.session_state.get("threshold", threshold), det.metrics)
        st.markdown(md)
        st.download_button("Download report (Markdown)", md.encode("utf-8"), "sentinel_report.md", "text/markdown")

# ---------------- Model (always available)
with tabs[5]:
    m = det.metrics
    if m:
        bm = m["binary"]
        c = st.columns(5)
        for col, key in zip(c, ["accuracy", "precision", "recall", "f1", "roc_auc"]):
            col.metric(key.upper().replace("_", "-"), f"{bm[key]:.4f}")
        st.caption(f"Trained on {m['n_train']:,} flows, evaluated on {m['n_test']:,} held-out flows · "
                   f"{m['n_features']} features · {m['n_estimators']} trees per forest.")
        a, b = st.columns(2)
        with a:
            labs = m["multiclass"]["labels"]
            fig = px.imshow(pd.DataFrame(m["multiclass"]["confusion_matrix"], index=labs, columns=labs),
                            text_auto=True, aspect="auto", color_continuous_scale="Blues",
                            labels=dict(x="Predicted", y="Actual"), title="Hold-out confusion matrix")
            show_chart(fig)
        with b:
            fi = pd.DataFrame(list(m["feature_importance"].items())[:15], columns=["Feature", "Importance"])
            show_chart(px.bar(fi, x="Importance", y="Feature", orientation="h", title="Top 15 global feature importances")
                       .update_layout(yaxis={"autorange": "reversed"}))
        rep = pd.DataFrame(m["multiclass"]["report"]).T.drop(index=["accuracy"], errors="ignore")
        show_table(rep.round(3).reset_index().rename(columns={"index": "class"}))

# ---------------- History
with tabs[6]:
    runs = list_runs()
    if runs.empty:
        st.info("No saved analyses yet.")
    else:
        show_table(runs)
        rid = st.selectbox("Inspect run", runs["id"].tolist())
        data = load_run(int(rid), only_malicious=True)
        st.caption(f"{len(data):,} flagged flows in run #{rid}")
        if len(data):
            bt = data["attack_type"].value_counts().rename_axis("Attack").reset_index(name="Flows")
            show_chart(px.bar(bt, x="Attack", y="Flows", title=f"Run #{rid}: flagged flows by attack type"))
            show_table(data.head(500))
        if st.button("Delete this run"):
            delete_run(int(rid))
            st.rerun()
