"""Plain-language security report (Markdown) summarising detected patterns."""
from __future__ import annotations

from datetime import datetime

import pandas as pd

from .config import (BENIGN, DEFAULT_RECOMMENDATION, RECOMMENDATIONS, SERVICES, SEVERITY_ORDER)


def service_name(port) -> str:
    try:
        p = int(port)
    except (TypeError, ValueError):
        return "unknown"
    return SERVICES.get(p, "unknown")


def _md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No data._\n"
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join(["---"] * len(df.columns)) + "|"
    rows = ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows]) + "\n"


def _pct(a: float, b: float) -> str:
    return f"{(100 * a / b):.1f}%" if b else "0.0%"


def highest_severity(results: pd.DataFrame) -> str:
    sev = results.loc[results["is_malicious"], "severity"]
    if sev.empty:
        return "None"
    return max(sev.unique(), key=lambda s: SEVERITY_ORDER.index(s) if s in SEVERITY_ORDER else 0)


def build_report(results: pd.DataFrame, source: str = "", threshold: float = 0.5,
                 metrics: dict | None = None) -> str:
    total = len(results)
    mal = results[results["is_malicious"]]
    n_mal = len(mal)
    top_sev = highest_severity(results)
    L: list[str] = []
    L += ["# SENTINEL-NET Security Report", "",
          f"- **Generated:** {datetime.now():%Y-%m-%d %H:%M}",
          f"- **Source:** {source or 'n/a'}",
          f"- **Detection threshold:** {threshold:.2f}", ""]

    # 1. Executive summary
    L += ["## 1. Executive summary", ""]
    if n_mal == 0:
        L += [f"No suspicious activity was detected in **{total:,}** analysed flows.", ""]
    else:
        counts = mal["attack_type"].value_counts()
        L += [f"**{n_mal:,}** of **{total:,}** flows ({_pct(n_mal, total)}) were flagged as potentially malicious. "
              f"The highest severity observed is **{top_sev}**. "
              f"The most frequent attack category is **{counts.index[0]}** ({counts.iloc[0]:,} flows).", ""]

    # 2. Attack breakdown
    if n_mal:
        L += ["## 2. Attack breakdown", ""]
        g = (mal.groupby(["attack_type", "severity"])
             .agg(flows=("attack_type", "size"), avg_confidence=("attack_confidence", "mean"))
             .reset_index().sort_values("flows", ascending=False))
        g["share_of_flagged"] = g["flows"].map(lambda v: _pct(v, n_mal))
        g["avg_confidence"] = g["avg_confidence"].map(lambda v: f"{v:.2f}")
        L += [_md_table(g.rename(columns={"attack_type": "Attack", "severity": "Severity", "flows": "Flows",
                                          "avg_confidence": "Avg confidence", "share_of_flagged": "Share"})), ""]

        # 3. Patterns
        L += ["## 3. Observed patterns", ""]
        if mal["src_ip"].notna().any():
            s = (mal.groupby("src_ip").agg(flows=("src_ip", "size"), attacks=("attack_type", lambda x: ", ".join(sorted(set(x)))))
                 .reset_index().sort_values("flows", ascending=False).head(5))
            L += ["**Top suspicious sources**", "", _md_table(s.rename(columns={"src_ip": "Source IP", "flows": "Flows", "attacks": "Attack types"})), ""]
        if mal["dst_ip"].notna().any():
            d = mal["dst_ip"].value_counts().head(5).rename_axis("Destination IP").reset_index(name="Flows")
            L += ["**Most targeted hosts**", "", _md_table(d), ""]
        if mal["dst_port"].notna().any():
            p = mal["dst_port"].dropna().astype(int).value_counts().head(5).rename_axis("Port").reset_index(name="Flows")
            p["Service"] = p["Port"].map(service_name)
            L += ["**Most targeted ports**", "", _md_table(p), ""]
        if mal["protocol"].notna().any():
            pr = mal["protocol"].value_counts().rename_axis("Protocol").reset_index(name="Flows")
            L += ["**Protocol mix (flagged flows)**", "", _md_table(pr), ""]
        ts = mal["timestamp"].dropna()
        if not ts.empty:
            peak = ts.dt.floor("h").value_counts().idxmax()
            L += [f"**Activity window:** {ts.min():%Y-%m-%d %H:%M} to {ts.max():%Y-%m-%d %H:%M}; "
                  f"busiest hour starts at {peak:%Y-%m-%d %H:%M}.", ""]

    # 4. Detection quality (only when ground-truth labels exist)
    if results["true_label"].notna().any():
        truth = results["true_label"] != BENIGN
        tp = int((truth & results["is_malicious"]).sum())
        fp = int((~truth & results["is_malicious"]).sum())
        fn = int((truth & ~results["is_malicious"]).sum())
        tn = int((~truth & ~results["is_malicious"]).sum())
        cat = results[truth & results["is_malicious"]]
        cat_acc = (cat["attack_type"] == cat["true_label"]).mean() if len(cat) else float("nan")
        L += ["## 4. Detection quality vs. ground-truth labels", "",
              f"- True positives: **{tp:,}**, false positives: **{fp:,}**, false negatives: **{fn:,}**, true negatives: **{tn:,}**",
              f"- Attack-category accuracy on correctly flagged attacks: **{cat_acc:.1%}**", ""]

    # 5. Model drivers
    fi = (metrics or {}).get("feature_importance")
    if fi:
        top = pd.DataFrame(list(fi.items())[:8], columns=["Feature", "Importance"])
        top["Importance"] = top["Importance"].map(lambda v: f"{v:.3f}")
        L += ["## 5. Features that drive detection (global)", "", _md_table(top), ""]

    # 6. Recommendations
    L += ["## 6. Recommended actions", ""]
    if n_mal == 0:
        L += ["- Keep monitoring; no action required.", ""]
    else:
        for atk in mal["attack_type"].value_counts().index:
            L.append(f"- **{atk}:** {RECOMMENDATIONS.get(atk, DEFAULT_RECOMMENDATION)}")
        L.append("")
    L += ["---", "_Automated findings are decision support, not proof of compromise. "
          "Validate flagged flows with your SOC before taking disruptive action._"]
    return "\n".join(L)
