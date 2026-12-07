"""Generate a small, CIC-IDS2017-*shaped* synthetic dataset.

This is ONLY for demos/tests so the project runs out of the box. It is not real
traffic. For real results, download CIC-IDS2017 (see data/README.md).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BENIGN, LABEL_COL

FEATURES = [
    "Destination Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets",
    "Fwd Packet Length Mean", "Bwd Packet Length Mean", "Flow Bytes/s", "Flow Packets/s",
    "Flow IAT Mean", "Flow IAT Std", "SYN Flag Count", "ACK Flag Count", "PSH Flag Count",
    "FIN Flag Count", "RST Flag Count", "Packet Length Mean", "Packet Length Std",
    "Average Packet Size", "Down/Up Ratio", "Init_Win_bytes_forward", "Init_Win_bytes_backward",
]

_COMMON_WIN = [8192, 29200, 65535, 14600]
# dur = (mu, sigma) of log(microseconds); fwd/bwd = Poisson means; fl/bl = mean bytes/packet
PROFILES = {
    BENIGN: dict(dur=(12.2, 2.2), fwd=8, bwd=10, fl=300, bl=600, syn=1, ack=6, psh=3, fin=1, rst=0.1,
                 win_f=_COMMON_WIN, win_b=_COMMON_WIN,
                 ports=([443, 80, 53, 22, 8080, 445, 123, 3389, 21], [.38, .25, .14, .05, .05, .04, .04, .03, .02])),
    "DDoS": dict(dur=(13.0, 1.0), fwd=4, bwd=3, fl=8, bl=900, syn=0.2, ack=1, psh=1, fin=0.6, rst=0.05,
                 win_f=[256, 229], win_b=[229, 235], ports=([80], [1])),
    "PortScan": dict(dur=(4.0, 1.0), fwd=0.3, bwd=0.3, fl=0, bl=0, syn=1, ack=0.05, psh=0, fin=0, rst=0.8,
                     win_f=[1024, 2048, 4096], win_b=[0, 0, 1024], ports=None),
    "DoS Hulk": dict(dur=(15.5, 1.2), fwd=6, bwd=5, fl=350, bl=2800, syn=0.1, ack=3, psh=2, fin=1, rst=0.3,
                     win_f=[29200, 256], win_b=[235, 229], ports=([80], [1])),
    "FTP-Patator": dict(dur=(14.7, 0.6), fwd=3, bwd=3, fl=12, bl=25, syn=1, ack=3, psh=2, fin=1, rst=0.1,
                        win_f=[29200], win_b=[235], ports=([21], [1])),
    "SSH-Patator": dict(dur=(15.1, 0.5), fwd=13, bwd=14, fl=45, bl=60, syn=1, ack=14, psh=11, fin=1, rst=0.1,
                        win_f=[29200], win_b=[247, 235], ports=([22], [1])),
    "Bot": dict(dur=(13.8, 1.3), fwd=3, bwd=2, fl=120, bl=250, syn=1, ack=3, psh=2, fin=1, rst=0.1,
                win_f=[8192, 14600], win_b=[8192, 14600], ports=([8080, 443, 80], [.6, .25, .15])),
    "Web Attack - Brute Force": dict(dur=(15.3, 0.8), fwd=10, bwd=8, fl=150, bl=900, syn=1, ack=9, psh=5, fin=1, rst=0.1,
                                     win_f=[29200], win_b=[235, 227], ports=([80], [1])),
}
CLASS_MIX = {
    BENIGN: 0.70, "DDoS": 0.07, "PortScan": 0.06, "DoS Hulk": 0.05, "FTP-Patator": 0.03,
    "SSH-Patator": 0.03, "Bot": 0.03, "Web Attack - Brute Force": 0.03,
}
ATTACKERS = {
    "DDoS": ["172.16.0.1"], "PortScan": ["172.16.0.1"], "DoS Hulk": ["172.16.0.1"],
    "FTP-Patator": ["172.16.0.1"], "SSH-Patator": ["172.16.0.1"],
    "Bot": ["192.168.10.5", "192.168.10.8", "192.168.10.9", "192.168.10.14"],
    "Web Attack - Brute Force": ["172.16.0.1"],
}
VICTIMS = {"DDoS": "192.168.10.50", "PortScan": "192.168.10.50", "DoS Hulk": "192.168.10.50",
           "FTP-Patator": "192.168.10.50", "SSH-Patator": "192.168.10.50", "Bot": "205.174.165.73",
           "Web Attack - Brute Force": "192.168.10.50"}


def _gen(n: int, p: dict, rng: np.random.Generator) -> pd.DataFrame:
    dur = np.exp(rng.normal(*p["dur"], n)).clip(1, 1.2e8)
    fwd = 1 + rng.poisson(p["fwd"], n)
    bwd = rng.poisson(p["bwd"], n)
    fl = np.abs(rng.normal(p["fl"], p["fl"] * 0.35 + 1, n))
    bl = np.abs(rng.normal(p["bl"], p["bl"] * 0.35 + 1, n)) * (bwd > 0)
    tf, tb = fl * fwd, bl * bwd
    tot = fwd + bwd
    secs = dur / 1e6
    iat = dur / tot
    pkt_mean = (tf + tb) / tot
    if p["ports"] is None:
        ports = rng.integers(1, 65535, n)
    else:
        ports = rng.choice(p["ports"][0], n, p=p["ports"][1])
    return pd.DataFrame({
        "Destination Port": ports, "Flow Duration": dur.round(),
        "Total Fwd Packets": fwd, "Total Backward Packets": bwd,
        "Total Length of Fwd Packets": tf.round(), "Total Length of Bwd Packets": tb.round(),
        "Fwd Packet Length Mean": fl, "Bwd Packet Length Mean": bl,
        "Flow Bytes/s": (tf + tb) / secs, "Flow Packets/s": tot / secs,
        "Flow IAT Mean": iat, "Flow IAT Std": iat * rng.uniform(0.2, 2.0, n),
        "SYN Flag Count": rng.poisson(p["syn"], n), "ACK Flag Count": rng.poisson(p["ack"], n),
        "PSH Flag Count": rng.poisson(p["psh"], n), "FIN Flag Count": rng.poisson(p["fin"], n),
        "RST Flag Count": rng.poisson(p["rst"], n),
        "Packet Length Mean": pkt_mean, "Packet Length Std": np.abs(rng.normal(pkt_mean * 0.6, pkt_mean * 0.1 + 1)),
        "Average Packet Size": pkt_mean * 1.05, "Down/Up Ratio": np.floor(bwd / fwd),
        "Init_Win_bytes_forward": rng.choice(p["win_f"], n),
        "Init_Win_bytes_backward": np.where(bwd > 0, rng.choice(p["win_b"], n), -1),
    })


def generate_sample(n_rows: int = 6000, seed: int = 42, noise_frac: float = 0.03) -> pd.DataFrame:
    """Return a labeled DataFrame shaped like CIC-IDS2017 'TrafficLabelling' CSVs."""
    rng = np.random.default_rng(seed)
    base = pd.Timestamp("2017-07-03 09:00")
    frames = []
    for label, share in CLASS_MIX.items():
        n = max(int(n_rows * share), 20)
        f = _gen(n, PROFILES[label], rng)
        if label != BENIGN:  # a few "stealthy" attack flows that look like normal traffic
            k = int(n * noise_frac)
            f.iloc[:k] = _gen(k, PROFILES[BENIGN], rng).values
        if label == BENIGN:
            mins = rng.integers(0, 4 * 24 * 60 + 8 * 60, n)
            src = [f"192.168.10.{i}" for i in rng.integers(5, 250, n)]
            dst = rng.choice(["192.168.10.50", "192.168.10.3", "192.168.10.1", "8.8.8.8", "52.84.12.9"], n)
        else:  # attacks happen in a 1-2 hour burst
            start = int(rng.integers(0, 4 * 24 * 60))
            mins = start + rng.integers(0, int(rng.integers(60, 120)), n)
            src = list(rng.choice(ATTACKERS[label], n))
            dst = [VICTIMS[label]] * n
        f.insert(0, "Timestamp", base + pd.to_timedelta(mins, unit="m"))
        f.insert(0, "Protocol", np.where(f["Destination Port"].isin([53, 123]), 17, 6))
        f.insert(0, "Destination IP", dst)
        f.insert(0, "Source Port", rng.integers(1024, 65535, n))
        f.insert(0, "Source IP", src)
        f[LABEL_COL] = label
        frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    df["Flow ID"] = (df["Destination IP"] + "-" + df["Source IP"] + "-" + df["Destination Port"].astype(str)
                     + "-" + df["Source Port"].astype(str) + "-" + df["Protocol"].astype(str))
    df = df.sort_values("Timestamp").reset_index(drop=True)
    df["Timestamp"] = df["Timestamp"].dt.strftime("%m/%d/%Y %H:%M")
    cols = ["Flow ID", "Source IP", "Source Port", "Destination IP", "Destination Port", "Protocol",
            "Timestamp"] + [c for c in FEATURES if c != "Destination Port"] + [LABEL_COL]
    return df[cols]
