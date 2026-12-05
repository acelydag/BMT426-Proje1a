"""CICFlowMeter şemasına uyan, sınıf koşullu sentetik akış üreticisi.

Bu veri CICIDS2017 değildir. Amaç: sızıntısız pencere/bölme ve görüntü
boru hattını gerçek CSV gelene kadar çalıştırmak. Dağılımlar sınıf
ayrımı öğrenebilsin diye bilinçli olarak ayrılmıştır; gerçek saldırı
ölçümü olarak yorumlanamaz.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .columns import MULTI_CLASSES
from .paths import DATA_FIXTURE

CLASS_ID = {c: i for i, c in enumerate(MULTI_CLASSES)}


def _clip_pos(x: np.ndarray, lo: float = 0.0) -> np.ndarray:
    return np.maximum(x, lo)


def generate_fixture(
    n_ips_per_class: int = 28,
    flows_per_ip: int = 256,
    seed: int = 42,
    out_csv: Path | None = None,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: dict[str, list] = {k: [] for k in _schema_keys()}
    t0 = pd.Timestamp("2017-07-03 09:00:00")

    for cls in MULTI_CLASSES:
        cid = CLASS_ID[cls]
        for ip_i in range(n_ips_per_class):
            src_ip = f"192.168.{10 + cid}.{ip_i + 1}"
            dst_ip = "172.16.0.1" if cls != "Benign" else f"10.0.{ip_i % 8}.{1 + ip_i % 50}"
            n = flows_per_ip
            feats = _class_features(cls, n, rng)
            dt = _class_dt_seconds(cls, n, rng)
            stamps = t0 + pd.to_timedelta(np.cumsum(dt), unit="s")
            src_port = rng.integers(1024, 65000, size=n)
            for j in range(n):
                rows["Flow ID"].append(f"{src_ip}-{dst_ip}-{int(src_port[j])}-{int(feats['Destination Port'][j])}-{j}")
                rows["Source IP"].append(src_ip)
                rows["Source Port"].append(int(src_port[j]))
                rows["Destination IP"].append(dst_ip)
                rows["Destination Port"].append(int(feats["Destination Port"][j]))
                rows["Protocol"].append(int(feats["Protocol"][j]))
                rows["Timestamp"].append(stamps[j])
                for k, arr in feats.items():
                    if k in ("Destination Port", "Protocol"):
                        continue
                    rows[k].append(float(arr[j]))
                rows["Label"].append(_raw_label(cls, rng))
            t0 = stamps[-1] + pd.Timedelta(seconds=30)

    df = pd.DataFrame(rows)
    if out_csv is None:
        out_csv = DATA_FIXTURE / "cicflowmeter_schema_fixture.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    meta = out_csv.with_suffix(".txt")
    meta.write_text(
        "SENTETİK FİXTURE — CICIDS2017 DEĞİLDİR.\n"
        f"seed={seed}, n_ips_per_class={n_ips_per_class}, flows_per_ip={flows_per_ip}\n"
        f"satır={len(df)}, sınıflar={MULTI_CLASSES}\n"
        "Gerçek veri: UNB CIC Generated Labelled Flows CSV dosyalarını data/raw/ altına koyun.\n",
        encoding="utf-8",
    )
    return df


def _raw_label(cls: str, rng: np.random.Generator) -> str:
    if cls == "Benign":
        return "BENIGN"
    if cls == "DDoS":
        return "DDoS"
    if cls == "DoS":
        return str(rng.choice(["DoS Hulk", "DoS GoldenEye", "DoS slowloris", "DoS Slowhttptest"]))
    if cls == "PortScan":
        return "PortScan"
    if cls == "Brute Force":
        return str(rng.choice(["FTP-Patator", "SSH-Patator"]))
    return str(rng.choice(["Bot", "Web Attack – Brute Force", "Web Attack – XSS"]))


def _class_dt_seconds(cls: str, n: int, rng: np.random.Generator) -> np.ndarray:
    if cls == "DDoS":
        return rng.uniform(0.01, 0.05, size=n)
    if cls == "PortScan":
        return rng.uniform(0.02, 0.08, size=n)
    if cls == "Brute Force":
        return rng.uniform(0.2, 0.6, size=n)
    if cls == "DoS":
        return rng.uniform(0.5, 2.0, size=n)
    return rng.uniform(0.3, 1.5, size=n)


def _class_features(cls: str, n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    def nrm(mu, sd, lo=0.0):
        return _clip_pos(rng.normal(mu, sd, size=n), lo)

    if cls == "Benign":
        pkt = nrm(420, 140, 40)
        dur = nrm(4.0e5, 2.5e5, 1000)
        bytes_s = nrm(4.5e4, 2.5e4, 10)
        dport = rng.choice([80, 443, 53, 123, 8080], size=n, p=[0.35, 0.35, 0.15, 0.05, 0.10])
        proto = rng.choice([6, 17], size=n, p=[0.8, 0.2])
        syn, ack, psh, fin = 0.15, 0.7, 0.25, 0.2
        idle = nrm(5e4, 4e4, 0)
        fwd_pkts = nrm(12, 8, 1)
    elif cls == "DDoS":
        pkt = nrm(1180, 70, 200)
        dur = nrm(8.0e4, 2.0e4, 500)
        bytes_s = nrm(2.2e6, 3.5e5, 1e4)
        dport = np.full(n, 80)
        proto = np.full(n, 6)
        syn, ack, psh, fin = 0.05, 0.95, 0.4, 0.05
        idle = nrm(200, 80, 0)
        fwd_pkts = nrm(180, 40, 10)
    elif cls == "DoS":
        pkt = nrm(900, 90, 100)
        dur = nrm(8.0e6, 1.5e6, 1e5)
        bytes_s = nrm(1.2e5, 4e4, 100)
        dport = np.full(n, 80)
        proto = np.full(n, 6)
        syn, ack, psh, fin = 0.1, 0.85, 0.15, 0.1
        idle = nrm(2.5e6, 6e5, 1000)
        fwd_pkts = nrm(40, 12, 2)
    elif cls == "PortScan":
        pkt = nrm(42, 8, 20)
        dur = nrm(2.0e3, 8e2, 50)
        bytes_s = nrm(800, 300, 1)
        dport = (np.arange(n) * 7 + rng.integers(1, 40, size=n)) % 1024 + 1
        proto = np.full(n, 6)
        syn, ack, psh, fin = 0.95, 0.05, 0.02, 0.02
        idle = nrm(10, 5, 0)
        fwd_pkts = nrm(1.4, 0.5, 1)
    elif cls == "Brute Force":
        pkt = nrm(78, 9, 30)
        dur = nrm(1.5e5, 4e4, 500)
        bytes_s = nrm(6e3, 1.5e3, 10)
        dport = rng.choice([21, 22], size=n)
        proto = np.full(n, 6)
        syn, ack, psh, fin = 0.4, 0.6, 0.35, 0.2
        idle = nrm(8e3, 3e3, 0)
        fwd_pkts = nrm(8, 2, 1)
    else:  # Bot/Web
        pkt = nrm(260, 90, 40)
        dur = nrm(3.5e5, 1.2e5, 800)
        bytes_s = nrm(3.5e4, 1.2e4, 20)
        dport = rng.choice([80, 443], size=n)
        proto = np.full(n, 6)
        syn, ack, psh, fin = 0.2, 0.75, 0.55, 0.15
        idle = nrm(2e4, 1e4, 0)
        fwd_pkts = nrm(18, 7, 1)

    bwd_pkts = _clip_pos(fwd_pkts * rng.uniform(0.3, 0.9, size=n), 0)
    fwd_len = pkt * fwd_pkts * rng.uniform(0.4, 0.7, size=n)
    bwd_len = pkt * bwd_pkts * rng.uniform(0.3, 0.8, size=n)
    iat = _clip_pos(dur / np.maximum(fwd_pkts + bwd_pkts, 1), 1)
    flags = lambda p: rng.binomial(1, p, size=n).astype(float)

    return {
        "Flow Duration": dur,
        "Total Fwd Packets": fwd_pkts,
        "Total Backward Packets": bwd_pkts,
        "Total Length of Fwd Packets": fwd_len,
        "Total Length of Bwd Packets": bwd_len,
        "Fwd Packet Length Mean": pkt * rng.uniform(0.9, 1.1, size=n),
        "Bwd Packet Length Mean": pkt * rng.uniform(0.8, 1.05, size=n),
        "Flow Bytes/s": bytes_s,
        "Flow Packets/s": (fwd_pkts + bwd_pkts) / np.maximum(dur / 1e6, 1e-6),
        "Flow IAT Mean": iat,
        "Flow IAT Std": iat * rng.uniform(0.2, 0.8, size=n),
        "Flow IAT Max": iat * rng.uniform(1.5, 3.0, size=n),
        "Fwd IAT Mean": iat * rng.uniform(0.8, 1.2, size=n),
        "Bwd IAT Mean": iat * rng.uniform(0.7, 1.3, size=n),
        "Fwd IAT Total": dur * rng.uniform(0.5, 1.0, size=n),
        "Active Mean": nrm(5e3, 2e3, 0) if cls != "DoS" else nrm(8e4, 2e4, 0),
        "Idle Mean": idle,
        "Idle Max": idle * rng.uniform(1.1, 1.8, size=n),
        "Average Packet Size": pkt,
        "Packet Length Mean": pkt,
        "Destination Port": dport.astype(float),
        "Protocol": proto.astype(float),
        "SYN Flag Count": flags(syn),
        "ACK Flag Count": flags(ack),
        "PSH Flag Count": flags(psh),
        "FIN Flag Count": flags(fin),
        "Init_Win_bytes_forward": nrm(8192 if cls != "PortScan" else 64, 2000, 0),
        "Init_Win_bytes_backward": nrm(8192, 2000, 0),
        "Down/Up Ratio": _clip_pos(bwd_pkts / np.maximum(fwd_pkts, 1), 0),
        "Fwd Header Length": fwd_pkts * 20,
        "Bwd Header Length": bwd_pkts * 20,
        "Subflow Fwd Bytes": fwd_len,
        "Subflow Bwd Bytes": bwd_len,
    }


def _schema_keys() -> list[str]:
    return [
        "Flow ID",
        "Source IP",
        "Source Port",
        "Destination IP",
        "Destination Port",
        "Protocol",
        "Timestamp",
        "Flow Duration",
        "Total Fwd Packets",
        "Total Backward Packets",
        "Total Length of Fwd Packets",
        "Total Length of Bwd Packets",
        "Fwd Packet Length Mean",
        "Bwd Packet Length Mean",
        "Flow Bytes/s",
        "Flow Packets/s",
        "Flow IAT Mean",
        "Flow IAT Std",
        "Flow IAT Max",
        "Fwd IAT Mean",
        "Bwd IAT Mean",
        "Fwd IAT Total",
        "Active Mean",
        "Idle Mean",
        "Idle Max",
        "Average Packet Size",
        "Packet Length Mean",
        "SYN Flag Count",
        "ACK Flag Count",
        "PSH Flag Count",
        "FIN Flag Count",
        "Init_Win_bytes_forward",
        "Init_Win_bytes_backward",
        "Down/Up Ratio",
        "Fwd Header Length",
        "Bwd Header Length",
        "Subflow Fwd Bytes",
        "Subflow Bwd Bytes",
        "Label",
    ]
