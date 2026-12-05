"""CICFlowMeter / CICIDS2017 sütun adları, etiket eşlemesi, RGB kanal listesi."""

from __future__ import annotations

IDENTITY_COLS = (
    "Flow ID",
    "Source IP",
    "Src IP",
    "Source Port",
    "Src Port",
    "Destination IP",
    "Dst IP",
    "Timestamp",
    "Label",
)

# GeneratedLabelledFlows + MachineLearningCSV eşanlamlıları
ALIASES: dict[str, tuple[str, ...]] = {
    "Source IP": ("Src IP", "Source IP", "SrcIP"),
    "Destination IP": ("Dst IP", "Destination IP", "DstIP"),
    "Source Port": ("Src Port", "Source Port", "SrcPort"),
    "Destination Port": ("Destination Port", "Dst Port", "DstPort"),
    "Total Backward Packets": ("Total Backward Packets", "Total Bwd Packets"),
    "Total Length of Fwd Packets": ("Total Length of Fwd Packets", "Total Length of Fwd Packet"),
    "Total Length of Bwd Packets": ("Total Length of Bwd Packets", "Total Length of Bwd Packet"),
    "Fwd Header Length": ("Fwd Header Length", "Fwd Header Length.1"),
    "Init_Win_bytes_forward": ("Init_Win_bytes_forward", "Init Win Bytes Forward"),
    "Init_Win_bytes_backward": ("Init_Win_bytes_backward", "Init Win Bytes Backward"),
    "Packet Length Mean": ("Packet Length Mean", "Packet Length Mean", "Pkt Len Mean"),
    "Average Packet Size": ("Average Packet Size", "Avg Packet Size"),
    "Down/Up Ratio": ("Down/Up Ratio", "Down Up Ratio"),
}

RED_FEATURES = [
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Flow Bytes/s",
    "Average Packet Size",
    "Packet Length Mean",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Fwd Packet Length Mean",
    "Bwd Packet Length Mean",
    "Subflow Fwd Bytes",
    "Subflow Bwd Bytes",
]

GREEN_FEATURES = [
    "Flow Duration",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Fwd IAT Mean",
    "Bwd IAT Mean",
    "Flow Packets/s",
    "Active Mean",
    "Idle Mean",
    "Idle Max",
    "Fwd IAT Total",
]

BLUE_FEATURES = [
    "Destination Port",
    "Protocol",
    "SYN Flag Count",
    "ACK Flag Count",
    "PSH Flag Count",
    "FIN Flag Count",
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
    "Down/Up Ratio",
    "Fwd Header Length",
    "Bwd Header Length",
]

ALL_IMAGE_FEATURES = list(dict.fromkeys(RED_FEATURES + GREEN_FEATURES + BLUE_FEATURES))
GAF_FEATURE_DEFAULT = "Packet Length Mean"

MULTI_CLASSES = ["Benign", "DDoS", "DoS", "PortScan", "Brute Force", "Bot/Web"]
BINARY_CLASSES = ["Benign", "Saldırı"]

# Ham CICIDS2017 etiketi -> üst sınıf. Heartbleed/Infiltration: ikilide saldırı, çok sınıflıda düşer.
_LABEL_MAP = {
    "benign": "Benign",
    "ddos": "DDoS",
    "dos hulk": "DoS",
    "dos goldeneye": "DoS",
    "dos slowloris": "DoS",
    "dos slowhttptest": "DoS",
    "heartbleed": "Other",
    "portscan": "PortScan",
    "ftp-patator": "Brute Force",
    "ssh-patator": "Brute Force",
    "bot": "Bot/Web",
    "web attack – brute force": "Bot/Web",
    "web attack - brute force": "Bot/Web",
    "web attack brute force": "Bot/Web",
    "web attack – xss": "Bot/Web",
    "web attack - xss": "Bot/Web",
    "web attack xss": "Bot/Web",
    "web attack – sql injection": "Bot/Web",
    "web attack - sql injection": "Bot/Web",
    "web attack sql injection": "Bot/Web",
    "infiltration": "Other",
    "infilteration": "Other",
}


def strip_columns(columns) -> list[str]:
    return [str(c).replace("\xa0", " ").strip() for c in columns]


def normalize_label(raw: str) -> str:
    s = str(raw).replace("\xa0", " ").replace("–", "-").replace("—", "-").strip()
    key = " ".join(s.lower().split())
    if key in _LABEL_MAP:
        return _LABEL_MAP[key]
    if "web attack" in key:
        return "Bot/Web"
    if key.startswith("dos"):
        return "DoS"
    if "patator" in key or "brute" in key:
        return "Brute Force"
    if "port" in key and "scan" in key:
        return "PortScan"
    if "ddos" in key:
        return "DDoS"
    if "benign" in key or key == "normal":
        return "Benign"
    return "Other"


def resolve_column(df, canonical: str) -> str | None:
    names = {c.strip(): c for c in df.columns}
    if canonical in names:
        return names[canonical]
    for alt in ALIASES.get(canonical, ()):
        if alt in names:
            return names[alt]
    # case-insensitive
    lower = {c.lower().strip(): c for c in df.columns}
    if canonical.lower() in lower:
        return lower[canonical.lower()]
    for alt in ALIASES.get(canonical, ()):
        if alt.lower() in lower:
            return lower[alt.lower()]
    return None
