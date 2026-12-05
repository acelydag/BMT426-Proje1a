from __future__ import annotations

import numpy as np
import pandas as pd

from .columns import MULTI_CLASSES


def _subtype_group(raw_label: str, super_class: str) -> str:
    """Alt saldırı ailesi: kronolojik blok bölmede her alt türün temsil edilmesini sağlar."""
    s = str(raw_label).strip().lower()
    if super_class == "Bot/Web":
        return "Bot" if "bot" in s else "Web Attack"
    if super_class == "Brute Force":
        if "ftp" in s:
            return "FTP-Patator"
        if "ssh" in s:
            return "SSH-Patator"
    if super_class == "DoS":
        for name in ("hulk", "goldeneye", "slowloris", "slowhttptest"):
            if name in s:
                return f"DoS-{name}"
    return super_class


def build_windows(
    df: pd.DataFrame,
    window_size: int = 32,
    minority_stride: int = 16,
    minority_classes: tuple[str, ...] = ("Brute Force", "Bot/Web"),
) -> pd.DataFrame:
    """Homojen, tek sınıflı pencereler. Karışık etiket atılır.

    O(n) konumsal dilimler: ``row_indices`` sıfırdan başlayan iloc konumlarıdır.
    """
    cols = [
        "window_id",
        "src_ip",
        "super_class",
        "subtype",
        "t_start",
        "t_end",
        "flow_start",
        "flow_stop",
        "row_indices",
    ]
    if df.empty:
        return pd.DataFrame(columns=cols)

    work = df.reset_index(drop=True)
    src = work["Source IP"].to_numpy()
    labels = work["super_class"].to_numpy()
    raw_labels = (
        work["Label_raw"].to_numpy()
        if "Label_raw" in work.columns
        else work["super_class"].to_numpy()
    )
    subs = np.array(
        [_subtype_group(str(r), str(c)) for r, c in zip(raw_labels.tolist(), labels.tolist())],
        dtype=object,
    )
    ts = work["Timestamp"].to_numpy()
    n = len(work)
    change = np.ones(n, dtype=bool)
    change[1:] = (src[1:] != src[:-1]) | (labels[1:] != labels[:-1]) | (subs[1:] != subs[:-1])
    bounds = np.flatnonzero(change)
    ends = np.append(bounds[1:], n)

    allowed = set(MULTI_CLASSES) | {"Other"}
    records: list[dict] = []
    wid = 0
    for a, b in zip(bounds.tolist(), ends.tolist()):
        cls = str(labels[a])
        if cls not in allowed:
            continue
        length = b - a
        if length < window_size:
            continue
        stride = minority_stride if cls in minority_classes else window_size
        for start in range(a, b - window_size + 1, stride):
            stop = start + window_size
            sub = _subtype_group(str(raw_labels[start]), cls)
            records.append(
                {
                    "window_id": f"W{wid:06d}",
                    "src_ip": str(src[start]),
                    "super_class": cls,
                    "subtype": sub,
                    "t_start": ts[start],
                    "t_end": ts[stop - 1],
                    "flow_start": int(start),
                    "flow_stop": int(stop),
                    "row_indices": list(range(start, stop)),
                }
            )
            wid += 1
    return pd.DataFrame.from_records(records)


def split_by_src_ip(
    windows: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Sızıntısız hibrit grup bölmesi (%70 / %15 / %15).

    1) Yeterli bağımsız Source IP bulunan sınıflarda (n_ip >= 6 ve en büyük IP payı <= %50;
       ör. CICIDS2017 Benign >1300 IP ve sentetik fixture tüm sınıflar):
       Aynı Source IP tek bölmeye atomik atanır (pencere sayısı dengeli).
    2) CICIDS2017 test yatağında tek NAT güvenlik duvarı (172.16.0.1) arkasından gelen
       saldırı sınıflarında: her (src_ip, alt_saldırı) akış dizisi zaman sırasıyla
       %70 eğitim / %15 doğrulama / %15 test bloklarına ayrılır; bölme sınırlarında
       örtüşen pencereler atılarak kümeler arası ortak akış sayısı kesin olarak 0 tutulur.
    """
    if windows.empty:
        w = windows.copy()
        w["split"] = pd.Series(dtype=str)
        w["split_mode"] = pd.Series(dtype=str)
        return w

    rng = np.random.default_rng(seed)
    test_ratio = max(0.0, 1.0 - train_ratio - val_ratio)
    ratios = np.array([train_ratio, val_ratio, test_ratio], dtype=np.float64)
    split_names = ("train", "val", "test")

    kept_parts: list[pd.DataFrame] = []

    for cls, grp in windows.groupby("super_class", sort=False):
        grp = grp.copy()
        ip_counts = grp["src_ip"].value_counts()
        n_ips = len(ip_counts)
        max_share = float(ip_counts.iloc[0] / len(grp)) if len(grp) > 0 else 1.0

        if n_ips >= 6 and max_share <= 0.50:
            # Çoklu-kaynak sınıf: Source IP atomik, pencere ağırlıklı dengeli atama
            ip_df = ip_counts.rename_axis("src_ip").reset_index(name="n_win")
            ip_df["tie"] = rng.random(len(ip_df))
            ip_df = ip_df.sort_values(["n_win", "tie"], ascending=[False, True]).reset_index(drop=True)

            targets = ratios * float(len(grp))
            loads = np.zeros(3, dtype=np.float64)
            ip_to_split: dict[str, str] = {}
            for row in ip_df.itertuples(index=False):
                # Önce hiç örnek almamış bölmelere öncelik ver, sonra oransal açığa bak
                deficits = (targets - loads) / np.maximum(targets, 1.0)
                choice = int(np.argmax(deficits))
                ip_to_split[str(row.src_ip)] = split_names[choice]
                loads[choice] += float(row.n_win)

            grp["split"] = grp["src_ip"].map(ip_to_split)
            grp["split_mode"] = "src_ip_atomic"
            kept_parts.append(grp)
        else:
            # Tek-NAT / az-kaynaklı sınıf: her (src_ip, subtype) içinde kronolojik blok + sınır boşluğu
            sub_parts: list[pd.DataFrame] = []
            for _, sub in grp.groupby(["src_ip", "subtype"], sort=False):
                sub = sub.sort_values(["flow_start", "t_start"], kind="mergesort").reset_index(drop=True)
                m = len(sub)
                if m < 3:
                    sub["split"] = "train"
                    sub["split_mode"] = "chronological_block"
                    sub_parts.append(sub)
                    continue

                cut1 = max(1, int(round(m * train_ratio)))
                cut2 = max(cut1 + 1, int(round(m * (train_ratio + val_ratio))))
                if cut2 >= m:
                    cut2 = m - 1
                    cut1 = max(1, min(cut1, cut2 - 1))

                tr_part = sub.iloc[:cut1].copy()
                tr_part["split"] = "train"
                tr_max_flow = int(tr_part["flow_stop"].max())

                # Sınır muhafazası: train ile tek bir akış bile paylaşan pencereleri düşür
                va_cand = sub.iloc[cut1:cut2].copy()
                va_part = va_cand[va_cand["flow_start"] >= tr_max_flow].copy()
                if va_part.empty and len(sub.iloc[cut1:]) >= 2:
                    # Örtüşme yüzünden boşaldıysa bir sonraki örtüşmeyen pencereyi al
                    non_ov = sub.iloc[cut1:][sub.iloc[cut1:]["flow_start"] >= tr_max_flow]
                    if len(non_ov) >= 2:
                        va_part = non_ov.iloc[:1].copy()
                va_part["split"] = "val"
                va_max_flow = int(va_part["flow_stop"].max()) if not va_part.empty else tr_max_flow

                te_cand = sub.iloc[cut2:].copy()
                te_part = te_cand[te_cand["flow_start"] >= va_max_flow].copy()
                te_part["split"] = "test"

                merged = pd.concat([tr_part, va_part, te_part], ignore_index=True)
                merged["split_mode"] = "chronological_block"
                sub_parts.append(merged)

            kept_parts.append(pd.concat(sub_parts, ignore_index=True))

    out = pd.concat(kept_parts, ignore_index=True)
    return out


def cap_per_class(
    windows: pd.DataFrame,
    max_per_class: int,
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> pd.DataFrame:
    """Sınıf başına toplam pencere tavanını %70/%15/%15 bölme oranını koruyarak uygular."""
    if max_per_class is None or max_per_class <= 0:
        return windows

    cap_tr = max(1, int(round(max_per_class * train_ratio)))
    cap_va = max(1, int(round(max_per_class * val_ratio)))
    cap_te = max(1, max_per_class - cap_tr - cap_va)
    split_caps = {"train": cap_tr, "val": cap_va, "test": cap_te}

    keep: list[pd.DataFrame] = []
    for (_, sp), g in windows.groupby(["super_class", "split"], sort=False):
        limit = split_caps.get(str(sp), cap_te)
        if len(g) <= limit:
            keep.append(g)
            continue
        g = g.sort_values(["t_start", "flow_start"], kind="mergesort")
        idx = np.linspace(0, len(g) - 1, limit).round().astype(int)
        idx = np.unique(idx)
        keep.append(g.iloc[idx])
    return pd.concat(keep, ignore_index=True)


def verify_no_leakage(windows: pd.DataFrame) -> dict:
    """Akış ve grup düzeyinde veri sızıntısı olmadığını doğrular."""
    split_flows: dict[str, set[int]] = {"train": set(), "val": set(), "test": set()}
    for sp, grp in windows.groupby("split"):
        if str(sp) in split_flows and not grp.empty:
            arr = np.concatenate(grp["row_indices"].to_list())
            split_flows[str(sp)] = set(int(x) for x in arr.tolist())

    ov_tr_va = len(split_flows["train"] & split_flows["val"])
    ov_tr_te = len(split_flows["train"] & split_flows["test"])
    ov_va_te = len(split_flows["val"] & split_flows["test"])
    total_shared = ov_tr_va + ov_tr_te + ov_va_te
    if total_shared > 0:
        raise RuntimeError(f"Veri sızıntısı tespit edildi! Ortak akış sayısı: {total_shared}")

    ip_atomic_classes = (
        windows.loc[windows["split_mode"] == "src_ip_atomic", "super_class"].unique().tolist()
        if "split_mode" in windows.columns
        else []
    )
    shared_atomic_ips = 0
    for cls in ip_atomic_classes:
        sub = windows[windows["super_class"] == cls]
        ips_tr = set(sub.loc[sub["split"] == "train", "src_ip"])
        ips_va = set(sub.loc[sub["split"] == "val", "src_ip"])
        ips_te = set(sub.loc[sub["split"] == "test", "src_ip"])
        shared_atomic_ips += len(ips_tr & ips_va) + len(ips_tr & ips_te) + len(ips_va & ips_te)
    if shared_atomic_ips > 0:
        raise RuntimeError(f"IP-atomik sınıfta ortak Source IP tespit edildi: {shared_atomic_ips}")

    modes = (
        windows.groupby("super_class")["split_mode"].first().to_dict()
        if "split_mode" in windows.columns
        else {}
    )
    return {
        "shared_flows_train_val": ov_tr_va,
        "shared_flows_train_test": ov_tr_te,
        "shared_flows_val_test": ov_va_te,
        "shared_atomic_src_ips": shared_atomic_ips,
        "split_mode_by_class": modes,
        "leakage_free": True,
    }
