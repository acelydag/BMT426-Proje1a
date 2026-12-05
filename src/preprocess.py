from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .columns import ALL_IMAGE_FEATURES, normalize_label, resolve_column, strip_columns


def _read_csv(path: Path) -> pd.DataFrame:
    """CICIDS2017 Thursday WebAttacks often uses cp1252 (byte 0x96 = en dash), not UTF-8."""
    kwargs = {"low_memory": False}
    last_err: Exception | None = None
    for encoding in ("utf-8", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, encoding=encoding, **kwargs)
        except UnicodeDecodeError as exc:
            last_err = exc
            continue
    try:
        return pd.read_csv(path, encoding="utf-8", encoding_errors="replace", **kwargs)
    except TypeError:
        # eski pandas: encoding_errors yok
        pass
    if last_err is not None:
        raise last_err
    return pd.read_csv(path, encoding="latin-1", **kwargs)


def load_flow_csvs(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for p in paths:
        df = _read_csv(p)
        df.columns = strip_columns(df.columns)
        frames.append(df)
    if not frames:
        raise FileNotFoundError("CSV bulunamadı.")
    return pd.concat(frames, ignore_index=True)


def clean_flows(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    info: dict = {"n_raw_rows": int(len(df))}
    df = df.copy()
    df.columns = strip_columns(df.columns)

    # CICIDS2017 Thursday-Morning-WebAttacks sonunda 288 602 tamamen boş satır vardır.
    blank_mask = df.isna().all(axis=1)
    n_blank = int(blank_mask.sum())
    if n_blank > 0:
        df = df.loc[~blank_mask].reset_index(drop=True)
    info["dropped_blank_rows"] = n_blank
    info["n_raw"] = int(len(df))

    src = resolve_column(df, "Source IP")
    ts = resolve_column(df, "Timestamp")
    lab = resolve_column(df, "Label")
    if lab is None:
        raise ValueError("Label sütunu yok.")
    if src is None:
        # MachineLearningCSV: IP yoksa sahte grup (sızıntısız değil; raporda uyarılır)
        df["Source IP"] = [f"missing-{i // 512}" for i in range(len(df))]
        info["synthetic_src_ip"] = True
        src = "Source IP"
    else:
        info["synthetic_src_ip"] = False
        if src != "Source IP":
            df = df.rename(columns={src: "Source IP"})
            src = "Source IP"

    if ts is None:
        df["Timestamp"] = pd.to_datetime(np.arange(len(df)), unit="s", origin="2017-07-03")
        info["synthetic_timestamp"] = True
        info["afternoon_12h_adjusted"] = 0
    else:
        info["synthetic_timestamp"] = False
        # CICIDS2017 Monday saniyeli (%d/%m/%Y %H:%M:%S), diğer günler saniyesiz (%d/%m/%Y %H:%M)
        parsed = pd.to_datetime(df[ts], errors="coerce", dayfirst=True, format="mixed")
        if parsed.isna().mean() > 0.5:
            parsed = pd.to_datetime(df[ts], errors="coerce", format="mixed")
        # CICIDS2017 WorkingHours öğleden sonra kayıtları (01:00-07:59) AM/PM olmadan 12-saat
        # biçiminde yazılmıştır; gerçek zaman sırasını korumak için +12 saat eklenir.
        pm_mask = (
            parsed.notna()
            & (parsed.dt.year == 2017)
            & (parsed.dt.month == 7)
            & (parsed.dt.hour >= 1)
            & (parsed.dt.hour <= 7)
        )
        info["afternoon_12h_adjusted"] = int(pm_mask.sum())
        if pm_mask.any():
            parsed = parsed.where(~pm_mask, parsed + pd.Timedelta(hours=12))
        df["Timestamp"] = parsed

    df["Label_raw"] = df[lab].astype(str).str.replace("\xa0", " ", regex=False).str.strip()
    df["super_class"] = df["Label_raw"].map(normalize_label)

    numeric_needed = list(ALL_IMAGE_FEATURES)
    resolved = {}
    for feat in numeric_needed:
        col = resolve_column(df, feat)
        if col is None:
            df[feat] = 0.0
            resolved[feat] = None
        elif col != feat:
            df[feat] = pd.to_numeric(df[col], errors="coerce")
            resolved[feat] = col
        else:
            df[feat] = pd.to_numeric(df[feat], errors="coerce")
            resolved[feat] = feat
    info["resolved_features"] = resolved

    n_before = len(df)
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["Timestamp", "Source IP", "super_class"] + ALL_IMAGE_FEATURES)
    info["dropped_nan_inf"] = int(n_before - len(df))

    n_before = len(df)
    subset = ["Source IP", "Timestamp"] + ALL_IMAGE_FEATURES + ["Label_raw"]
    df = df.drop_duplicates(subset=subset)
    info["dropped_duplicates"] = int(n_before - len(df))

    # mergesort ile aynı dakika/saniye içindeki orijinal PCAP paket sırası korunur
    df = df.sort_values(["Source IP", "Timestamp"], kind="mergesort").reset_index(drop=True)
    info["n_clean"] = int(len(df))
    info["class_counts_flow"] = df["super_class"].value_counts().to_dict()
    info["raw_label_counts_flow"] = df["Label_raw"].value_counts().to_dict()
    return df, info
