from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import time
from pathlib import Path

# PyCharm yeşil üçgen / `python src/pipeline.py`: __package__ boş kalır ve
# `from .baselines import ...` ImportError verir. kod/ kökünü path'e alıp
# paketi yükle; `python run_pipeline.py` ve `python -m src.pipeline` etkilenmez.
if __package__ in (None, ""):
    _kod_root = Path(__file__).resolve().parent.parent
    _kod_s = str(_kod_root)
    if _kod_s not in sys.path:
        sys.path.insert(0, _kod_s)
    __package__ = "src"
    if "src" not in sys.modules:
        import src as _src_pkg  # noqa: F401

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Dataset, TensorDataset

from .baselines import fit_rf, fit_xgb
from .columns import ALL_IMAGE_FEATURES, BINARY_CLASSES, GAF_FEATURE_DEFAULT, MULTI_CLASSES
from .dataset import WindowImageDataset
from .evaluate import binary_metrics, multiclass_metrics, timed_predict
from .fixture import generate_fixture
from .images_gaf import gaf_raw, gramian_angular_field_batch
from .images_rgb import rgb_from_blocks
from .images_rp import recurrence_plot_batch
from .models_cnn import SmallCNN
from .models_fusion import FusionNet
from .paths import (
    CONFIGS,
    DATA_FIXTURE,
    DATA_PROCESSED,
    DATA_RAW,
    FIGURES,
    KOD_ROOT,
    SEKILLER,
    TABLES,
    ensure_dirs,
)
from .plots import save_architecture_diagrams, save_confusion, save_three_views, save_weights
from .preprocess import clean_flows, load_flow_csvs
from .train import set_seed, train_torch
from .windows import build_windows, cap_per_class, split_by_src_ip, verify_no_leakage


class _OneView(Dataset):
    def __init__(self, base: WindowImageDataset, view: str):
        self.base = base
        self.view = view

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        rgb, gaf, rp, y = self.base[i]
        if self.view == "rgb":
            return rgb, y
        if self.view == "gaf":
            return gaf, y
        return rp, y


def resolve_config_path(path: Path | None) -> Path | None:
    """cwd src/ olsa da kod/configs altındaki YAML bulunur (PyCharm)."""
    if path is None:
        return None
    p = Path(path)
    for candidate in (p, KOD_ROOT / p, CONFIGS / p.name):
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"Yapılandırma yok: {path} (çalışma dizini={Path.cwd()}, kod={KOD_ROOT})"
    )


def load_config(path: Path | None) -> dict:
    cfg_path = resolve_config_path(path) if path is not None else (CONFIGS / "default.yaml")
    with open(cfg_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Proje1a RGB/GAF/RP + CNN + füzyon boru hattı")
    p.add_argument(
        "--source",
        choices=("auto", "fixture", "cicids2017"),
        default="auto",
        help="auto: data/raw CSV varsa CICIDS2017, yoksa sentetik fixture",
    )
    p.add_argument(
        "--config",
        type=Path,
        default=None,
        help="YAML yapılandırma (varsayılan configs/default.yaml)",
    )
    args = p.parse_args(argv)
    if args.config is not None:
        args.config = resolve_config_path(args.config)
    return args


def find_raw_csvs(raw_dir: Path) -> list[Path]:
    if not raw_dir.exists():
        return []
    files = sorted(raw_dir.rglob("*.csv"))
    return [p for p in files if p.stat().st_size > 0]


def _self_check_gaf() -> dict:
    x = np.array([0.0, 0.5, 1.0])
    g = gaf_raw(x)
    phi = np.arccos(np.clip(2 * x - 1, -1, 1))
    expected = np.cos(phi[:, None] + phi[None, :])
    err = float(np.max(np.abs(g - expected)))
    return {"gaf_max_abs_error": err, "ok": err < 1e-6}


def _minmax(train_flows: pd.DataFrame) -> tuple[dict[str, float], dict[str, float]]:
    mins, maxs = {}, {}
    for f in ALL_IMAGE_FEATURES:
        mins[f] = float(train_flows[f].min())
        maxs[f] = float(train_flows[f].max())
    return mins, maxs


def _scale_series(values: np.ndarray, lo: float, hi: float) -> np.ndarray:
    if hi <= lo:
        return np.zeros_like(values, dtype=np.float64)
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0)


def _window_index_matrix(windows: pd.DataFrame) -> np.ndarray:
    return np.asarray(windows["row_indices"].to_list(), dtype=np.int64)


def build_all_images(df, windows, mins, maxs, gaf_feature, eps, image_size=32):
    idx = _window_index_matrix(windows)
    feat = df[ALL_IMAGE_FEATURES].to_numpy(dtype=np.float64)
    block = feat[idx]

    t0 = time.perf_counter()
    rgb = rgb_from_blocks(block, ALL_IMAGE_FEATURES, mins, maxs, image_size)
    rgb_sec = time.perf_counter() - t0

    lo, hi = mins[gaf_feature], maxs[gaf_feature]
    t1 = time.perf_counter()
    series = _scale_series(df[gaf_feature].to_numpy(dtype=np.float64)[idx], lo, hi)
    gaf = gramian_angular_field_batch(series)
    gaf_sec = time.perf_counter() - t1

    t2 = time.perf_counter()
    series_rp = _scale_series(df[gaf_feature].to_numpy(dtype=np.float64)[idx], lo, hi)
    rp = recurrence_plot_batch(series_rp, eps)
    rp_sec = time.perf_counter() - t2

    mu = np.nanmean(block, axis=1)
    sd = np.nanstd(block, axis=1)
    stats = np.concatenate([mu, sd], axis=1).astype(np.float32)

    img_times = {
        "rgb_total": rgb_sec,
        "gaf_total": gaf_sec,
        "rp_total": rp_sec,
        "all_total": rgb_sec + gaf_sec + rp_sec,
    }
    return rgb, gaf, rp, stats, img_times


def _loader(ds, batch, shuffle):
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=0)


@torch.no_grad()
def _predict_cnn(model, ds, view, device, batch):
    model.eval()
    loader = _loader(_OneView(ds, view), batch, False)
    preds = []
    for x, _ in loader:
        preds.append(model(x.to(device)).argmax(1).cpu().numpy())
    return np.concatenate(preds)


@torch.no_grad()
def _predict_fusion(model, ds, device, batch, drop=None):
    model.eval()
    loader = _loader(ds, batch, False)
    preds, weights = [], []
    for rgb, gaf, rp, _ in loader:
        logits, w = model(rgb.to(device), gaf.to(device), rp.to(device), drop=drop)
        preds.append(logits.argmax(1).cpu().numpy())
        if w is not None:
            weights.append(w.cpu().numpy())
    wcat = np.concatenate(weights) if weights else None
    return np.concatenate(preds), wcat


def main(source: str = "auto", config_path: Path | None = None) -> dict:
    t_pipeline_start = time.perf_counter()
    ensure_dirs()
    cfg = load_config(config_path)
    seed = int(cfg["seed"])
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gaf_feature = cfg.get("gaf_feature", GAF_FEATURE_DEFAULT)

    raw = find_raw_csvs(DATA_RAW)
    if source == "auto":
        source = "cicids2017" if raw else "fixture"
    if source == "cicids2017" and not raw:
        raise FileNotFoundError(
            "data/raw içinde CSV yok. CICIDS2017 Generated Labelled Flows dosyalarını "
            "oraya koyun veya --source fixture kullanın."
        )

    if source == "fixture":
        fx = cfg.get("fixture", {})
        df_raw = generate_fixture(
            n_ips_per_class=int(fx.get("n_ips_per_class", 15)),
            flows_per_ip=int(fx.get("flows_per_ip", 128)),
            seed=seed,
            out_csv=DATA_FIXTURE / "cicflowmeter_schema_fixture.csv",
        )
        data_note = (
            "SENTETİK FİXTURE (CICFlowMeter şeması). CICIDS2017 üzerinde ölçülmüş sonuç değildir."
        )
        data_tag = "fixture"
    else:
        df_raw = load_flow_csvs(raw)
        data_note = "CICIDS2017 Generated Labelled Flows (8 gün CSV, data/raw)."
        data_tag = "cicids2017"

    df, clean_info = clean_flows(df_raw)
    df = df.reset_index(drop=True)
    minority_stride = int(
        cfg.get("minority_stride", cfg.get("fixture", {}).get("minority_stride", 16))
    )
    windows = build_windows(
        df,
        window_size=int(cfg["window_size"]),
        minority_stride=minority_stride,
    )
    if windows.empty:
        raise RuntimeError("Hiç pencere üretilemedi. window_size veya veri yetersiz.")

    train_ratio = float(cfg["train_ratio"])
    val_ratio = float(cfg["val_ratio"])
    windows = split_by_src_ip(windows, train_ratio, val_ratio, seed)
    n_windows_before_cap = (
        windows.groupby(["super_class", "split"]).size().unstack(fill_value=0).to_dict()
    )
    windows = cap_per_class(
        windows,
        int(cfg.get("max_windows_per_class", 0) or 0),
        seed,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
    )
    windows = windows.reset_index(drop=True)
    leakage_audit = verify_no_leakage(windows)

    # Sıkı ön işleme sırası: Min-Max YALNIZ eğitim pencerelerindeki akışlardan öğrenilir
    train_pos = np.unique(
        np.concatenate(windows.loc[windows["split"] == "train", "row_indices"].to_list())
    )
    mins, maxs = _minmax(df.iloc[train_pos])

    batch = int(cfg["batch_size"])
    epochs = int(cfg["epochs"])
    patience = int(cfg["patience"])
    lr = float(cfg["learning_rate"])
    wd = float(cfg["weight_decay"])

    # RP eps seçimi: doğrulama kümesinde RP + SmallCNN Macro F1 ızgara araması
    eps_grid = list(cfg.get("rp_eps_grid", [0.10]))
    chosen_eps = float(cfg.get("rp_eps_fallback", 0.10))
    eps_scores = {}
    if cfg.get("tune_eps", True) and len(eps_grid) > 1:
        tune_ep = int(cfg.get("tune_eps_epochs", min(12, epochs)))
        y_bin_all = (windows["super_class"].to_numpy() != "Benign").astype(np.int64)
        tr_idx = np.where(windows["split"].to_numpy() == "train")[0]
        va_idx = np.where(windows["split"].to_numpy() == "val")[0]
        lo, hi = mins[gaf_feature], maxs[gaf_feature]
        widx = _window_index_matrix(windows)
        series = _scale_series(df[gaf_feature].to_numpy(dtype=np.float64)[widx], lo, hi)
        for eps in eps_grid:
            set_seed(seed)
            rp_cand = recurrence_plot_batch(series, float(eps))[:, None, :, :]
            tr_ds = TensorDataset(
                torch.from_numpy(rp_cand[tr_idx]),
                torch.from_numpy(y_bin_all[tr_idx]),
            )
            va_ds = TensorDataset(
                torch.from_numpy(rp_cand[va_idx]),
                torch.from_numpy(y_bin_all[va_idx]),
            )
            probe_cnn = SmallCNN(1, 2)
            probe_info = train_torch(
                probe_cnn,
                _loader(tr_ds, batch, True),
                _loader(va_ds, batch, False),
                y_bin_all[tr_idx],
                2,
                tune_ep,
                lr,
                wd,
                max(4, patience),
                device,
                fusion=False,
            )
            eps_scores[str(eps)] = float(probe_info["best_val_macro_f1"])
        chosen_eps = float(max(eps_grid, key=lambda e: eps_scores[str(e)]))
        set_seed(seed)

    rgb, gaf, rp, stats, img_times = build_all_images(
        df, windows, mins, maxs, gaf_feature, chosen_eps, int(cfg["image_size"])
    )
    n_total_win = max(len(windows), 1)
    per_win_rgb = img_times["rgb_total"] / n_total_win
    per_win_gaf = img_times["gaf_total"] / n_total_win
    per_win_rp = img_times["rp_total"] / n_total_win
    per_win_all = img_times["all_total"] / n_total_win

    y_bin = (windows["super_class"].to_numpy() != "Benign").astype(np.int64)
    cls_to_i = {c: i for i, c in enumerate(MULTI_CLASSES)}
    multi_mask = windows["super_class"].isin(MULTI_CLASSES).to_numpy()
    y_multi = np.array([cls_to_i.get(c, -1) for c in windows["super_class"]], dtype=np.int64)

    splits = windows["split"].to_numpy()
    idx = {k: np.where(splits == k)[0] for k in ("train", "val", "test")}
    idx_m = {k: np.where((splits == k) & multi_mask)[0] for k in ("train", "val", "test")}

    def make_ds(indices, y):
        return WindowImageDataset(rgb[indices], gaf[indices], rp[indices], y[indices])

    results = {
        "data_source": data_tag,
        "data_note": data_note,
        "seed": seed,
        "device": str(device),
        "hyperparameters": {
            "window_size": int(cfg["window_size"]),
            "minority_stride": minority_stride,
            "image_size": int(cfg["image_size"]),
            "batch_size": batch,
            "epochs": epochs,
            "patience": patience,
            "learning_rate": lr,
            "weight_decay": wd,
            "rf_trees": int(cfg["rf_trees"]),
            "xgb_rounds": int(cfg["xgb_rounds"]),
            "max_windows_per_class": int(cfg.get("max_windows_per_class", 0) or 0),
        },
        "gaf_self_check": _self_check_gaf(),
        "clean": clean_info,
        "leakage_audit": leakage_audit,
        "n_windows_before_cap": n_windows_before_cap,
        "n_windows": {k: int((splits == k).sum()) for k in ("train", "val", "test")},
        "n_windows_by_class": windows.groupby(["super_class", "split"]).size().unstack(fill_value=0).to_dict(),
        "chosen_rp_eps": chosen_eps,
        "rp_eps_val_macro_f1": eps_scores,
        "image_transform_seconds": {
            "rgb_total": img_times["rgb_total"],
            "gaf_total": img_times["gaf_total"],
            "rp_total": img_times["rp_total"],
            "all_total": img_times["all_total"],
            "rgb_per_window": per_win_rgb,
            "gaf_per_window": per_win_gaf,
            "rp_per_window": per_win_rp,
            "all_per_window": per_win_all,
        },
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
    }

    windows.drop(columns=["row_indices"]).to_csv(DATA_PROCESSED / "windows_meta.csv", index=False)
    pd.Series(mins, name="min").to_csv(DATA_PROCESSED / "scaler_min.csv")
    pd.Series(maxs, name="max").to_csv(DATA_PROCESSED / "scaler_max.csv")

    timings = {}
    binary_table = {}
    multi_table = {}

    # --- taban çizgileri (RF, XGBoost) ---
    for task, y, idc, names in (
        ("binary", y_bin, idx, BINARY_CLASSES),
        ("multiclass", y_multi, idx_m, MULTI_CLASSES),
    ):
        xtr, ytr = stats[idc["train"]], y[idc["train"]]
        xva, yva = stats[idc["val"]], y[idc["val"]]
        xte, yte = stats[idc["test"]], y[idc["test"]]
        ncl = 2 if task == "binary" else 6
        rf, rf_info = fit_rf(xtr, ytr, xva, yva, int(cfg["rf_trees"]), seed)
        xgb, xgb_info = fit_xgb(
            xtr, ytr, xva, yva, ncl, int(cfg["xgb_rounds"]), int(cfg["xgb_max_depth"]),
            float(cfg["xgb_learning_rate"]), seed,
        )
        for name, clf, info in (("Random Forest", rf, rf_info), ("XGBoost", xgb, xgb_info)):
            pred, ms = timed_predict(lambda c=clf: c.predict(xte), len(yte))
            if task == "binary":
                m = binary_metrics(yte, pred)
                binary_table[name] = m
            else:
                m = multiclass_metrics(yte, pred, names)
                multi_table[name] = m
            timings.setdefault(name, {})
            timings[name][task] = {
                "train_seconds": info["train_seconds"],
                "predict_ms_per_window": ms,
                "image_seconds_per_window": 0.0,
            }

    # --- tekli CNN ---
    def train_single(view: str, in_ch: int, indices: dict, y: np.ndarray, n_classes: int):
        set_seed(seed)
        tr, va, te = make_ds(indices["train"], y), make_ds(indices["val"], y), make_ds(indices["test"], y)
        model = SmallCNN(in_ch, n_classes)
        info = train_torch(
            model,
            _loader(_OneView(tr, view), batch, True),
            _loader(_OneView(va, view), batch, False),
            y[indices["train"]],
            n_classes,
            epochs, lr, wd, patience, device, fusion=False,
        )
        pred, ms = timed_predict(
            lambda: _predict_cnn(model, te, view, device, batch), len(indices["test"])
        )
        return model, pred, info, ms

    view_meta = [
        ("RGB + CNN", "rgb", 3, per_win_rgb),
        ("GAF + CNN", "gaf", 1, per_win_gaf),
        ("RP + CNN", "rp", 1, per_win_rp),
    ]
    cnn_bin_models = {}
    for label, view, ch, p_img in view_meta:
        model, pred, info, ms = train_single(view, ch, idx, y_bin, 2)
        cnn_bin_models[label] = model
        binary_table[label] = binary_metrics(y_bin[idx["test"]], pred)
        timings[label] = {
            "binary": {
                "train_seconds": info["train_seconds"],
                "predict_ms_per_window": ms,
                "image_seconds_per_window": p_img,
                "epochs_run": info["epochs_run"],
                "best_val_macro_f1": info["best_val_macro_f1"],
            }
        }

    cnn_multi_models = {}
    for label, view, ch, p_img in view_meta:
        model, pred, info, ms = train_single(view, ch, idx_m, y_multi, 6)
        cnn_multi_models[label] = model
        multi_table[label] = multiclass_metrics(y_multi[idx_m["test"]], pred, MULTI_CLASSES)
        timings[label]["multiclass"] = {
            "train_seconds": info["train_seconds"],
            "predict_ms_per_window": ms,
            "image_seconds_per_window": p_img,
            "epochs_run": info["epochs_run"],
            "best_val_macro_f1": info["best_val_macro_f1"],
        }

    # --- füzyon modelleri ---
    fusion_bin = {}
    fusion_multi = {}
    adaptive_bin = None
    adaptive_multi = None
    adaptive_w_multi = None
    for mode, label in (
        ("concat", "Concatenation Fusion"),
        ("equal", "Equal Weight Fusion"),
        ("adaptive", "Adaptive Fusion"),
    ):
        set_seed(seed)
        tr, va, te = make_ds(idx["train"], y_bin), make_ds(idx["val"], y_bin), make_ds(idx["test"], y_bin)
        model = FusionNet(2, mode)
        info = train_torch(
            model, _loader(tr, batch, True), _loader(va, batch, False),
            y_bin[idx["train"]], 2, epochs, lr, wd, patience, device, fusion=True,
        )
        pred, ms = timed_predict(lambda m=model, d=te: _predict_fusion(m, d, device, batch)[0], len(idx["test"]))
        binary_table[label] = binary_metrics(y_bin[idx["test"]], pred)
        timings[label] = {
            "binary": {
                "train_seconds": info["train_seconds"],
                "predict_ms_per_window": ms,
                "image_seconds_per_window": per_win_all,
                "epochs_run": info["epochs_run"],
                "best_val_macro_f1": info["best_val_macro_f1"],
            }
        }
        fusion_bin[label] = model
        if mode == "adaptive":
            adaptive_bin = model

        set_seed(seed)
        tr, va, te = make_ds(idx_m["train"], y_multi), make_ds(idx_m["val"], y_multi), make_ds(idx_m["test"], y_multi)
        model = FusionNet(6, mode)
        info = train_torch(
            model, _loader(tr, batch, True), _loader(va, batch, False),
            y_multi[idx_m["train"]], 6, epochs, lr, wd, patience, device, fusion=True,
        )
        pred, w = _predict_fusion(model, te, device, batch)
        _, ms = timed_predict(lambda m=model, d=te: _predict_fusion(m, d, device, batch)[0], len(idx_m["test"]))
        multi_table[label] = multiclass_metrics(y_multi[idx_m["test"]], pred, MULTI_CLASSES)
        timings[label]["multiclass"] = {
            "train_seconds": info["train_seconds"],
            "predict_ms_per_window": ms,
            "image_seconds_per_window": per_win_all,
            "epochs_run": info["epochs_run"],
            "best_val_macro_f1": info["best_val_macro_f1"],
        }
        fusion_multi[label] = model
        if mode == "adaptive":
            adaptive_multi = model
            adaptive_w_multi = w

    # --- kol çıkarma (ablation) ---
    te_b = make_ds(idx["test"], y_bin)
    te_m = make_ds(idx_m["test"], y_multi)
    drop_map = {
        ("Evet", "Hayır", "Hayır"): {"gaf", "rp"},
        ("Hayır", "Evet", "Hayır"): {"rgb", "rp"},
        ("Hayır", "Hayır", "Evet"): {"rgb", "gaf"},
        ("Evet", "Evet", "Hayır"): {"rp"},
        ("Evet", "Hayır", "Evet"): {"gaf"},
        ("Hayır", "Evet", "Evet"): {"rgb"},
        ("Evet", "Evet", "Evet"): None,
    }
    ablation_rows = []
    for flags, drop in drop_map.items():
        pred_b, _ = _predict_fusion(adaptive_bin, te_b, device, batch, drop=drop)
        mb = binary_metrics(y_bin[idx["test"]], pred_b)
        pred_m, _ = _predict_fusion(adaptive_multi, te_m, device, batch, drop=drop)
        mm = multiclass_metrics(y_multi[idx_m["test"]], pred_m, MULTI_CLASSES)
        ablation_rows.append({
            "RGB": flags[0],
            "GAF": flags[1],
            "RP": flags[2],
            "İkili Macro F1": mb["macro_f1"],
            "Çok Sınıflı Macro F1": mm["macro_f1"],
            "Macro F1": mm["macro_f1"],
        })

    # --- sınıf bazlı adaptif ağırlık analizi ---
    weight_rows = []
    yte_m = y_multi[idx_m["test"]]
    if adaptive_w_multi is not None:
        for i, name in enumerate(MULTI_CLASSES):
            mask = yte_m == i
            if mask.any():
                mean_w = adaptive_w_multi[mask].mean(axis=0)
            else:
                mean_w = np.array([np.nan, np.nan, np.nan])
            weight_rows.append({
                "Trafik türü": name,
                "Test pencere sayısı": int(mask.sum()),
                "RGB ağırlığı": float(mean_w[0]),
                "GAF ağırlığı": float(mean_w[1]),
                "RP ağırlığı": float(mean_w[2]),
            })

    # --- tablolar ---
    def bin_row(name):
        m = binary_table[name]
        return {
            "Yöntem": name,
            "Accuracy": m["accuracy"],
            "Precision": m["precision"],
            "Recall": m["recall"],
            "F1_saldiri": m["f1_attack"],
            "Macro F1": m["macro_f1"],
            "FPR": m.get("fpr"),
        }

    def multi_row(name):
        m = multi_table[name]
        row = {"Yöntem": name, "Accuracy": m["accuracy"], "Macro F1": m["macro_f1"]}
        for c in MULTI_CLASSES:
            row[f"{c} F1"] = m["per_class_f1"][c]
        return row

    tab7 = pd.DataFrame([bin_row(n) for n in ("RGB + CNN", "GAF + CNN", "RP + CNN")])
    tab8 = pd.DataFrame([multi_row(n) for n in ("RGB + CNN", "GAF + CNN", "RP + CNN")])
    tab9 = pd.DataFrame([bin_row(n) for n in ("Concatenation Fusion", "Equal Weight Fusion", "Adaptive Fusion")])
    tab9b = pd.DataFrame([multi_row(n) for n in ("Concatenation Fusion", "Equal Weight Fusion", "Adaptive Fusion")])

    best_single = max(("RGB + CNN", "GAF + CNN", "RP + CNN"), key=lambda n: binary_table[n]["macro_f1"])
    best_single_multi = max(("RGB + CNN", "GAF + CNN", "RP + CNN"), key=lambda n: multi_table[n]["macro_f1"])
    tab10 = pd.DataFrame([
        {
            "Yöntem": f"En başarılı tek görüntü ({best_single})" if n == best_single else n,
            "Accuracy": binary_table[n]["accuracy"],
            "Macro F1": binary_table[n]["macro_f1"],
            "F1_saldiri": binary_table[n]["f1_attack"],
            "Yanlış pozitif oranı": binary_table[n]["fpr"],
            "Çok sınıflı Macro F1": multi_table[n]["macro_f1"],
        }
        for n in ("Random Forest", "XGBoost", best_single, "Adaptive Fusion")
    ])
    tab10b = pd.DataFrame([multi_row(n) for n in ("Random Forest", "XGBoost", best_single_multi, "Adaptive Fusion")])
    tab11 = pd.DataFrame(ablation_rows)
    tab12 = pd.DataFrame(weight_rows)

    def timing_row(name):
        tb = timings[name].get("binary", {})
        tm = timings[name].get("multiclass", {})
        return {
            "Yöntem": name,
            "Görüntü dönüşüm süresi (ms/pencere)": 1000.0 * float(tb.get("image_seconds_per_window", 0.0)),
            "Görüntü dönüşüm süresi (s/pencere)": float(tb.get("image_seconds_per_window", 0.0)),
            "Eğitim süresi ikili (s)": tb.get("train_seconds"),
            "Eğitim süresi çok sınıflı (s)": tm.get("train_seconds"),
            "Tahmin ikili (ms/pencere)": tb.get("predict_ms_per_window"),
            "Tahmin çok sınıflı (ms/pencere)": tm.get("predict_ms_per_window"),
        }

    tab13 = pd.DataFrame([timing_row(n) for n in ("RGB + CNN", "GAF + CNN", "RP + CNN", "Concatenation Fusion", "Equal Weight Fusion", "Adaptive Fusion", "Random Forest", "XGBoost")])

    for name, tdf in {
        "tablo7_tekli_ikili.csv": tab7,
        "tablo8_tekli_coksinif.csv": tab8,
        "tablo9_fuzyon_ikili.csv": tab9,
        "tablo9b_fuzyon_coksinif.csv": tab9b,
        "tablo10_geleneksel.csv": tab10,
        "tablo10b_geleneksel_coksinif.csv": tab10b,
        "tablo11_ablation.csv": tab11,
        "tablo12_agirliklar.csv": tab12,
        "tablo13_sureler.csv": tab13,
    }.items():
        tdf.to_csv(TABLES / name, index=False, float_format="%.6f")

    # --- şekiller (Şekil 1-8 + Şekil 9-11) ---
    save_architecture_diagrams([FIGURES, SEKILLER], chosen_eps=chosen_eps)

    cm_bin = np.array(binary_table["Adaptive Fusion"]["confusion_matrix"])
    cm_multi = np.array(multi_table["Adaptive Fusion"]["confusion_matrix"])
    save_confusion(
        cm_bin,
        BINARY_CLASSES,
        f"Şekil 9. Önerilen Adaptive Fusion test kümesi karışıklık matrisleri ({data_tag.upper()})",
        FIGURES / "sekil-09-karmasiklik.png",
        cm_multi=cm_multi,
        labels_multi=MULTI_CLASSES,
    )

    samples = []
    for cls in MULTI_CLASSES:
        hit = windows[(windows["super_class"] == cls) & (windows["split"] == "test")]
        if hit.empty:
            hit = windows[windows["super_class"] == cls]
        if hit.empty:
            continue
        if cls == "Benign":
            lan_hit = hit[hit["src_ip"].str.startswith("192.168.10.")]
            if not lan_hit.empty:
                hit = lan_hit
        r = hit.iloc[len(hit) // 2]
        i = int(np.where(windows["window_id"].to_numpy() == r.window_id)[0][0])
        sub_txt = f" ({r.subtype})" if getattr(r, "subtype", cls) != cls else ""
        samples.append({
            "rgb": rgb[i],
            "gaf": gaf[i],
            "rp": rp[i],
            "label": f"{cls}{sub_txt}\n{r.window_id}",
            "caption": f"Kaynak IP: {r.src_ip}  |  Başlangıç: {r.t_start}",
        })
    save_three_views(
        samples,
        FIGURES / "sekil-10-uc-temsil.png",
        f"Şekil 10. Test kümesi gerçek pencerelerinin RGB, GAF ve RP görüntü temsilleri ({data_tag.upper()}, {gaf_feature})",
    )

    if weight_rows:
        wmat = np.array(
            [[r["RGB ağırlığı"], r["GAF ağırlığı"], r["RP ağırlığı"]] for r in weight_rows],
            dtype=float,
        )
        save_weights(
            MULTI_CLASSES,
            np.nan_to_num(wmat),
            FIGURES / "sekil-11-agirlik.png",
            f"Şekil 11. Test kümesinde sınıf bazlı ortalama adaptif füzyon ağırlıkları ({data_tag.upper()})",
        )

    for fname in ("sekil-09-karmasiklik.png", "sekil-10-uc-temsil.png", "sekil-11-agirlik.png"):
        if (FIGURES / fname).exists():
            shutil.copy2(FIGURES / fname, SEKILLER / fname)

    total_wall = time.perf_counter() - t_pipeline_start
    results["best_single_binary"] = best_single
    results["best_single_multiclass"] = best_single_multi
    results["binary"] = binary_table
    results["multiclass"] = multi_table
    results["ablation"] = ablation_rows
    results["fusion_weights"] = weight_rows
    results["timings"] = timings
    results["n_flows_clean"] = int(len(df))
    results["n_windows_total"] = int(len(windows))
    results["wall_clock_seconds"] = total_wall

    (TABLES / "run_summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps({
        "data_source": data_tag,
        "n_windows": results["n_windows"],
        "n_windows_by_class": results["n_windows_by_class"],
        "leakage_free": leakage_audit["leakage_free"],
        "chosen_rp_eps": chosen_eps,
        "best_single_binary": best_single,
        "adaptive_binary_macro_f1": binary_table["Adaptive Fusion"]["macro_f1"],
        "adaptive_multi_macro_f1": multi_table["Adaptive Fusion"]["macro_f1"],
        "rf_binary_macro_f1": binary_table["Random Forest"]["macro_f1"],
        "wall_clock_seconds": round(total_wall, 2),
    }, ensure_ascii=False, indent=2))
    return results


if __name__ == "__main__":
    _args = parse_args()
    main(source=_args.source, config_path=_args.config)
