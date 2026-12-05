from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from .images_gaf import gaf_raw
from .images_rp import recurrence_plot


def _box(ax, x, y, w, h, text, fc="#EBF3FA", ec="#1F4E79", fontsize=9, bold=False):
    patch = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.5,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color="#1A1A1A",
    )


def _arrow(ax, x0, y0, x1, y1, color="#1F4E79"):
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>", lw=1.6, color=color, mutation_scale=13),
    )


def save_architecture_diagrams(out_dirs: list[Path], chosen_eps: float = 0.10) -> None:
    """Şekil 1–8 şematik diyagramlarını temiz, çakışmasız ve yüksek çözünürlükte üretir."""

    def _emit(fig, filename: str):
        for d in out_dirs:
            d.mkdir(parents=True, exist_ok=True)
            fig.savefig(d / filename, dpi=180, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    # Şekil 1: Genel iş akışı
    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.0)
    ax.axis("off")
    ax.text(5.25, 3.72, "Şekil 1. Çoklu görüntü dönüşümü ve adaptif füzyon genel iş akışı", ha="center", fontsize=11, fontweight="bold")
    ax.text(5.25, 3.40, "Her 32'lik tek sınıflı pencereye tekil window_id verilir; RGB, GAF, RP ve etiket aynı kimlikle eşlenir.", ha="center", fontsize=8.5, color="#444444")
    _box(ax, 0.2, 1.25, 1.65, 1.3, "CICIDS2017\nZaman Sıralı\nAkış Kayıtları", fc="#F4F6F8")
    _box(ax, 2.15, 1.25, 1.75, 1.3, "Ön İşleme +\n32'lik Tek Sınıflı\nPencereler (W_id)", fc="#E8F1FA")
    _box(ax, 4.3, 2.40, 1.45, 0.78, "RGB Eşleme\n32×32×3", fc="#FDE9E4", ec="#B03A2E")
    _box(ax, 4.3, 1.50, 1.45, 0.78, "GAF (GASF)\n32×32×1", fc="#E8F6EC", ec="#2E7D32")
    _box(ax, 4.3, 0.60, 1.45, 0.78, "Recurrence Plot\n32×32×1", fc="#FFF8E1", ec="#B78103")
    _box(ax, 6.05, 2.40, 1.35, 0.78, "SmallCNN_R\n32-boyut", fc="#FDE9E4", ec="#B03A2E")
    _box(ax, 6.05, 1.50, 1.35, 0.78, "SmallCNN_G\n32-boyut", fc="#E8F6EC", ec="#2E7D32")
    _box(ax, 6.05, 0.60, 1.35, 0.78, "SmallCNN_P\n32-boyut", fc="#FFF8E1", ec="#B78103")
    _box(ax, 7.75, 1.20, 1.30, 1.40, "Adaptif Füzyon\nSoftmax(w)\n32-boyut", fc="#E3E8F0")
    _box(ax, 9.30, 1.20, 1.05, 1.40, "Sınıflandırıcı\nİkili (2) /\nÇok Sınıflı (6)", fc="#D4E4F7")
    _arrow(ax, 1.85, 1.90, 2.15, 1.90)
    _arrow(ax, 3.90, 2.05, 4.30, 2.79)
    _arrow(ax, 3.90, 1.90, 4.30, 1.89)
    _arrow(ax, 3.90, 1.75, 4.30, 0.99)
    _arrow(ax, 5.75, 2.79, 6.05, 2.79)
    _arrow(ax, 5.75, 1.89, 6.05, 1.89)
    _arrow(ax, 5.75, 0.99, 6.05, 0.99)
    _arrow(ax, 7.40, 2.79, 7.75, 2.15)
    _arrow(ax, 7.40, 1.89, 7.75, 1.90)
    _arrow(ax, 7.40, 0.99, 7.75, 1.65)
    _arrow(ax, 9.05, 1.90, 9.30, 1.90)
    _emit(fig, "sekil-01-is-akisi.png")

    # Şekil 2: Veri hazırlama sırası
    fig, ax = plt.subplots(figsize=(10.2, 2.8))
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 2.8)
    ax.axis("off")
    ax.text(5.1, 2.50, "Şekil 2. Veri ön işleme ve sızıntısız bölme sırası", ha="center", fontsize=11, fontweight="bold")
    steps = [
        ("1. Ham CSV Okuma\n8 gün dosyası +\nşema/kodlama çözümü", "#F4F6F8"),
        ("2. Temizleme\nBoş satır, NaN/±Inf\nve kopya silme", "#EBF3FA"),
        ("3. Zaman & Kimlik\n12s→24s düzeltme;\nIP/Timestamp ayırma", "#EBF3FA"),
        ("4. Sızıntısız Bölme\n%70 / %15 / %15\ngrup/blok bütünlüğü", "#E2EEF9"),
        ("5. Eğitim Ölçekleme\nYalnız train kümesiyle\nMin-Max [0, 1]", "#D4E4F7"),
    ]
    for i, (txt, fc) in enumerate(steps):
        x = 0.2 + i * 2.0
        _box(ax, x, 0.55, 1.72, 1.45, txt, fc=fc, fontsize=8.3)
        if i < len(steps) - 1:
            _arrow(ax, x + 1.72, 1.28, x + 2.0, 1.28)
    _emit(fig, "sekil-02-veri-hazirlama.png")

    # Şekil 3: Tek sınıflı pencereler
    fig, ax = plt.subplots(figsize=(9.8, 3.3))
    ax.set_xlim(0, 9.8)
    ax.set_ylim(0, 3.3)
    ax.axis("off")
    ax.text(4.9, 3.02, "Şekil 3. Zaman sıralı akış dizisinden 32'lik homojen pencere üretimi", ha="center", fontsize=11, fontweight="bold")
    ax.plot([0.4, 9.4], [2.15, 2.15], color="#1F4E79", lw=2.0)
    colors = ["#2E75B6"] * 12 + ["#C0392B"] * 6 + ["#548235"] * 12
    for idx_b, c in enumerate(colors):
        bx = 0.55 + idx_b * 0.29
        ax.add_patch(mpatches.Rectangle((bx, 1.97), 0.20, 0.36, facecolor=c, edgecolor="none"))
    ax.text(2.15, 2.52, "Benign akış dizisi (≥32)", color="#2E75B6", ha="center", fontsize=8.8, fontweight="bold")
    ax.text(4.85, 2.52, "Sınıf geçişi (<32)", color="#C0392B", ha="center", fontsize=8.8, fontweight="bold")
    ax.text(7.60, 2.52, "Saldırı akış dizisi (≥32)", color="#548235", ha="center", fontsize=8.8, fontweight="bold")
    _box(ax, 0.65, 0.35, 2.6, 1.05, "Pencere W_k\n32 ardışık Benign akış\n→ RGB / GAF / RP üretilir", fc="#E8F1FA", ec="#2E75B6", fontsize=8.5)
    _box(ax, 3.65, 0.35, 2.5, 1.05, "Karışık / Kısa Parça\nEtiket değişiminde kesilir\n→ ATILIR (homojenlik kuralı)", fc="#FDEDEC", ec="#C0392B", fontsize=8.5)
    _box(ax, 6.55, 0.35, 2.6, 1.05, "Pencere W_{k+1}\n32 ardışık Saldırı akışı\n→ RGB / GAF / RP üretilir", fc="#E9F5E9", ec="#548235", fontsize=8.5)
    _arrow(ax, 1.95, 1.92, 1.95, 1.42)
    _arrow(ax, 4.90, 1.92, 4.90, 1.42, color="#C0392B")
    _arrow(ax, 7.85, 1.92, 7.85, 1.42, color="#548235")
    _emit(fig, "sekil-03-pencereler.png")

    # Şekil 4: RGB kanal eşleme şeması
    fig, ax = plt.subplots(figsize=(10.2, 3.6))
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    ax.text(5.1, 3.30, "Şekil 4. RGB kanal organizasyonu ve 32×32×3 tensör oluşturma şeması", ha="center", fontsize=11, fontweight="bold")
    _box(ax, 0.25, 2.25, 3.05, 0.78, "Kırmızı Kanal (R) — Hacim (11 öz.)\nFlow Bytes/s, Pkt Len Mean, Fwd/Bwd", fc="#FADBD8", ec="#B03A2E", fontsize=7.9)
    _box(ax, 0.25, 1.28, 3.05, 0.78, "Yeşil Kanal (G) — Zaman (11 öz.)\nFlow Duration, IAT Mean/Std/Max, Idle", fc="#D5F5E3", ec="#1E8449", fontsize=7.9)
    _box(ax, 0.25, 0.31, 3.05, 0.78, "Mavi Kanal (B) — Protokol (11 öz.)\nDst Port, Protocol, SYN/ACK/PSH/FIN", fc="#D6EAF8", ec="#21618C", fontsize=7.9)
    _box(ax, 3.85, 0.95, 2.85, 1.45, "32×32 Kanal Matrisleri\nSatır (0..31): penceredeki 32 akış\nSütun (0..10): eğitim Min-Max [0,1]\nSütun (11..31): 0 dolgusu (padding)", fc="#F4F6F8", fontsize=8.0)
    _box(ax, 7.25, 0.95, 2.65, 1.45, "Birleşik RGB Görüntü\nBoyut: 32×32×3\nDeğer aralığı: [0, 1] float32\nCNN girişi: (C=3, H=32, W=32)", fc="#EFE6F7", ec="#6C3483", fontsize=8.0)
    _arrow(ax, 3.30, 2.64, 3.85, 1.95, color="#B03A2E")
    _arrow(ax, 3.30, 1.67, 3.85, 1.67, color="#1E8449")
    _arrow(ax, 3.30, 0.70, 3.85, 1.40, color="#21618C")
    _arrow(ax, 6.70, 1.67, 7.25, 1.67)
    _emit(fig, "sekil-04-rgb.png")

    # Şekil 5 ve Şekil 6 için ortak örnek 32'lik seri
    t = np.arange(32)
    synth_x = np.clip(0.5 + 0.45 * np.sin(2 * np.pi * t / 14.0) + 0.08 * np.cos(2 * np.pi * t / 5.0), 0.0, 1.0)
    g_raw = gaf_raw(synth_x)
    rp_mat = recurrence_plot(synth_x, chosen_eps)

    # Şekil 5: GAF şeması (temiz 2 alt grafik, çakışmasız)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.6), gridspec_kw={"width_ratios": [1.15, 1.0]})
    ax1.plot(t, synth_x, marker="o", markersize=4, lw=1.6, color="#1F4E79")
    ax1.set_title("Ölçeklenmiş zaman serisi $x \\in [0, 1]$ ($L=32$)", fontsize=9.5)
    ax1.set_xlabel("Pencere içi akış indeksi ($i = 0,\\dots,31$)", fontsize=8.5)
    ax1.set_ylabel("Min-Max ölçekli değer", fontsize=8.5)
    ax1.set_ylim(-0.05, 1.05)
    ax1.grid(True, alpha=0.3)
    im5 = ax2.imshow(g_raw, cmap="magma", vmin=-1.0, vmax=1.0)
    ax2.set_title("GASF matrisi $G_{ij} = \\cos(\\varphi_i + \\varphi_j)$ (32×32)", fontsize=9.5)
    ax2.set_xlabel("Akış indeksi $j$", fontsize=8.5)
    ax2.set_ylabel("Akış indeksi $i$", fontsize=8.5)
    fig.colorbar(im5, ax=ax2, fraction=0.046, pad=0.04)
    fig.suptitle("Şekil 5. 32 akışlık Packet Length Mean dizisinden Gramian Angular Field (GAF) üretimi", fontsize=10.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    _emit(fig, "sekil-05-gaf.png")

    # Şekil 6: RP şeması (temiz 2 alt grafik, çakışmasız)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.6), gridspec_kw={"width_ratios": [1.15, 1.0]})
    ax1.plot(t, synth_x, marker="o", markersize=4, lw=1.6, color="#1F4E79")
    ax1.axhspan(0.5 - chosen_eps, 0.5 + chosen_eps, color="#E74C3C", alpha=0.15, label=f"$\\pm\\varepsilon$ komşuluk bandı ($\\varepsilon={chosen_eps:.2f}$)")
    ax1.axhline(0.5, color="#C0392B", ls="--", lw=1.0)
    ax1.set_title("Aynı 32 akışlık ölçeklenmiş zaman serisi", fontsize=9.5)
    ax1.set_xlabel("Pencere içi akış indeksi ($i = 0,\\dots,31$)", fontsize=8.5)
    ax1.set_ylabel("Min-Max ölçekli değer", fontsize=8.5)
    ax1.set_ylim(-0.05, 1.05)
    ax1.legend(loc="lower right", fontsize=7.5, frameon=True)
    ax1.grid(True, alpha=0.3)
    im6 = ax2.imshow(rp_mat, cmap="gray_r", vmin=0.0, vmax=1.0)
    ax2.set_title(f"Recurrence Plot $R_{{ij}} = \\mathbb{{1}}(|x_i - x_j| \\leq {chosen_eps:.2f})$", fontsize=9.5)
    ax2.set_xlabel("Akış indeksi $j$", fontsize=8.5)
    ax2.set_ylabel("Akış indeksi $i$", fontsize=8.5)
    fig.colorbar(im6, ax=ax2, fraction=0.046, pad=0.04)
    fig.suptitle("Şekil 6. Aynı zaman serisinden Recurrence Plot (RP) ikili tekrar matrisi üretimi", fontsize=10.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    _emit(fig, "sekil-06-rp.png")

    # Şekil 7: SmallCNN mimarisi
    fig, ax = plt.subplots(figsize=(10.4, 3.0))
    ax.set_xlim(0, 10.4)
    ax.set_ylim(0, 3.0)
    ax.axis("off")
    ax.text(5.2, 2.68, "Şekil 7. Her görüntü kolu için kullanılan sade CNN (SmallCNN) özellik çıkarıcı", ha="center", fontsize=11, fontweight="bold")
    layers = [
        ("Giriş\n32×32×C\n(C=3 veya 1)", "#F4F6F8"),
        ("Conv1 3×3\n16 filtre, pad=1\nBN + ReLU", "#E8F1FA"),
        ("MaxPool 2×2\nÇıkış:\n16×16×16", "#D6EAF8"),
        ("Conv2 3×3\n32 filtre, pad=1\nBN + ReLU", "#E8F1FA"),
        ("MaxPool 2×2\nÇıkış:\n8×8×32", "#D6EAF8"),
        ("GAP\nGlobal Avg Pool\n32-boyut vektör", "#FFF8E1"),
        ("Çıkış Katmanı\nTekli: Linear(32→K)\nFüzyon: f_k ∈ R³²", "#D4E4F7"),
    ]
    for i, (txt, fc) in enumerate(layers):
        x = 0.18 + i * 1.45
        _box(ax, x, 0.72, 1.24, 1.42, txt, fc=fc, fontsize=7.9)
        if i < len(layers) - 1:
            _arrow(ax, x + 1.24, 1.43, x + 1.45, 1.43)
    ax.text(5.2, 0.24, "Üç görüntü kolu (RGB, GAF, RP) aynı SmallCNN topolojisini paylaşır ancak ağırlıkları ayrı öğrenilir.", ha="center", fontsize=8.3, color="#444444")
    _emit(fig, "sekil-07-cnn.png")

    # Şekil 8: Adaptif füzyon şeması (alt yazı kutularla çakışmaz)
    fig, ax = plt.subplots(figsize=(9.8, 3.9))
    ax.set_xlim(0, 9.8)
    ax.set_ylim(0, 3.9)
    ax.axis("off")
    ax.text(4.9, 3.58, "Şekil 8. Önerilen örnek-bazlı adaptif özellik füzyonu mekanizması", ha="center", fontsize=11, fontweight="bold")
    _box(ax, 0.3, 2.50, 1.85, 0.72, "f_RGB ∈ ℝ³²", fc="#FADBD8", ec="#B03A2E", fontsize=9)
    _box(ax, 0.3, 1.58, 1.85, 0.72, "f_GAF ∈ ℝ³²", fc="#D5F5E3", ec="#1E8449", fontsize=9)
    _box(ax, 0.3, 0.66, 1.85, 0.72, "f_RP  ∈ ℝ³²", fc="#FCF3CF", ec="#B78103", fontsize=9)
    _box(ax, 2.85, 1.24, 2.15, 1.40, "Kapı Ağı (Gate MLP)\nConcat [f_R; f_G; f_P] ∈ ℝ⁹⁶\nLinear(96→16) + ReLU\nLinear(16→3)", fc="#E3E8F0", fontsize=8.3)
    _box(ax, 5.55, 1.24, 1.75, 1.40, "Softmax Ağırlık\nw = [w_R, w_G, w_P]\nw_R + w_G + w_P = 1\n(her örnek için ayrı)", fc="#D4E4F7", fontsize=8.3)
    _box(ax, 7.80, 1.24, 1.75, 1.40, "Ağırlıklı Birleşim\nf_fused = Σ w_k f_k\nLinear(32 → K)\nİkili / Çok Sınıflı", fc="#E8F6EC", ec="#1E8449", fontsize=8.3)
    _arrow(ax, 2.15, 2.86, 2.85, 2.25, color="#B03A2E")
    _arrow(ax, 2.15, 1.94, 2.85, 1.94, color="#1E8449")
    _arrow(ax, 2.15, 1.02, 2.85, 1.63, color="#B78103")
    _arrow(ax, 5.00, 1.94, 5.55, 1.94)
    _arrow(ax, 7.30, 1.94, 7.80, 1.94)
    ax.text(
        4.9,
        0.20,
        "Karşılaştırma: Equal Weight sabit w=(1/3, 1/3, 1/3) kullanır; Concatenation ise 96-boyutlu vektörü doğrudan sınıflandırır.",
        ha="center",
        fontsize=8.2,
        color="#444444",
    )
    _emit(fig, "sekil-08-fuzyon.png")


def save_confusion(
    cm_bin: np.ndarray,
    labels_bin: list[str],
    title: str,
    path: Path,
    cm_multi: np.ndarray | None = None,
    labels_multi: list[str] | None = None,
) -> None:
    cm_bin = np.asarray(cm_bin)
    if cm_multi is not None and labels_multi is not None:
        cm_multi = np.asarray(cm_multi)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6), gridspec_kw={"width_ratios": [1.0, 1.35]})
        _draw_cm(fig, ax1, cm_bin, labels_bin, "(a) İkili Sınıflandırma (Adaptive Fusion)")
        _draw_cm(fig, ax2, cm_multi, labels_multi, "(b) Çok Sınıflı Sınıflandırma (Adaptive Fusion)", fontsize=8.5)
        fig.suptitle(title, fontsize=10.8, fontweight="bold", y=1.02)
    else:
        fig, ax1 = plt.subplots(figsize=(5.4, 4.5))
        _draw_cm(fig, ax1, cm_bin, labels_bin, title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _draw_cm(fig, ax, cm: np.ndarray, labels: list[str], subtitle: str, fontsize: int = 10) -> None:
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8.5)
    ax.set_yticklabels(labels, fontsize=8.5)
    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            ax.text(
                j,
                i,
                str(val),
                ha="center",
                va="center",
                fontsize=fontsize,
                color="white" if val > thresh else "#1A1A1A",
                fontweight="bold" if i == j and val > 0 else "normal",
            )
    ax.set_xlabel("Tahmin Edilen Sınıf", fontsize=9)
    ax.set_ylabel("Gerçek Sınıf", fontsize=9)
    ax.set_title(subtitle, fontsize=9.8, fontweight="bold")


def save_three_views(samples: list[dict], path: Path, title: str) -> None:
    n = len(samples)
    fig, axes = plt.subplots(n, 3, figsize=(8.6, 2.05 * n))
    if n == 1:
        axes = np.array([axes])
    for i, s in enumerate(samples):
        axes[i, 0].imshow(np.clip(s["rgb"], 0, 1))
        axes[i, 0].set_ylabel(s["label"], fontsize=8.2, fontweight="bold")
        if i == 0:
            axes[i, 0].set_title("RGB Eşleme (32×32×3)", fontsize=9.5, fontweight="bold")
        axes[i, 1].imshow(s["gaf"], cmap="magma", vmin=0, vmax=1)
        if i == 0:
            axes[i, 1].set_title("GAF — GASF (32×32)", fontsize=9.5, fontweight="bold")
        axes[i, 2].imshow(s["rp"], cmap="gray_r", vmin=0, vmax=1)
        if i == 0:
            axes[i, 2].set_title("Recurrence Plot (32×32)", fontsize=9.5, fontweight="bold")
        for j in range(3):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
        axes[i, 1].set_xlabel(s.get("caption", ""), fontsize=7.5, color="#333333")
    fig.suptitle(title, fontsize=10.5, fontweight="bold", y=1.005)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_weights(class_names: list[str], weights: np.ndarray, path: Path, title: str) -> None:
    x = np.arange(len(class_names))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8.6, 4.1))
    b1 = ax.bar(x - width, weights[:, 0], width, label="RGB Ağırlığı ($w_{RGB}$)", color="#C0504D")
    b2 = ax.bar(x, weights[:, 1], width, label="GAF Ağırlığı ($w_{GAF}$)", color="#9BBB59")
    b3 = ax.bar(x + width, weights[:, 2], width, label="RP Ağırlığı ($w_{RP}$)", color="#4F81BD")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h >= 0.03:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 0.015,
                    f"{h:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                )
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=12, ha="right", fontsize=8.8)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Ortalama Softmax Ağırlığı", fontsize=9)
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=True, fontsize=8.3, loc="upper center", ncol=3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
