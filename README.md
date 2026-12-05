# BMT426 Görüntü İşleme — Proje1a
## Çoklu Görüntü Dönüşümü ve Adaptif Özellik Füzyonu ile Ağ Saldırılarının Tespit Edilmesi

**2026–2027 Güz Dönemi | Seçilen Taslak: Proje1a**  
**Proje Grubu:**
- **23181617003** — Açelya Dağaşan
- **23181616762** — Mehmet Ali Gürler

Bu proje, **CICIDS2017 (Generated Labelled Flows)** ağ trafiği akış kayıtlarını **32 gözlemlik tek sınıflı zaman pencerelerine** ayırarak her pencereden üç farklı **32×32** görüntü temsili (**RGB Kanal Eşlemesi**, **Gramian Angular Field – GAF**, **Recurrence Plot – RP**) üretir. Her görüntü kolundan sade bir Evrişimli Sinir Ağı (**SmallCNN**) ile 32 boyutlu öznitelik vektörleri çıkarılır ve **Concatenation Fusion**, **Equal Weight Fusion** ve örnek başına öğrenilebilir Softmax kapı mekanizmasına sahip **Adaptive Fusion** yöntemleriyle birleştirilerek hem **ikili (Benign / Saldırı)** hem de **çok sınıflı (6 kategori)** saldırı tespiti gerçekleştirilir.

---

## Temel Özellikler ve Metodoloji

1. **Veri Ön İşleme (`src/preprocess.py`):**
   - CICIDS2017'nin 8 günlük `GeneratedLabelledFlows` CSV dosyalarını otomatik kodlama algılamasıyla (`UTF-8` / `CP1252`) okur.
   - Boş satırları, `NaN`/`±Inf` değerlerini ve mükerrer kayıtları temizler.
   - Pazartesi saniyeli ve Salı–Cuma saniyesiz zaman damgalarını birleşik ayrıştırır; öğleden sonra 12-saatlik kayıtları gerçek 24-saat kronolojisine (`+12 saat`) düzeltir ve `mergesort` ile dakika içi paket sırasını korur.
2. **Homojen Pencereleme ve Sızıntısız Bölme (`src/windows.py`):**
   - `(Source IP, Timestamp)` sırasıyla 32 ardışık, tek sınıflı ve tek alt-saldırı ailesine ait pencereler üretir (karışık etiketli sınırlar atılır).
   - Çok kaynaklı sınıflarda (**Benign**, >1.300 IP) **Source IP atomik**, tek NAT güvenlik duvarı (`172.16.0.1`) arkasındaki saldırı sınıflarında ise her alt-saldırı dizisi içinde **sınır boşluklu kronolojik blok (%70 eğitim / %15 doğrulama / %15 test)** bölmesi uygular.
   - `verify_no_leakage()` ile eğitim, doğrulama ve test kümeleri arasında **ortak akış sayısının 0** olduğunu çalışma zamanında doğrular.
   - Min-Max normalizasyon parametreleri **yalnızca eğitim kümesinden** öğrenilir (`data/processed/scaler_min.csv`, `scaler_max.csv`).
3. **Üçlü Görüntü Dönüşümü (`src/images_rgb.py`, `src/images_gaf.py`, `src/images_rp.py`):**
   - **RGB (32×32×3):** Kırmızı (hacim/yük, 11 özellik), Yeşil (zamansal IAT/süre, 11 özellik), Mavi (protokol/bayrak/pencere, 11 özellik); kalan sütunlar sıfır dolgulu (`[0, 1]`).
   - **GAF (32×32×1):** Penceredeki 32 `Packet Length Mean` değerinden GASF ($G_{ij} = \cos(\varphi_i + \varphi_j)$) matrisi.
   - **RP (32×32×1):** Aynı zaman serisinden doğrulama kümesinde `RP + SmallCNN` Macro F1 ızgarasıyla seçilen $\varepsilon \in \{0.05, 0.10, 0.15, 0.20\}$ eşiğine göre ikili tekrar matrisi ($R_{ij} = \mathbb{1}\{|x_i - x_j| \le \varepsilon\}$).
4. **Modeller (`src/models_cnn.py`, `src/models_fusion.py`, `src/baselines.py`):**
   - Geleneksel taban çizgileri: **Random Forest** ve **XGBoost** (aynı pencerelerin ortalama ve standart sapma özet vektörleri üzerinde).
   - Tekli görüntü modelleri: **RGB + CNN**, **GAF + CNN**, **RP + CNN**.
   - Çoklu görüntü füzyon modelleri: **Concatenation Fusion**, **Equal Weight Fusion**, **Adaptive Fusion** (`MLP(96 → 16 → 3) + Softmax`).

---

## Kurulum

Python 3.10+ önerilir (GPU zorunlu değildir; CPU üzerinde birkaç dakikada tamamlanır).

```bash
cd kod
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

---

## Çalıştırma

### 1. Gerçek CICIDS2017 Veri Seti ile Tam Deney Koşusu
CICIDS2017 *Generated Labelled Flows* CSV dosyalarını (8 gün dosyası) `kod/data/raw/` dizinine (veya alt klasörüne) yerleştirip aşağıdaki komutu çalıştırın:

```bash
python run_pipeline.py --source cicids2017 --config configs/default.yaml
```

### 2. Sentetik Şema Doğrulaması (CICIDS2017 CSV Olmadan Test)
Veri seti henüz indirilmemişse boru hattının tüm adımlarını şema uyumlu sentetik veriyle doğrulamak için:

```bash
python run_pipeline.py --source fixture --config configs/default.yaml
# Hızlı duman testi (~6 sn):
python run_pipeline.py --source fixture --config configs/smoke.yaml
```

### PyCharm ile Çalıştırma (Windows)
1. **File → Open** menüsünden `kod` klasörünü proje kökü olarak açın.
2. **Settings → Project → Python Interpreter** altından `kod\.venv\Scripts\python.exe` yorumlayıcısını seçin.
3. `run_pipeline.py` dosyasına sağ tıklayıp **Run 'run_pipeline'** seçeneğini çalıştırın (`--source auto` sayesinde `data/raw/` altında CSV varsa otomatik olarak CICIDS2017 modunda çalışır).

---

## Üretilen Çıktılar

| Yol | Açıklama |
|---|---|
| `reports/tables/tablo7_tekli_ikili.csv` | Tek görüntü modelleri ikili sınıflandırma sonuçları |
| `reports/tables/tablo8_tekli_coksinif.csv` | Tek görüntü modelleri 6 sınıflı sonuçlar |
| `reports/tables/tablo9_fuzyon_ikili.csv` | Füzyon yöntemleri ikili sınıflandırma karşılaştırması |
| `reports/tables/tablo9b_fuzyon_coksinif.csv` | Füzyon yöntemleri 6 sınıflı karşılaştırma |
| `reports/tables/tablo10_geleneksel.csv` | Random Forest ve XGBoost ile karşılaştırma |
| `reports/tables/tablo11_ablation.csv` | Kol çıkarma (ablation) katkı analizi |
| `reports/tables/tablo12_agirliklar.csv` | Sınıf bazlı ortalama adaptif Softmax ağırlıkları |
| `reports/tables/tablo13_sureler.csv` | Dönüşüm, eğitim ve tahmin süreleri |
| `reports/tables/run_summary.json` | Sızıntı denetimi, hiperparametreler ve tüm ham metrikler |
| `reports/figures/sekil-01..11.png` | Raporun tüm şematik diyagramları ve deneysel grafikleri |
| `data/processed/windows_meta.csv` | Her pencerenin `window_id`, `src_ip`, `split` ve etiket bilgisi |

---

## Proje Dizin Yapısı

```text
kod/
  README.md
  requirements.txt
  run_pipeline.py
  configs/
    default.yaml       # Şablon uyumlu ana eğitim parametreleri (batch=32, epoch=30)
    smoke.yaml         # Hızlı doğrulama yapılandırması
  notebooks/
    01_kesif.ipynb     # Veri seti, pencere dağılımı ve görüntü temsilleri analizi
    02_egitim.ipynb    # Model karşılaştırmaları, ablasyon ve ağırlık analizi
  src/
    columns.py         # CICFlowMeter sütun eşlemeleri ve RGB kanal tanımları
    preprocess.py      # Temizleme ve zaman damgası normalizasyonu
    windows.py         # 32'lik tek sınıflı pencereleme ve sızıntısız bölme
    images_rgb.py      # 32x32x3 RGB görüntü dönüşümü
    images_gaf.py      # 32x32 Gramian Angular Field (GASF) dönüşümü
    images_rp.py       # 32x32 Recurrence Plot dönüşümü
    models_cnn.py      # SmallCNN özellik çıkarıcı (2 Conv bloğu + GAP)
    models_fusion.py   # Concatenation, Equal Weight ve Adaptive Fusion ağları
    baselines.py       # Random Forest ve XGBoost taban modelleri
    train.py           # Sınıf ağırlıklı Cross-Entropy ve erken durdurmalı eğitim
    evaluate.py        # İkili / çok sınıflı metrikler ve tahmin süresi ölçümü
    plots.py           # Şekil 1–11 yüksek çözünürlüklü görsel üreticisi
    pipeline.py        # Uçtan uca deney orkestrasyonu
  reports/
    tables/
    figures/
```
