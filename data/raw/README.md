# CICIDS2017 CSV buraya

UNB CIC sayfasından **Generated Labelled Flows** zip’ini indirip açın:

https://www.unb.ca/cic/datasets/ids-2017.html

Günlük `.csv` dosyalarını bu klasöre (veya alt klasörüne) koyun, sonra:

```bash
python run_pipeline.py --source cicids2017
```

Bu klasör boşsa `run_pipeline.py --source fixture` şema uyumlu sentetik veri üretir; o koşu CICIDS2017 sonucu değildir.
