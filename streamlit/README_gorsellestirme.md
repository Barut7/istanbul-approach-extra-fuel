# ISL533 Görselleştirme ve Sunum Paneli (Aşama 4)

Yalnızca deponun `results/` klasöründeki dört CSV'yi kullanır; ham veri (`data/`) gerekmez.

## Çalıştırma
`app.py`, `viz_lib.py`, `export_figures.py` dosyalarını `results/` klasörünün yanına (repo köküne) koyun.
```bash
pip install -r requirements_app.txt
streamlit run app.py          # panel
python export_figures.py      # rapor için PNG şekiller -> figures/
```

## Girdi dosyaları
`results/cluster_fuel_stats.csv`, `metrics.csv`, `ablation_results.csv`, `feature_importance.csv`

## Sayfalar
Özet · Kümeler · Yakıt ve CO₂ · Tahmin modeli · Sınırlılıklar ve sözlük

## Kutu grafiği (Q1–Q3)
Yakıt ve CO₂ sayfasındaki kutu grafiği, `results/cluster_fuel_stats.csv` içinde `q1_extra_fuel_kg` ve `q3_extra_fuel_kg`
sütunları varsa kesin çeyreklerle çizilir; yoksa kutu yaklaşık (kesikli kenarlı, uyarı notlu) çizilir.
Bıyıklar için `p05_extra_fuel_kg` / `p95_extra_fuel_kg` ya da adında `whis` geçen alt/üst bıyık sütunları kullanılır; yoksa bıyık çizilmez.
Sütunlar yoksa `add_quartiles.py` (veri klasörü yanındayken) bunları CSV'ye ekler.
