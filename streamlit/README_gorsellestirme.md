# ISL533 Görselleştirme ve Sunum Paneli

Yalnızca deponun `results/` klasöründeki dört CSV'yi kullanır; ham veri (`data/`) gerekmez.

## Çalıştırma
Repo kökünden:
```bash
pip install -r streamlit/requirements_app.txt
streamlit run streamlit/app.py          # panel
python streamlit/export_figures.py      # rapor için PNG şekiller -> figures/
```
Panel `results/` klasörünü `streamlit/` içinde ya da bir üstte arar. Bulamazsa soldaki "Sonuç klasörü" kutusuna yol girilir.

## Girdi dosyaları
`results/cluster_fuel_stats.csv`, `metrics.csv`, `ablation_results.csv`, `feature_importance.csv`

## Sayfalar
Özet · Kümeler · Yakıt ve CO₂ · Tahmin modeli · Sınırlılıklar ve sözlük
