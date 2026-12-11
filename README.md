# İstanbul Havalimanları (LTFM & LTFJ) Yaklaşma Fazı Fazladan Yakıt Analizi ve Tahmini

**İTÜ ISL533 Veri Madenciliği Dönem Projesi — Ekim 2026 Veri Seti**

Bu depo, İstanbul Havalimanı (`LTFM`) ve Sabiha Gökçen Havalimanı (`LTFJ`) iniş uçuşlarının yaklaşma (TMA) fazında oluşan **fazladan yakıt tüketimini (`extra_fuel_kg`)** ve **$\text{CO}_2$ emisyonunu (`co2_kg`)**; geometrik yaklaşma kümelemesi, **OpenAP** fiziksel uçak performans modeli ve veri sızıntısını (data leakage) önleyen makine öğrenmesi hattı ile incelemek amacıyla hazırlanmıştır.

---

## 1. Proje Özeti

- **Problem:** Yaklaşma ve iniş fazındaki rota uzamaları, vektörleme, sıralama/bekleme manevraları, trafik yoğunluğu ve atmosfer koşulları normal/verimli bir yaklaşmaya kıyasla fazladan yakıt tüketimine yol açar.
- **Amaç:**
  1. Yaklaşma izlerini yakıt/süre sızıntısı olmadan yalnızca geometrik özelliklerle davranış kümelerine ayırmak ve kümeler arası yakıt farkını istatistiksel olarak test etmek.
  2. OpenAP `FuelFlow` ile nokta bazlı fiziksel yakıt (`fuel_kg`) ve $\text{CO}_2$ (`co2_kg`) değerlerini hesaplayıp benzer uçuşların alt çeyrek (`%25`) referansına göre `extra_fuel_kg` hedefini türetmek.
  3. Uçuşun gerçekleşme sonrası özet metriklerine (`duration_min`, `distance_flown_km`, `path_extension_ratio`, `holding_detected`, küme etiketi) **hiç başvurmadan**, yalnızca havalimanı, uçak tipi, havayolu, giriş mesafesi, zaman, trafik yoğunluğu ve ERA5 meteoroloji değişkenleriyle `extra_fuel_kg` değerinin ne ölçüde tahmin edilebildiğini ölçmek.

---

## 2. Klasör ve Dosya Düzeni

```text
istanbul-approach-extra-fuel/
├── README.md
├── requirements.txt
├── .gitignore
├── data/                        # Yerel Parquet ve ERA5 NetCDF dosyaları (Git dışı)
├── models/                      # Kayıtlı model dosyaları, örn. best_hgb_model.joblib (Git dışı)
├── src/
│   ├── 01_prepare_features.py   # ERA5 saatlik özet, sefer özellik tablosu ve temiz iz + ERA5 eşleştirmesi
│   ├── 02_clustering_3a.py      # Aşama 3A: Sızıntısız geometrik K-Means kümeleme ve kararlılık (ARI) analizi
│   ├── 03_fuel_openap_3b.py     # Aşama 3B: OpenAP fiziksel yakıt/CO2 hesabı ve referans/fazladan yakıt türetimi
│   ├── 04_kruskal_test_3ab.py   # Aşama 3A-3B: Küme yakıt profilleri ve Kruskal-Wallis (ε²) anlamlılık testi
│   ├── 05_train_model_3c.py     # Aşama 3C: GroupKFold CV ile HistGradientBoosting eğitimi ve test değerlendirmesi
│   └── 06_ablation_fi.py        # Aşama 3C: Kademeli özellik analizi (a → a+b+c+d) ve permütasyon önemi
└── results/
    ├── cluster_fuel_stats.csv   # Havalimanı × küme yakıt istatistikleri ve Kruskal-Wallis sonuçları
    ├── metrics.csv              # Test seti (25–31 Ekim) Mean Baseline vs HistGradientBoosting metrikleri
    ├── ablation_results.csv     # a → a+b → a+b+c → a+b+c+d CV ve test performans tablosu
    └── feature_importance.csv   # Test seti permütasyon önemi (MAE artış katkıları)
```

---

## 3. Veri Mimarisi, Zaman Bölmesi ve Sızıntı Önleme

### Veri Katmanları ve Ortak Şema Sözleşmesi
Büyük boyutlu veri dosyaları (`.parquet`, `.nc`, toplam ~2,1 GB) `.gitignore` ile Git deposu dışında tutulur ve yerel `data/` dizininde saklanır. Grup çalışmasında modüller arası entegrasyon `flight_id` anahtarı üzerinden aşağıdaki standart tablolarla sağlanır:

| Dosya (`data/` altında) | Üreten Adım | Satır Sayısı | Temel Sütunlar |
| :--- | :--- | :---: | :--- |
| `era5_surface_oct2026.nc` / `era5_pressure_oct2026.nc` | Ham Veri | 744 saat | `u10, v10, d2m, cape` ve `700/850 hPa u, v, q` |
| `LTFM_LTFJ_Ekim2026_Tamami.parquet` | Ham Veri | 80.568.721 | `icao24, callsign, time, lat, lon, baroaltitude, velocity, heading, vertrate` |
| `istanbul_weather_oct2026_hourly.parquet` | `01` | 744 | `valid_time, wind_speed_10m, wind_dir_10m, cape, wind_speed_850hPa, timestamp_hour` |
| `istanbul_flights_features_oct2026.parquet` | `01` | 23.216 | `flight_id, callsign, icao24, airport, start_time, end_time, landing_time_utc, direct_dist_km, path_extension_ratio, total_heading_change_deg, holding_detected, hourly_traffic_density, ...` |
| `clean_approach_tracks_oct2026.parquet` | `01` | 33.827.764 | Kalite kontrolünden geçen `22.501` temiz seferin yaklaşma iz noktaları |
| `tracks_with_era5_oct2026.parquet` | `01` | 33.827.764 | ERA5 rüzgârı ile düzeltilmiş `tas_kt`, `alt_ft`, 5-nokta medyan `vs_fpm` |
| `clusters.parquet` | `02` (3A) | 22.501 | `flight_id, airport, cluster_kmeans, is_holding` |
| `fuel.parquet` | `03` (3B) | 22.501 | `flight_id, typecode, mass_scenario, fuel_kg, ref_fuel_kg, extra_fuel_kg, co2_kg, ref_group` |
| `predictions.parquet` | `05` (3C) | 8.934 | `flight_id, split, model, y_true, y_pred` (2 model × 4.467 test seferi) |

### Gün Bazlı Zaman Bölmesi
- **Kalite Filtresi (Aşama 3.0):** Fiziksel olarak tutarsız veya parçalı `715` kayıt (`path_extension_ratio ∉ [1, 3]`, `avg_velocity_mps ∉ [60, 200]`, `duration_min < 8`, `distance_flown_km < 20`, `total_heading_change_deg > 1500`, bölünmüş `_(1..4)` sonekleri) elenerek **22.501 temiz sefer** (`LTFM: 17.887`, `LTFJ: 4.614`) elde edilir.
- **Eğitim ve Çapraz Doğrulama (`1–24 Ekim`, `13–17 Ekim` veri boşluğu hariç):** **19 gün / 17.544 sefer**. Hiperparametre seçimi ve ablation adımlarında aynı günün uçuşlarının farklı katlara sızmasını önlemek için gün bazlı **5-katlı `GroupKFold`** kullanılır.
- **Test Seti (`25–31 Ekim`):** **7 gün / 4.467 sefer**. Modelin hiç görmediği son hafta üzerinde tek seferlik genelleme testi yapılır.

### Sızıntı Önleme (Leakage Prevention) Kuralları
1. **Kümeleme Aşaması (`02_clustering_3a.py`):** Yakıt (`fuel_kg`, `extra_fuel_kg`), süre (`duration_min`), uçulan mesafe (`distance_flown_km`) ve hız (`avg_velocity_mps`) kümelemeye **girmez**; yalnızca `log(path_extension_ratio)`, `log1p(total_heading_change_deg)` ve `direct_dist_km` kullanılır. Böylece kümeler arası Kruskal-Wallis yakıt testi döngüsel (circular) olmaz.
2. **Tahmin Aşaması (`05_train_model_3c.py` & `06_ablation_fi.py`):** Uçuş tamamlandıktan sonra ortaya çıkan rota/süre metrikleri ve küme etiketleri modele **verilmez**. Tüm ölçekleme (`StandardScaler`) ve kodlama (`OneHotEncoder`) adımları `Pipeline` içinde yalnızca eğitim katında fit edilir.

---

## 4. Kurulum ve Çalıştırma

### Ortam Kurulumu
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Betiklerin Sıralı Çalıştırılması
Yerel veri dosyalarının `data/` klasöründe bulunduğu varsayımıyla tüm analiz hattı kök dizinden aşağıdaki sırayla çalıştırılır (tüm betikler `--data-dir`, `--results-dir` gibi esnek komut satırı argümanlarını destekler):

```bash
# 1) Veri hazırlığı kontrolü (eksik ara tablo varsa ham veriden üretir, mevcutsa doğrular)
python src/01_prepare_features.py

# 2) Aşama 3A: Havalimanı bazında sızıntısız K-Means kümeleme -> data/clusters.parquet
python src/02_clustering_3a.py

# 3) Aşama 3B: OpenAP FuelFlow (0.8 MTOW) ile yakıt ve ekstra yakıt hesabı -> data/fuel.parquet
python src/03_fuel_openap_3b.py

# 4) Aşama 3A-3B: Küme yakıt özeti ve Kruskal-Wallis testi -> results/cluster_fuel_stats.csv
python src/04_kruskal_test_3ab.py

# 5) Aşama 3C: HistGradientBoosting model eğitimi (GroupKFold CV) -> results/metrics.csv
python src/05_train_model_3c.py

# 6) Aşama 3C: Ablation (a -> a+b+c+d) ve permütasyon önemi -> results/ablation_results.csv & feature_importance.csv
python src/06_ablation_fi.py
```

---

## 5. Temel Bulgular

### 5.1 Kümeleme ve Kruskal-Wallis Yakıt Ayrımı (`0.8` MTOW)
Her iki havalimanında geometrik özelliklerle elde edilen $k=3$ K-Means kümesi arasında `extra_fuel_kg` dağılımı istatistiksel olarak yüksek düzeyde anlamlı biçimde ayrışmaktadır:
- **LTFM ($n = 17.887$):** Kruskal-Wallis $H = 5194,02$, $p < 10^{-300}$, etki büyüklüğü **$\varepsilon^2 = 0,2903$** (Doğrudan yaklaşma kümesinde medyan ekstra yakıt `72,15 kg` iken uzatılmış/bekleme ağırlıklı kümede `239,79 kg`).
- **LTFJ ($n = 4.614$):** Kruskal-Wallis $H = 1149,55$, $p = 2,39 \times 10^{-250}$, etki büyüklüğü **$\varepsilon^2 = 0,2489$** (Kısa/doğrudan kümede medyan ekstra yakıt `69,37 kg` iken uzatılmış kümede `232,02 kg`).

### 5.2 Model Performansı ve Ablation (`25–31 Ekim` Test Seti)

| Özellik Grubu / Model | Girdi Sayısı | CV MAE (kg) | Test MAE (kg) | Test RMSE (kg) | Test $R^2$ | Tabana Göre İyileşme (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Mean_Baseline` (Eğitim Ortalaması) | 0 | — | 117,313 | 157,837 | -0,0067 | 0,00 |
| **`a`** (Havalimanı, Tip, Havayolu, Doğrudan Mesafe) | 4 | 118,490 | 105,944 | 144,366 | 0,1578 | 9,69 |
| **`a+b`** (+ Saat `sin/cos`, Haftanın Günü) | 7 | 121,724 | 109,855 | 148,462 | 0,1093 | 6,36 |
| **`a+b+c`** (+ Saatlik Trafik Yoğunluğu) | 8 | 118,909 | 107,949 | 147,288 | 0,1234 | 7,98 |
| **`a+b+c+d`** (+ ERA5 Meteoroloji — **Tam Model**) | 13 | **111,172** | **106,390** | **142,020** | **0,1850** | **9,31** |

- **En Etkili Değişkenler (Test Permütasyon Önemi):** `direct_dist_km` (`+15,41 kg` MAE artışı), `hourly_traffic_density` (`+3,36 kg`), `typecode` (`+3,12 kg`), `airline_prefix` (`+1,19 kg`) ve `wind_speed_10m` (`+1,04 kg`).
- **Yorum:** Meteoroloji değişkenlerinin eklenmesi (`+d`) hem 5-katlı `GroupKFold` CV hatasını en düşük seviyeye (`111,172 kg`) indirmekte hem de test setinde RMSE (`142,020 kg`) ve açıklanan varyansı ($R^2 = 0,1850$) en yüksek düzeye taşımaktadır.

---

## 6. Grup Çalışması Kuralları

1. **Sabit Rastgelelik:** Tekrarlanabilirlik için tüm kümeleme, CV ve permütasyon adımlarında `random_state=42` sabit tutulur.
2. **Veri Paylaşımı:** `data/` ve `models/` altındaki büyük dosyalar Git'e eklenmez; ekip içi paylaşılan veri klasöründen `data/` dizinine kopyalanır.
3. **Özet Çıktılar:** Rapor ve görselleştirme aşamasında kullanılan küçük özet tablolar yalnızca `results/*.csv` altında versiyonlanır.
