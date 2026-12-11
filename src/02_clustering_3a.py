"""02_clustering_3a.py

Aşama 3A — Sızıntısız Geometrik Yaklaşma Kümelemesi (K-Means):
- istanbul_flights_features_oct2026.parquet üzerinde Aşama 3.0 kalite temizliğini uygular (22.501 sefer).
- Yakıt, süre ve uçulan mesafe sızıntısı olmadan yalnızca geometrik özellikleri kullanır:
    log(path_extension_ratio), log1p(total_heading_change_deg), direct_dist_km
- Her havalimanı (LTFM, LTFJ) için ayrı StandardScaler uygular, k=2..8 içsel kalite
  metriklerini (Inertia, Silhouette, Davies-Bouldin) ve ARI kararlılığını raporlar.
- Seçilen k değerleriyle (varsayılan LTFM=3, LTFJ=3) clusters.parquet çıktısını üretir.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"


def clean_flights(df: pd.DataFrame) -> pd.DataFrame:
  """Rehber Bölüm 2.2 / Aşama 3.0 temizlik filtrelerini uygular."""
  mask_clean = (
      df["path_extension_ratio"].between(1.0, 3.0, inclusive="both")
      & df["avg_velocity_mps"].between(60.0, 200.0, inclusive="both")
      & (df["duration_min"] >= 8.0)
      & (df["distance_flown_km"] >= 20.0)
      & (df["total_heading_change_deg"] <= 1500.0)
      & (~df["flight_id"].astype(str).str.contains(r"_(?:1|2|3|4)$", regex=True))
  )
  return df.loc[mask_clean].copy().reset_index(drop=True)


def evaluate_kmeans_range(
    x_scaled: np.ndarray, k_range=range(2, 9), random_state: int = 42
) -> pd.DataFrame:
  """k aralığı için Inertia, Silhouette ve Davies-Bouldin skorlarını hesaplar."""
  rows = []
  for k in k_range:
    km = KMeans(
        n_clusters=k, init="k-means++", n_init=20, random_state=random_state
    )
    labels = km.fit_predict(x_scaled)
    rows.append({
        "k": k,
        "inertia": round(float(km.inertia_), 4),
        "silhouette": round(float(silhouette_score(x_scaled, labels)), 4),
        "davies_bouldin": round(
            float(davies_bouldin_score(x_scaled, labels)), 4
        ),
    })
  return pd.DataFrame(rows)


def kmeans_stability_ari(
    x_scaled: np.ndarray,
    k_best: int,
    n_seeds: int = 10,
    random_state: int = 42,
) -> dict[str, float]:
  """Farklı rastgele tohumlar ve %80 alt örneklemler arasında ARI kararlılığını ölçer."""
  base_labels = (
      KMeans(
          n_clusters=k_best,
          init="k-means++",
          n_init=20,
          random_state=random_state,
      )
      .fit(x_scaled)
      .labels_
  )
  seed_aris = []
  for s in range(1, n_seeds):
    lbl = (
        KMeans(n_clusters=k_best, init="k-means++", n_init=20, random_state=s)
        .fit(x_scaled)
        .labels_
    )
    seed_aris.append(adjusted_rand_score(base_labels, lbl))

  rng = np.random.default_rng(random_state)
  sub_aris = []
  n_samples = len(x_scaled)
  sub_size = int(0.8 * n_samples)
  for i in range(n_seeds):
    idx = rng.choice(n_samples, size=sub_size, replace=False)
    km_a = KMeans(
        n_clusters=k_best,
        init="k-means++",
        n_init=20,
        random_state=random_state + i,
    ).fit(x_scaled[idx])
    km_b = KMeans(
        n_clusters=k_best,
        init="k-means++",
        n_init=20,
        random_state=100 + i,
    ).fit(x_scaled[idx])
    sub_aris.append(adjusted_rand_score(km_a.labels_, km_b.labels_))

  return {
      "seed_ari_mean": round(float(np.mean(seed_aris)), 4),
      "seed_ari_min": round(float(np.min(seed_aris)), 4),
      "sub80_ari_mean": round(float(np.mean(sub_aris)), 4),
      "sub80_ari_min": round(float(np.min(sub_aris)), 4),
  }


def summarize_clusters(
    df_sub: pd.DataFrame, labels: np.ndarray, airport: str, k: int
) -> pd.DataFrame:
  """Küme büyüklüklerini ve geometrik medyan profillerini özetler."""
  temp = df_sub.copy()
  temp["cluster"] = labels
  agg = (
      temp.groupby("cluster")
      .agg(
          n_flights=("flight_id", "count"),
          holding_rate=("holding_detected", "mean"),
          med_path_ext_ratio=("path_extension_ratio", "median"),
          med_heading_chg_deg=("total_heading_change_deg", "median"),
          med_direct_dist_km=("direct_dist_km", "median"),
          med_dist_flown_km=("distance_flown_km", "median"),
          med_duration_min=("duration_min", "median"),
      )
      .reset_index()
  )
  agg["share_pct"] = (agg["n_flights"] / len(temp)) * 100.0
  agg["holding_rate"] = agg["holding_rate"] * 100.0
  agg = agg.sort_values("med_path_ext_ratio").reset_index(drop=True)
  agg.insert(0, "k", k)
  agg.insert(0, "airport", airport)
  return agg.round(2)


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Aşama 3A: Sızıntısız K-Means yaklaşma kümelemesi."
  )
  parser.add_argument(
      "--data-dir",
      type=Path,
      default=DEFAULT_DATA_DIR,
      help="Girdi ve çıktı Parquet dosyalarının bulunduğu dizin.",
  )
  parser.add_argument("--k-ltfm", type=int, default=3, help="LTFM küme sayısı.")
  parser.add_argument("--k-ltfj", type=int, default=3, help="LTFJ küme sayısı.")
  parser.add_argument(
      "--skip-grid",
      action="store_true",
      help="k=2..8 taramasını atlayıp doğrudan seçili k ile clusters.parquet üret.",
  )
  args = parser.parse_args()

  flights_path = args.data_dir / "istanbul_flights_features_oct2026.parquet"
  clusters_out_path = args.data_dir / "clusters.parquet"

  df_raw = pd.read_parquet(flights_path)
  df_clean = clean_flights(df_raw)
  print(
      f"Başlangıç sefer sayısı: {len(df_raw):,} | Temizlik sonrası:"
      f" {len(df_clean):,} (Elenen: {len(df_raw) - len(df_clean):,})"
  )

  # Sızıntısız geometrik kümeleme özellikleri
  df_clean["log_ratio"] = np.log(df_clean["path_extension_ratio"])
  df_clean["log1p_heading"] = np.log1p(df_clean["total_heading_change_deg"])
  feature_cols = ["log_ratio", "log1p_heading", "direct_dist_km"]

  df_cluster = (
      df_clean.dropna(subset=feature_cols + ["airport"])
      .copy()
      .reset_index(drop=True)
  )

  k_map = {"LTFM": args.k_ltfm, "LTFJ": args.k_ltfj}
  cluster_parts = []

  for ap in ["LTFM", "LTFJ"]:
    sub = df_cluster[df_cluster["airport"] == ap].copy().reset_index(drop=True)
    if sub.empty:
      continue

    x_scaled = StandardScaler().fit_transform(sub[feature_cols].to_numpy())
    k_sel = k_map[ap]

    if not args.skip_grid:
      print(f"\n=== {ap} K-Means İçsel Metrikler (k=2..8, n={len(sub):,}) ===")
      grid_df = evaluate_kmeans_range(x_scaled, range(2, 9), random_state=42)
      print(grid_df.to_string(index=False))
      ari_stats = kmeans_stability_ari(x_scaled, k_best=k_sel, random_state=42)
      print(f"{ap} (k={k_sel}) Kararlılık (ARI): {ari_stats}")

    km = KMeans(n_clusters=k_sel, init="k-means++", n_init=20, random_state=42)
    labels = km.fit_predict(x_scaled)
    sub["cluster_kmeans"] = labels.astype("int32")

    prof_df = summarize_clusters(sub, labels, airport=ap, k=k_sel)
    print(f"\n=== {ap} (k={k_sel}) Küme Geometrik Profilleri ===")
    print(prof_df.to_string(index=False))

    cluster_parts.append(
        sub[["flight_id", "airport", "cluster_kmeans", "holding_detected"]]
    )

  df_out = pd.concat(cluster_parts, ignore_index=True).rename(
      columns={"holding_detected": "is_holding"}
  )
  args.data_dir.mkdir(parents=True, exist_ok=True)
  df_out.to_parquet(clusters_out_path, index=False)
  print(
      f"\n[3A] clusters.parquet kaydedildi: {clusters_out_path}"
      f" ({len(df_out):,} satır)"
  )


if __name__ == "__main__":
  main()
