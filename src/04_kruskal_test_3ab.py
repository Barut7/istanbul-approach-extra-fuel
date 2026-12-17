"""04_kruskal_test_3ab.py

Aşama 3A & 3B Ortak Doğrulama — Küme Yakıt Profilleri ve Kruskal-Wallis Testi:
- Sızıntısız geometrik K-Means kümeleri (clusters.parquet) ile OpenAP fiziksel yakıt
  çıktısını (fuel.parquet, 0.8 MTOW ana senaryosu) flight_id üzerinden birleştirir.
- Her havalimanı (LTFM ve LTFJ) için küme bazında yakıt, ekstra yakıt (min, bıyık uçları,
  Q1, medyan, Q3, max, IQR, ortalama), CO2 ve uzatılmış yaklaşma (is_holding) özetini üretir.
- Kümeler arası extra_fuel_kg farkını Kruskal-Wallis H testi ve epsilon-kare (ε²) etki
  büyüklüğü ile ölçer ve özet tabloyu results/cluster_fuel_stats.csv dosyasına yazar.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"


def epsilon_squared_kw(h_stat: float, n_total: int, n_groups: int) -> float:
  """Uyarlanmış Kruskal-Wallis epsilon-kare etki büyüklüğü: (H - k + 1) / (n - k)."""
  return (
      float((h_stat - n_groups + 1) / (n_total - n_groups))
      if n_total > n_groups
      else np.nan
  )


def tukey_whislo(s: pd.Series) -> float:
  """Standart Box Plot alt bıyık sınırı: Q1 - 1.5*IQR içindeki en küçük gerçek değer."""
  q1, q3 = np.percentile(s, [25, 75])
  fence = q1 - 1.5 * (q3 - q1)
  inside = s[s >= fence]
  return float(inside.min()) if len(inside) > 0 else float(q1)


def tukey_whishi(s: pd.Series) -> float:
  """Standart Box Plot üst bıyık sınırı: Q3 + 1.5*IQR içindeki en büyük gerçek değer."""
  q1, q3 = np.percentile(s, [25, 75])
  fence = q3 + 1.5 * (q3 - q1)
  inside = s[s <= fence]
  return float(inside.max()) if len(inside) > 0 else float(q3)


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Aşama 3A-3B: Küme bazlı yakıt istatistikleri ve Kruskal-Wallis testi."
  )
  parser.add_argument(
      "--data-dir",
      type=Path,
      default=DEFAULT_DATA_DIR,
      help="clusters.parquet ve fuel.parquet dosyalarının bulunduğu klasör.",
  )
  parser.add_argument(
      "--results-dir",
      type=Path,
      default=DEFAULT_RESULTS_DIR,
      help="Özet CSV çıktısının kaydedileceği klasör.",
  )
  parser.add_argument(
      "--mass-scenario",
      type=float,
      default=0.8,
      help="Değerlendirilecek MTOW kütle oranı senaryosu (varsayılan: 0.8).",
  )
  args = parser.parse_args()

  clusters_path = args.data_dir / "clusters.parquet"
  fuel_path = args.data_dir / "fuel.parquet"
  flights_path = args.data_dir / "istanbul_flights_features_oct2026.parquet"
  out_csv_path = args.results_dir / "cluster_fuel_stats.csv"

  df_cl = pd.read_parquet(clusters_path).drop_duplicates("flight_id")
  df_fuel = pd.read_parquet(fuel_path)
  df_f08 = df_fuel[
      np.isclose(df_fuel["mass_scenario"], args.mass_scenario)
  ].drop_duplicates("flight_id")

  df_merged = df_f08.merge(
      df_cl[["flight_id", "airport", "cluster_kmeans", "is_holding"]],
      on="flight_id",
      how="inner",
  ).dropna(subset=["extra_fuel_kg", "cluster_kmeans"])

  if flights_path.exists():
    df_geom = pd.read_parquet(
        flights_path,
        columns=["flight_id", "path_extension_ratio", "direct_dist_km"],
    ).drop_duplicates("flight_id")
    df_merged = df_merged.merge(df_geom, on="flight_id", how="left")
  else:
    df_merged["path_extension_ratio"] = np.nan
    df_merged["direct_dist_km"] = np.nan

  print(
      f"Birleştirilen sefer sayısı (mass_scenario={args.mass_scenario}):"
      f" {len(df_merged):,}"
  )

  all_stats = []
  for ap in ["LTFM", "LTFJ"]:
    sub_ap = df_merged[df_merged["airport"] == ap].copy()
    if sub_ap.empty:
      continue

    groups = [
        grp["extra_fuel_kg"].to_numpy()
        for _, grp in sub_ap.groupby("cluster_kmeans")
        if len(grp) > 0
    ]
    h_stat, p_val = stats.kruskal(*groups)
    eps2 = epsilon_squared_kw(h_stat, len(sub_ap), len(groups))

    prof = (
        sub_ap.groupby("cluster_kmeans")
        .agg(
            n_flights=("extra_fuel_kg", "count"),
            med_path_ext_ratio=("path_extension_ratio", "median"),
            med_direct_dist_km=("direct_dist_km", "median"),
            med_fuel_kg=("fuel_kg", "median"),
            med_ref_fuel_kg=("ref_fuel_kg", "median"),
            min_extra_fuel_kg=("extra_fuel_kg", "min"),
            whislo_extra_fuel_kg=("extra_fuel_kg", tukey_whislo),
            q1_extra_fuel_kg=(
                "extra_fuel_kg",
                lambda s: float(np.percentile(s, 25)),
            ),
            med_extra_fuel_kg=("extra_fuel_kg", "median"),
            q3_extra_fuel_kg=(
                "extra_fuel_kg",
                lambda s: float(np.percentile(s, 75)),
            ),
            whishi_extra_fuel_kg=("extra_fuel_kg", tukey_whishi),
            max_extra_fuel_kg=("extra_fuel_kg", "max"),
            iqr_extra_fuel_kg=(
                "extra_fuel_kg",
                lambda s: np.percentile(s, 75) - np.percentile(s, 25),
            ),
            mean_extra_fuel_kg=("extra_fuel_kg", "mean"),
            med_co2_kg=("co2_kg", "median"),
            holding_pct=("is_holding", lambda s: float(np.mean(s) * 100.0)),
        )
        .sort_values("med_extra_fuel_kg")
        .reset_index()
    )
    prof.insert(0, "airport", ap)
    prof["share_pct"] = (prof["n_flights"] / len(sub_ap)) * 100.0
    prof["kruskal_H"] = round(float(h_stat), 4)
    prof["kruskal_pvalue"] = float(p_val)
    prof["epsilon_squared"] = round(float(eps2), 4)

    round_cols = [
        "share_pct",
        "med_path_ext_ratio",
        "med_direct_dist_km",
        "med_fuel_kg",
        "med_ref_fuel_kg",
        "min_extra_fuel_kg",
        "whislo_extra_fuel_kg",
        "q1_extra_fuel_kg",
        "med_extra_fuel_kg",
        "q3_extra_fuel_kg",
        "whishi_extra_fuel_kg",
        "max_extra_fuel_kg",
        "iqr_extra_fuel_kg",
        "mean_extra_fuel_kg",
        "med_co2_kg",
        "holding_pct",
    ]
    prof[round_cols] = prof[round_cols].round(3)

    col_order = [
        "airport",
        "cluster_kmeans",
        "n_flights",
        "share_pct",
        "med_path_ext_ratio",
        "med_direct_dist_km",
        "med_fuel_kg",
        "med_ref_fuel_kg",
        "min_extra_fuel_kg",
        "whislo_extra_fuel_kg",
        "q1_extra_fuel_kg",
        "med_extra_fuel_kg",
        "q3_extra_fuel_kg",
        "whishi_extra_fuel_kg",
        "max_extra_fuel_kg",
        "iqr_extra_fuel_kg",
        "mean_extra_fuel_kg",
        "med_co2_kg",
        "holding_pct",
        "kruskal_H",
        "kruskal_pvalue",
        "epsilon_squared",
    ]
    prof = prof[col_order]
    all_stats.append(prof)

    print(f"\n================ {ap} KÜME YAKIT ÖZETİ & KRUSKAL-WALLIS ================")
    print(
        prof[
            [
                "cluster_kmeans",
                "n_flights",
                "min_extra_fuel_kg",
                "q1_extra_fuel_kg",
                "med_extra_fuel_kg",
                "q3_extra_fuel_kg",
                "max_extra_fuel_kg",
                "iqr_extra_fuel_kg",
            ]
        ].to_string(index=False)
    )
    print(
        f"Kruskal-Wallis H = {h_stat:.4f}, p-değeri = {p_val:.4e},"
        f" epsilon-kare (ε²) = {eps2:.4f}"
    )

  df_stats = pd.concat(all_stats, ignore_index=True)
  args.results_dir.mkdir(parents=True, exist_ok=True)
  df_stats.to_csv(out_csv_path, index=False)
  print(f"\n[3AB] Küme yakıt istatistikleri kaydedildi: {out_csv_path}")


if __name__ == "__main__":
  main()
