"""05_train_model_3c.py

Aşama 3C — Sızıntısız Fazladan Yakıt (extra_fuel_kg) Tahmin Modeli:
- Sefer özellik tablosu ile OpenAP 0.8 MTOW yakıt tablosunu birleştirir.
- Veri sızıntısını önlemek için süre, kat edilen mesafe, uzama oranı ve küme etiketlerini
  kullanmaz; yalnızca uçuş kimliği/giriş mesafesi, döngüsel zaman, trafik yoğunluğu ve
  ERA5 meteoroloji değişkenlerini girdi alır.
- 13–17 Ekim veri boşluğunu hariç tutarak 1–24 Ekim (19 gün / 17.544 satır) üzerinde
  gün bazlı 5-katlı GroupKFold + RandomizedSearchCV ile HistGradientBoostingRegressor eğitir.
- 25–31 Ekim (7 gün / 4.467 satır) test setinde Mean_Baseline ile karşılaştırarak
  results/metrics.csv, data/predictions.parquet ve models/best_hgb_model.joblib üretir.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"


def prepare_modeling_dataframe(
    flights_path: Path, fuel_path: Path, mass_scenario: float = 0.8
) -> tuple[pd.DataFrame, pd.DataFrame]:
  """Modelleme özelliklerini türetir ve gün bazlı Eğitim/CV (1-24 Ekim) ile Test (25-31 Ekim) ayırır."""
  df_f = pd.read_parquet(flights_path).drop_duplicates("flight_id")
  df_fuel = pd.read_parquet(fuel_path)
  df_fuel_sel = df_fuel[
      np.isclose(df_fuel["mass_scenario"], mass_scenario)
  ].drop_duplicates("flight_id")

  df = df_f.merge(
      df_fuel_sel[
          ["flight_id", "typecode", "fuel_kg", "ref_fuel_kg", "extra_fuel_kg"]
      ],
      on="flight_id",
      how="inner",
  )

  dt = pd.to_datetime(df["landing_time_utc"], utc=True)
  df["day_num"] = dt.dt.day
  df["day_str"] = dt.dt.strftime("%Y-%m-%d")
  df["day_of_week"] = dt.dt.dayofweek
  hour_val = dt.dt.hour + dt.dt.minute / 60.0
  df["hour_sin"] = np.sin(2.0 * np.pi * hour_val / 24.0)
  df["hour_cos"] = np.cos(2.0 * np.pi * hour_val / 24.0)

  wdir_rad = np.deg2rad(pd.to_numeric(df["wind_dir_10m"], errors="coerce"))
  df["wind_dir_sin"] = np.sin(wdir_rad)
  df["wind_dir_cos"] = np.cos(wdir_rad)
  df["airline_prefix"] = (
      df["callsign"].astype(str).str.strip().str.upper().str[:3]
  )

  df_model = df.dropna(subset=["extra_fuel_kg", "day_num", "day_str"]).copy()
  is_gap = df_model["day_num"].between(13, 17)
  is_test = df_model["day_num"] >= 25
  is_train = (~is_gap) & (~is_test)

  train_df = df_model.loc[is_train].copy().reset_index(drop=True)
  test_df = df_model.loc[is_test].copy().reset_index(drop=True)
  return train_df, test_df


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Aşama 3C: HistGradientBoostingRegressor eğitimi ve test değerlendirmesi."
  )
  parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
  parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
  parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
  parser.add_argument("--n-iter", type=int, default=10)
  parser.add_argument("--n-jobs", type=int, default=2)
  args = parser.parse_args()

  t0 = time.time()

  flights_path = args.data_dir / "istanbul_flights_features_oct2026.parquet"
  fuel_path = args.data_dir / "fuel.parquet"
  preds_out_path = args.data_dir / "predictions.parquet"
  metrics_out_path = args.results_dir / "metrics.csv"
  model_out_path = args.models_dir / "best_hgb_model.joblib"

  train_df, test_df = prepare_modeling_dataframe(flights_path, fuel_path)
  print(
      f"Eğitim/CV: {len(train_df):,} satır ({train_df['day_str'].nunique()} gün)"
      f" | Test: {len(test_df):,} satır ({test_df['day_str'].nunique()} gün)"
  )

  cat_cols = ["airport", "typecode", "airline_prefix"]
  num_cols = [
      "direct_dist_km",
      "hour_sin",
      "hour_cos",
      "day_of_week",
      "hourly_traffic_density",
      "wind_speed_10m",
      "wind_dir_sin",
      "wind_dir_cos",
      "cape",
      "wind_speed_850hPa",
  ]
  all_feat_cols = cat_cols + num_cols
  target_col = "extra_fuel_kg"

  x_train = train_df[all_feat_cols]
  y_train = train_df[target_col].to_numpy(dtype=float)
  groups_train = train_df["day_str"].to_numpy()

  x_test = test_df[all_feat_cols]
  y_test = test_df[target_col].to_numpy(dtype=float)

  pre = ColumnTransformer([
      (
          "cat",
          OneHotEncoder(handle_unknown="ignore", sparse_output=False),
          cat_cols,
      ),
      ("num", StandardScaler(), num_cols),
  ])

  hgb_pipe = Pipeline([
      ("pre", pre),
      ("m", HistGradientBoostingRegressor(random_state=42)),
  ])

  hgb_grid = {
      "m__max_iter": [200, 400, 700],
      "m__learning_rate": [0.02, 0.05, 0.1],
      "m__max_depth": [3, 5, 8, None],
      "m__min_samples_leaf": [15, 30, 50],
      "m__l2_regularization": [0.0, 1.0, 10.0],
  }

  search = RandomizedSearchCV(
      hgb_pipe,
      param_distributions=hgb_grid,
      n_iter=args.n_iter,
      cv=GroupKFold(n_splits=5),
      random_state=42,
      scoring="neg_mean_absolute_error",
      n_jobs=args.n_jobs,
      verbose=1,
  )
  search.fit(x_train, y_train, groups=groups_train)

  args.models_dir.mkdir(parents=True, exist_ok=True)
  joblib.dump(search.best_estimator_, model_out_path)

  pred_hgb_test = search.predict(x_test)
  mean_val = float(np.mean(y_train))
  pred_mean_test = np.full(len(y_test), mean_val, dtype=float)
  base_mae = float(mean_absolute_error(y_test, pred_mean_test))

  rows = []
  pred_rows = []
  for name, y_hat in [
      ("Mean_Baseline", pred_mean_test),
      ("HistGradientBoosting", pred_hgb_test),
  ]:
    mae = float(mean_absolute_error(y_test, y_hat))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_hat)))
    r2 = float(r2_score(y_test, y_hat))
    imp = ((base_mae - mae) / base_mae * 100.0) if base_mae > 0 else 0.0
    rows.append({
        "model": name,
        "test_MAE_kg": round(mae, 3),
        "test_RMSE_kg": round(rmse, 3),
        "test_R2": round(r2, 4),
        "improvement_vs_mean_pct": round(imp, 2),
        "elapsed_sec": round(time.time() - t0, 1),
    })
    for fid, yt, yp in zip(test_df["flight_id"], y_test, y_hat):
      pred_rows.append({
          "flight_id": fid,
          "split": "test",
          "model": name,
          "y_true": float(yt),
          "y_pred": float(yp),
      })

  args.results_dir.mkdir(parents=True, exist_ok=True)
  args.data_dir.mkdir(parents=True, exist_ok=True)

  df_metrics = pd.DataFrame(rows)
  df_metrics.to_csv(metrics_out_path, index=False)
  pd.DataFrame(pred_rows).to_parquet(preds_out_path, index=False)

  print(
      f"\n[3C] Eğitim tamamlandı ({time.time() - t0:.1f} sn) | En iyi"
      f" parametreler: {search.best_params_}"
  )
  print(df_metrics.to_string(index=False))


if __name__ == "__main__":
  main()
