"""06_ablation_fi.py

Aşama 3C — Kademeli Özellik Analizi (Ablation) ve Test Permütasyon Önemi:
- Seçilmiş en iyi HistGradientBoostingRegressor hiperparametreleriyle özellik gruplarını
  sırayla (a -> a+b -> a+b+c -> a+b+c+d) hem 5-katlı GroupKFold CV hem de 25–31 Ekim
  test seti üzerinde değerlendirerek results/ablation_results.csv çıktısını üretir.
- Tam model (models/best_hgb_model.joblib; yoksa tam özellik setiyle eğitilen model)
  üzerinden test setinde permutation_importance (MAE artışı, kg) hesaplayarak
  results/feature_importance.csv dosyasına kaydeder.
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
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"

BEST_HGB_PARAMS = {
    "max_iter": 400,
    "learning_rate": 0.05,
    "max_depth": 5,
    "min_samples_leaf": 50,
    "l2_regularization": 10.0,
    "random_state": 42,
}

STEP_SPECS = [
    (
        "a",
        ["airport", "typecode", "airline_prefix"],
        ["direct_dist_km"],
    ),
    (
        "a+b",
        ["airport", "typecode", "airline_prefix"],
        ["direct_dist_km", "hour_sin", "hour_cos", "day_of_week"],
    ),
    (
        "a+b+c",
        ["airport", "typecode", "airline_prefix"],
        [
            "direct_dist_km",
            "hour_sin",
            "hour_cos",
            "day_of_week",
            "hourly_traffic_density",
        ],
    ),
    (
        "a+b+c+d",
        ["airport", "typecode", "airline_prefix"],
        [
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
        ],
    ),
]


def load_splits(
    flights_path: Path, fuel_path: Path, mass_scenario: float = 0.8
) -> tuple[pd.DataFrame, pd.DataFrame]:
  """0.8 MTOW hedefiyle sızıntısız eğitim (1-24 Ekim, 13-17 hariç) ve test (25-31 Ekim) setlerini hazırlar."""
  df_f = pd.read_parquet(flights_path).drop_duplicates("flight_id")
  df_fuel = pd.read_parquet(fuel_path)
  df_fuel_08 = df_fuel[
      np.isclose(df_fuel["mass_scenario"], mass_scenario)
  ].drop_duplicates("flight_id")

  df = df_f.merge(
      df_fuel_08[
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


def build_pipeline(cats: list[str], nums: list[str]) -> Pipeline:
  """Verilen kategorik ve sayısal sütunlar için sızıntısız Pipeline döndürür."""
  pre = ColumnTransformer([
      (
          "cat",
          OneHotEncoder(handle_unknown="ignore", sparse_output=False),
          cats,
      ),
      ("num", StandardScaler(), nums),
  ])
  return Pipeline([
      ("pre", pre),
      ("m", HistGradientBoostingRegressor(**BEST_HGB_PARAMS)),
  ])


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Aşama 3C: Ablation (a -> a+b+c+d) ve test permütasyon önemi."
  )
  parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
  parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
  parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
  parser.add_argument("--n-repeats", type=int, default=5)
  parser.add_argument("--n-jobs", type=int, default=2)
  args = parser.parse_args()

  t0 = time.time()

  flights_path = args.data_dir / "istanbul_flights_features_oct2026.parquet"
  fuel_path = args.data_dir / "fuel.parquet"
  model_path = args.models_dir / "best_hgb_model.joblib"
  ablation_out_path = args.results_dir / "ablation_results.csv"
  fi_out_path = args.results_dir / "feature_importance.csv"

  train_df, test_df = load_splits(flights_path, fuel_path)
  y_train = train_df["extra_fuel_kg"].to_numpy(dtype=float)
  y_test = test_df["extra_fuel_kg"].to_numpy(dtype=float)
  groups_train = train_df["day_str"].to_numpy()

  cv = GroupKFold(n_splits=5)
  base_mae = float(
      mean_absolute_error(y_test, np.full(len(y_test), np.mean(y_train)))
  )

  ablation_rows = []
  last_full_pipe = None

  for step_name, cats, nums in STEP_SPECS:
    cols = cats + nums
    x_tr = train_df[cols]
    x_te = test_df[cols]

    cv_maes = []
    for tr_idx, va_idx in cv.split(x_tr, y_train, groups=groups_train):
      pipe_fold = build_pipeline(cats, nums)
      pipe_fold.fit(x_tr.iloc[tr_idx], y_train[tr_idx])
      va_pred = pipe_fold.predict(x_tr.iloc[va_idx])
      cv_maes.append(mean_absolute_error(y_train[va_idx], va_pred))

    pipe_full = build_pipeline(cats, nums)
    pipe_full.fit(x_tr, y_train)
    te_pred = pipe_full.predict(x_te)
    last_full_pipe = pipe_full

    te_mae = float(mean_absolute_error(y_test, te_pred))
    te_rmse = float(np.sqrt(mean_squared_error(y_test, te_pred)))
    te_r2 = float(r2_score(y_test, te_pred))
    imp_pct = ((base_mae - te_mae) / base_mae * 100.0) if base_mae > 0 else 0.0

    ablation_rows.append({
        "feature_set": step_name,
        "num_input_cols": len(cols),
        "cv_MAE_kg": round(float(np.mean(cv_maes)), 3),
        "test_MAE_kg": round(te_mae, 3),
        "test_RMSE_kg": round(te_rmse, 3),
        "test_R2": round(te_r2, 4),
        "improvement_vs_mean_pct": round(imp_pct, 2),
    })
    print(
        f"[{step_name}] CV MAE: {np.mean(cv_maes):.3f} | Test MAE:"
        f" {te_mae:.3f} | R2: {te_r2:.4f}"
    )

  args.results_dir.mkdir(parents=True, exist_ok=True)
  df_ablation = pd.DataFrame(ablation_rows)
  df_ablation.to_csv(ablation_out_path, index=False)

  full_cols = STEP_SPECS[-1][1] + STEP_SPECS[-1][2]
  best_model = (
      joblib.load(model_path) if model_path.exists() else last_full_pipe
  )

  perm = permutation_importance(
      best_model,
      test_df[full_cols],
      y_test,
      scoring="neg_mean_absolute_error",
      n_repeats=args.n_repeats,
      random_state=42,
      n_jobs=args.n_jobs,
  )

  fi_df = (
      pd.DataFrame({
          "feature": full_cols,
          "mae_increase_kg_mean": perm.importances_mean,
          "mae_increase_kg_std": perm.importances_std,
      })
      .sort_values("mae_increase_kg_mean", ascending=False)
      .reset_index(drop=True)
  )
  fi_df.to_csv(fi_out_path, index=False)

  print(f"\n[3C] Ablation ve Permütasyon Önemi tamamlandı ({time.time() - t0:.1f} sn)")
  print("\n--- Ablation Tablosu ---")
  print(df_ablation.to_string(index=False))
  print("\n--- Özellik Önemi (İlk 10) ---")
  print(fi_df.head(10).to_string(index=False))


if __name__ == "__main__":
  main()
