"""03_fuel_openap_3b.py

Aşama 3B — OpenAP Fiziksel Yakıt, CO2 ve Fazladan Yakıt (extra_fuel_kg) Hesabı:
- tracks_with_era5_oct2026.parquet içindeki rüzgâr düzeltmeli gerçek hava hızı (tas_kt),
  irtifa (alt_ft) ve yumuşatılmış dikey hız (vs_fpm) serilerini bloklar halinde okur.
- OpenAP FuelFlow.enroute ile nokta bazlı yakıt akışını (kg/s) yamuk kuralıyla integre eder.
- Ana senaryo 0.8 MTOW (isteğe bağlı duyarlılık için 0.7 / 0.8 / 0.9 MTOW) altında
  fuel_kg ve co2_kg (3.16 * fuel_kg) değerlerini hesaplar.
- Benzer uçuş grubundaki (havalimanı x uçak tipi x giriş mesafesi dilimi, n >= 30)
  alt çeyrek (<= 25. yüzdelik) medyanını referans (ref_fuel_kg) alarak
  extra_fuel_kg = fuel_kg - ref_fuel_kg değerini üretir ve fuel.parquet olarak kaydeder.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
import numpy as np
from openap import Emission, FuelFlow, prop
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"

TRAPZ_FN = getattr(np, "trapezoid", np.trapz)

PREFIX_FALLBACK = {
    "THY": "a320",
    "PGT": "b738",
    "TKJ": "b738",
    "AEE": "a320",
    "QTR": "a359",
    "UAE": "b77w",
    "DLH": "a321",
    "BAW": "a320",
}


def load_aircraft_map(aircraft_db_path: Path) -> dict[str, str]:
  """Varsa OpenSky aircraftDatabase.csv üzerinden icao24 -> typecode sözlüğü yükler."""
  if not aircraft_db_path.exists():
    return {}
  df_ac = pd.read_csv(aircraft_db_path, usecols=["icao24", "typecode"])
  df_ac["icao24"] = df_ac["icao24"].astype(str).str.strip().str.lower()
  df_ac["typecode"] = df_ac["typecode"].astype(str).str.strip().str.lower()
  return (
      df_ac.dropna(subset=["icao24", "typecode"])
      .drop_duplicates("icao24")
      .set_index("icao24")["typecode"]
      .to_dict()
  )


def compute_ref_and_extra(sub_df: pd.DataFrame) -> pd.DataFrame:
  """Alt çeyrek (<= Q25) medyanı ile hiyerarşik referans yakıt ve extra_fuel_kg hesaplar."""
  sub_df = sub_df.copy()
  sub_df["ref_fuel_kg"] = np.nan
  sub_df["ref_group"] = ""
  assigned = pd.Series(False, index=sub_df.index)

  hierarchy = [
      (["airport", "typecode", "dist_bucket"], "ap_type_dist"),
      (["airport", "typecode"], "ap_type"),
      (["airport"], "ap_only"),
  ]

  for cols, label in hierarchy:
    for _, grp_idx in sub_df.groupby(cols, observed=False).groups.items():
      avail_idx = grp_idx[~assigned.loc[grp_idx]]
      if len(avail_idx) >= 30 or label == "ap_only":
        vals = sub_df.loc[avail_idx, "fuel_kg"]
        q25_cutoff = np.nanpercentile(vals, 25)
        low_q_vals = vals[vals <= q25_cutoff]
        ref_val = (
            float(np.nanmedian(low_q_vals))
            if len(low_q_vals) > 0
            else float(np.nanmedian(vals))
        )
        sub_df.loc[avail_idx, "ref_fuel_kg"] = ref_val
        sub_df.loc[avail_idx, "ref_group"] = label
        assigned.loc[avail_idx] = True

  sub_df["extra_fuel_kg"] = sub_df["fuel_kg"] - sub_df["ref_fuel_kg"]
  return sub_df


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Aşama 3B: OpenAP ile fiziksel yakıt, CO2 ve ekstra yakıt hesabı."
  )
  parser.add_argument(
      "--data-dir",
      type=Path,
      default=DEFAULT_DATA_DIR,
      help="Parquet veri dosyalarının bulunduğu dizin.",
  )
  parser.add_argument(
      "--mass-scenarios",
      type=float,
      nargs="+",
      default=[0.8],
      help="MTOW kütle oranı senaryoları (örn. 0.8 veya 0.7 0.8 0.9).",
  )
  parser.add_argument(
      "--block-size",
      type=int,
      default=2000,
      help="Bellek koruması için tek seferde işlenecek uçuş sayısı.",
  )
  args = parser.parse_args()

  flights_path = args.data_dir / "istanbul_flights_features_oct2026.parquet"
  tracks_era5_path = args.data_dir / "tracks_with_era5_oct2026.parquet"
  aircraft_db_path = args.data_dir / "aircraftDatabase.csv"
  out_fuel_path = args.data_dir / "fuel.parquet"

  df_flights = pd.read_parquet(
      flights_path,
      columns=["flight_id", "icao24", "callsign", "airport", "direct_dist_km"],
  ).drop_duplicates("flight_id")

  ac_map = load_aircraft_map(aircraft_db_path)

  def resolve_typecode(row: pd.Series) -> str:
    icao = str(row["icao24"]).strip().lower()
    if icao in ac_map and ac_map[icao] not in ("", "nan", "none"):
      return ac_map[icao]
    pfx = str(row["callsign"]).strip().upper()[:3]
    return PREFIX_FALLBACK.get(pfx, "a320")

  df_flights["typecode"] = df_flights.apply(resolve_typecode, axis=1)
  flight_meta = df_flights.set_index("flight_id").to_dict("index")

  ff_cache: dict[str, FuelFlow] = {}
  mtow_cache: dict[str, float] = {}
  em_cache: dict[str, Emission] = {}
  supported_types = set(prop.available_aircraft())

  def get_openap_models(ac_code: str):
    if ac_code not in ff_cache:
      ff_cache[ac_code] = FuelFlow(ac_code, use_synonym=True)
    if ac_code not in mtow_cache:
      mtow_cache[ac_code] = float(prop.aircraft(ac_code)["mtow"])
    if ac_code not in em_cache:
      em_cache[ac_code] = Emission(ac_code)
    return ff_cache[ac_code], mtow_cache[ac_code], em_cache[ac_code]

  print(f"İz verisi okunuyor: {tracks_era5_path}")
  df_tr = pd.read_parquet(
      tracks_era5_path,
      columns=["flight_id", "time", "tas_kt", "alt_ft", "vs_fpm"],
  ).dropna(subset=["flight_id", "time", "tas_kt", "alt_ft", "vs_fpm"])

  all_fids = df_tr["flight_id"].unique()
  records = []

  for start_idx in range(0, len(all_fids), args.block_size):
    batch_fids = set(all_fids[start_idx : start_idx + args.block_size])
    sub_tr = df_tr[df_tr["flight_id"].isin(batch_fids)].sort_values(
        ["flight_id", "time"]
    )

    for fid, g in sub_tr.groupby("flight_id", sort=False):
      meta = flight_meta.get(fid)
      if meta is None or len(g) < 2:
        continue

      t = g["time"].to_numpy(dtype=float)
      valid_t = np.concatenate([[True], np.diff(t) > 0])
      t = t[valid_t]
      if len(t) < 2:
        continue

      tas = np.clip(g["tas_kt"].to_numpy(dtype=float)[valid_t], 80.0, 550.0)
      alt = np.clip(g["alt_ft"].to_numpy(dtype=float)[valid_t], 0.0, 45000.0)
      vs = np.clip(g["vs_fpm"].to_numpy(dtype=float)[valid_t], -5000.0, 5000.0)

      ac = meta["typecode"]
      ff, mtow, em = get_openap_models(ac)
      is_direct_ac = ac in supported_types

      for m_ratio in args.mass_scenarios:
        flow_kg_s = np.asarray(
            ff.enroute(mass=mtow * m_ratio, tas=tas, alt=alt, vs=vs),
            dtype=float,
        )
        mask_ok = np.isfinite(flow_kg_s) & (flow_kg_s >= 0)
        if np.sum(mask_ok) < 2:
          continue

        fuel_kg = float(TRAPZ_FN(flow_kg_s[mask_ok], t[mask_ok]))
        co2_kg = float(3.16 * fuel_kg)
        co2_openap_kg = float(
            TRAPZ_FN(em.co2(flow_kg_s[mask_ok]) / 1000.0, t[mask_ok])
        )

        records.append({
            "flight_id": fid,
            "typecode": ac,
            "direct_openap_model": is_direct_ac,
            "mass_scenario": float(m_ratio),
            "fuel_kg": fuel_kg,
            "co2_kg": co2_kg,
            "co2_openap_kg": co2_openap_kg,
            "airport": meta["airport"],
            "direct_dist_km": meta["direct_dist_km"],
        })

    done = min(start_idx + args.block_size, len(all_fids))
    print(
        f"  Blok {start_idx // args.block_size + 1}:"
        f" {done:,}/{len(all_fids):,} sefer işlendi."
    )
    del sub_tr
    gc.collect()

  del df_tr
  gc.collect()

  df_fuel = pd.DataFrame(records)
  df_fuel["dist_bucket"] = np.where(
      df_fuel["direct_dist_km"] < 100.0, "lt100km", "ge100km"
  )

  scenario_parts = [
      compute_ref_and_extra(grp)
      for _, grp in df_fuel.groupby("mass_scenario", sort=False)
  ]
  df_fuel = pd.concat(scenario_parts, ignore_index=True)

  fuel_out_cols = [
      "flight_id",
      "typecode",
      "mass_scenario",
      "fuel_kg",
      "ref_fuel_kg",
      "extra_fuel_kg",
      "co2_kg",
      "ref_group",
  ]
  args.data_dir.mkdir(parents=True, exist_ok=True)
  df_fuel[fuel_out_cols].to_parquet(out_fuel_path, index=False)
  print(
      f"\n[3B] fuel.parquet kaydedildi: {out_fuel_path}"
      f" ({len(df_fuel):,} satır)"
  )


if __name__ == "__main__":
  main()
