"""01_prepare_features.py

Ham OpenSky durum vektörü (state-vector) ve ERA5 NetCDF verilerinden:
  1) Saatlik ERA5 hava durumu tablosunu (istanbul_weather_oct2026_hourly.parquet),
  2) Sefer bazlı yaklaşma özellik tablosunu (istanbul_flights_features_oct2026.parquet),
  3) Aşama 3.0 kalite filtresinden geçmiş yaklaşma izlerini (clean_approach_tracks_oct2026.parquet),
  4) ERA5 rüzgârı ile düzeltilmiş OpenAP girdi izlerini (tracks_with_era5_oct2026.parquet)
üretir veya mevcut dosyaların bütünlüğünü doğrular.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import xarray as xr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"

AIRPORTS = {
    "LTFM": {"lat": 41.275, "lon": 28.750},
    "LTFJ": {"lat": 40.898, "lon": 29.309},
}


def apply_stage30_clean_mask(df: pd.DataFrame) -> pd.Series:
  """Rehber Bölüm 2.2 / Aşama 3.0 fiziksel tutarlılık ve parça temizlik maskesi."""
  return (
      df["path_extension_ratio"].between(1.0, 3.0, inclusive="both")
      & df["avg_velocity_mps"].between(60.0, 200.0, inclusive="both")
      & (df["duration_min"] >= 8.0)
      & (df["distance_flown_km"] >= 20.0)
      & (df["total_heading_change_deg"] <= 1500.0)
      & (~df["flight_id"].astype(str).str.contains(r"_(?:1|2|3|4)$", regex=True))
  )


def haversine_np(lat1, lon1, lat2, lon2):
  """Derece cinsinden koordinatlar arası büyük daire mesafesi (km)."""
  earth_radius_km = 6371.0
  phi1, phi2 = np.radians(lat1), np.radians(lat2)
  dphi = np.radians(lat2 - lat1)
  dlam = np.radians(lon2 - lon1)
  a = (
      np.sin(dphi / 2.0) ** 2
      + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
  )
  return 2.0 * earth_radius_km * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))


def build_hourly_weather(
    era5_sfc_path: Path, era5_pl_path: Path, out_weather_path: Path
) -> None:
  """ERA5 yüzey ve basınç seviyesi NetCDF dosyalarından saatlik özet üretir."""
  ds_surf = xr.open_dataset(era5_sfc_path)
  ds_pres = xr.open_dataset(era5_pl_path)

  surf_mean = ds_surf.mean(dim=["latitude", "longitude"])
  pres_mean = ds_pres.mean(dim=["latitude", "longitude"])

  df_surf = surf_mean[["u10", "v10", "cape", "d2m"]].to_dataframe().reset_index()
  df_pres = pres_mean[["u", "v", "q"]].to_dataframe().reset_index()

  df_pres_pivot = df_pres.pivot(
      index="valid_time", columns="pressure_level", values=["u", "v", "q"]
  )
  df_pres_pivot.columns = [
      f"{var}_{int(lvl)}hPa" for var, lvl in df_pres_pivot.columns
  ]
  df_pres_pivot = df_pres_pivot.reset_index()

  df_weather = pd.merge(df_surf, df_pres_pivot, on="valid_time")
  df_weather["wind_speed_10m"] = np.sqrt(
      df_weather["u10"] ** 2 + df_weather["v10"] ** 2
  )
  df_weather["wind_dir_10m"] = (
      270.0 - np.rad2deg(np.arctan2(df_weather["v10"], df_weather["u10"]))
  ) % 360.0
  df_weather["wind_speed_850hPa"] = np.sqrt(
      df_weather["u_850hPa"] ** 2 + df_weather["v_850hPa"] ** 2
  )
  df_weather["wind_speed_700hPa"] = np.sqrt(
      df_weather["u_700hPa"] ** 2 + df_weather["v_700hPa"] ** 2
  )
  df_weather["timestamp_hour"] = (
      pd.to_datetime(df_weather["valid_time"]).astype("int64") // 10**9
  )

  ds_surf.close()
  ds_pres.close()

  df_weather.to_parquet(out_weather_path, index=False)
  print(
      f"[1A] Saatlik ERA5 tablosu oluşturuldu: {out_weather_path}"
      f" ({len(df_weather):,} saat)"
  )


def _process_single_flight(
    flight_df: pd.DataFrame, flight_id: str, weather_dict: dict
) -> dict | None:
  """Tek bir aday iz segmentinin LTFM/LTFJ inişi olup olmadığını doğrular ve özetler."""
  if len(flight_df) < 25:
    return None

  first_pt = flight_df.iloc[0]
  last_pt = flight_df.iloc[-1]

  if first_pt["baroaltitude"] < 1000 or last_pt["baroaltitude"] > 450:
    return None
  if (first_pt["baroaltitude"] - last_pt["baroaltitude"]) < 600:
    return None

  dist_ltfm = haversine_np(
      last_pt["lat"],
      last_pt["lon"],
      AIRPORTS["LTFM"]["lat"],
      AIRPORTS["LTFM"]["lon"],
  )
  dist_ltfj = haversine_np(
      last_pt["lat"],
      last_pt["lon"],
      AIRPORTS["LTFJ"]["lat"],
      AIRPORTS["LTFJ"]["lon"],
  )

  if dist_ltfm < 12.0:
    airport = "LTFM"
    ref_lat, ref_lon = AIRPORTS["LTFM"]["lat"], AIRPORTS["LTFM"]["lon"]
  elif dist_ltfj < 12.0:
    airport = "LTFJ"
    ref_lat, ref_lon = AIRPORTS["LTFJ"]["lat"], AIRPORTS["LTFJ"]["lon"]
  else:
    return None

  lats = flight_df["lat"].to_numpy()
  lons = flight_df["lon"].to_numpy()
  headings = flight_df["heading"].dropna().to_numpy()

  step_dists = haversine_np(lats[:-1], lons[:-1], lats[1:], lons[1:])
  distance_flown_km = float(np.sum(step_dists))
  direct_dist_km = float(
      haversine_np(first_pt["lat"], first_pt["lon"], ref_lat, ref_lon)
  )
  if direct_dist_km < 1.0:
    return None

  path_extension_ratio = distance_flown_km / direct_dist_km
  duration_min = (last_pt["time"] - first_pt["time"]) / 60.0
  if duration_min < 3.0 or duration_min > 60.0:
    return None

  if len(headings) > 1:
    angle_diffs = np.abs((np.diff(headings) + 180.0) % 360.0 - 180.0)
    total_heading_change = float(np.sum(angle_diffs))
  else:
    total_heading_change = 0.0

  holding = bool((total_heading_change > 540.0) or (path_extension_ratio > 1.45))

  landing_time = int(last_pt["time"])
  landing_hour_ts = (landing_time // 3600) * 3600
  weather = weather_dict.get(landing_hour_ts, {})

  return {
      "flight_id": flight_id,
      "callsign": str(first_pt["callsign"]).strip(),
      "icao24": str(first_pt["icao24"]).strip(),
      "airport": airport,
      "start_time": int(first_pt["time"]),
      "end_time": landing_time,
      "landing_time_utc": pd.to_datetime(landing_time, unit="s", utc=True),
      "duration_min": round(duration_min, 2),
      "distance_flown_km": round(distance_flown_km, 2),
      "direct_dist_km": round(direct_dist_km, 2),
      "path_extension_ratio": round(path_extension_ratio, 3),
      "total_heading_change_deg": round(total_heading_change, 1),
      "holding_detected": holding,
      "avg_velocity_mps": round(float(flight_df["velocity"].mean()), 2),
      "wind_speed_10m": weather.get("wind_speed_10m", np.nan),
      "wind_dir_10m": weather.get("wind_dir_10m", np.nan),
      "cape": weather.get("cape", np.nan),
      "wind_speed_850hPa": weather.get("wind_speed_850hPa", np.nan),
  }


def build_flight_features_from_daily(
    daily_dir: Path, weather_path: Path, out_flights_path: Path
) -> None:
  """Günlük OpenSky Parquet dosyalarından sefer bazlı özellik tablosunu üretir."""
  df_weather = pd.read_parquet(weather_path)
  df_weather["timestamp_hour"] = df_weather["timestamp_hour"].astype("int64")
  weather_dict = df_weather.set_index("timestamp_hour").to_dict("index")

  daily_files = sorted(daily_dir.glob("ltfm_ltfj_*.parquet"))
  if not daily_files:
    raise FileNotFoundError(
        f"Günlük Parquet dosyaları bulunamadı: {daily_dir}/ltfm_ltfj_*.parquet"
    )

  all_landings = []
  cols = [
      "icao24",
      "callsign",
      "time",
      "lat",
      "lon",
      "baroaltitude",
      "velocity",
      "heading",
  ]

  for idx, pq_file in enumerate(daily_files, 1):
    df_day = pd.read_parquet(pq_file, columns=cols)
    low_icaos = df_day.loc[df_day["baroaltitude"] < 500, "icao24"].unique()
    if len(low_icaos) == 0:
      del df_day
      continue

    df_day = df_day[df_day["icao24"].isin(low_icaos)].copy()
    df_day = df_day[df_day["callsign"].astype(str).str.len() > 2].sort_values(
        ["icao24", "time"]
    )

    day_tag = pq_file.name[10:20]
    day_count = 0
    for (icao, callsign), grp in df_day.groupby(["icao24", "callsign"]):
      flight_idx = (grp["time"].diff() > 900).cumsum()
      for sub_id, f_df in grp.groupby(flight_idx):
        fid = f"{day_tag}_{icao}_{callsign}_{sub_id}"
        rec = _process_single_flight(f_df, fid, weather_dict)
        if rec is not None:
          all_landings.append(rec)
          day_count += 1

    print(f"  [{idx:02d}/{len(daily_files)}] {pq_file.name} -> {day_count:,} iniş")
    del df_day
    gc.collect()

  df_out = pd.DataFrame(all_landings)
  df_out["landing_hour_utc"] = df_out["landing_time_utc"].dt.floor("h")
  traffic = (
      df_out.groupby(["airport", "landing_hour_utc"])
      .size()
      .rename("hourly_traffic_density")
  )
  df_out = df_out.merge(traffic, on=["airport", "landing_hour_utc"], how="left")
  df_out.to_parquet(out_flights_path, index=False)
  print(
      f"[1B] Sefer özellik tablosu oluşturuldu: {out_flights_path}"
      f" ({len(df_out):,} sefer)"
  )


def build_clean_approach_tracks(
    flights_path: Path, raw_tracks_path: Path, out_clean_tracks_path: Path
) -> None:
  """Ham iz tablosunu Aşama 3.0 temiz sefer pencerelerine RAM korumalı olarak süzer."""
  df_flights = pd.read_parquet(flights_path)
  df_f = df_flights.loc[apply_stage30_clean_mask(df_flights)].copy()
  df_f["start_time"] = df_f["start_time"].astype("int64")
  df_f["end_time"] = df_f["end_time"].astype("int64")

  valid_icaos = set(df_f["icao24"].dropna().unique())
  flights_by_icao = {
      icao: grp[["flight_id", "airport", "start_time", "end_time"]].to_dict(
          "records"
      )
      for icao, grp in df_f.groupby("icao24", sort=False)
  }
  print(
      f"[1C] Temiz sefer sayısı: {len(df_f):,} | Benzersiz icao24:"
      f" {len(valid_icaos):,}"
  )

  pf = pq.ParquetFile(raw_tracks_path)
  track_cols = [
      "icao24",
      "callsign",
      "time",
      "lat",
      "lon",
      "baroaltitude",
      "velocity",
      "heading",
      "vertrate",
  ]

  if out_clean_tracks_path.exists():
    out_clean_tracks_path.unlink()

  writer = None
  total_matched = 0

  try:
    for batch_idx, batch in enumerate(
        pf.iter_batches(batch_size=500_000, columns=track_cols), 1
    ):
      b_df = batch.to_pandas()
      b_df = b_df[b_df["icao24"].isin(valid_icaos)].copy()
      if b_df.empty:
        del batch, b_df
        continue

      b_df["time"] = pd.to_numeric(b_df["time"], errors="coerce")
      b_df = b_df.dropna(subset=["time", "baroaltitude", "velocity"])
      b_df["time"] = b_df["time"].astype("int64")

      matched_parts = []
      for icao, sub_pts in b_df.groupby("icao24", sort=False):
        t_vals = sub_pts["time"].to_numpy()
        for fw in flights_by_icao.get(icao, []):
          in_win = (t_vals >= fw["start_time"]) & (t_vals <= fw["end_time"])
          if np.any(in_win):
            part = sub_pts.loc[in_win].copy()
            part["flight_id"] = fw["flight_id"]
            part["airport"] = fw["airport"]
            matched_parts.append(part)

      if matched_parts:
        out_b = pd.concat(matched_parts, ignore_index=True)
        out_b["dt_utc"] = pd.to_datetime(out_b["time"], unit="s", utc=True)
        out_b["hour_utc"] = out_b["dt_utc"].dt.floor("h")
        out_b["level_hpa"] = np.select(
            [out_b["baroaltitude"] < 1500.0, out_b["baroaltitude"] <= 3000.0],
            [925, 850],
            default=700,
        )

        tbl = pa.Table.from_pandas(out_b, preserve_index=False)
        if writer is None:
          writer = pq.ParquetWriter(
              out_clean_tracks_path, tbl.schema, compression="snappy"
          )
        writer.write_table(tbl)
        total_matched += len(out_b)

      if batch_idx % 20 == 0:
        print(f"  Batch {batch_idx} | Eşleşen iz satırı: {total_matched:,}")

      del batch, b_df, matched_parts
      gc.collect()
  finally:
    if writer is not None:
      writer.close()

  print(
      f"[1C] Temiz yaklaşma izleri kaydedildi: {out_clean_tracks_path}"
      f" ({total_matched:,} satır)"
  )


def build_tracks_with_era5(
    clean_tracks_path: Path,
    era5_sfc_path: Path,
    era5_pl_path: Path,
    out_tracks_era5_path: Path,
) -> None:
  """Yaklaşma izlerini ERA5 rüzgâr vektörleriyle eşleştirip OpenAP birimlerine çevirir."""
  ds_sfc = xr.open_dataset(era5_sfc_path)
  ds_pl = xr.open_dataset(era5_pl_path)

  sfc_times = pd.to_datetime(ds_sfc["valid_time"].values).tz_localize(None)
  pl_times = pd.to_datetime(ds_pl["valid_time"].values).tz_localize(None)

  pf = pq.ParquetFile(clean_tracks_path)
  if out_tracks_era5_path.exists():
    out_tracks_era5_path.unlink()

  writer = None
  total_rows = 0

  try:
    for batch_idx, batch in enumerate(pf.iter_batches(batch_size=500_000), 1):
      df_b = batch.to_pandas()
      hr = pd.to_datetime(df_b["hour_utc"], utc=True).dt.tz_localize(None)
      lats_xr = xr.DataArray(df_b["lat"].to_numpy(), dims="points")
      lons_xr = xr.DataArray(df_b["lon"].to_numpy(), dims="points")

      ds_sfc_aligned = ds_sfc.assign_coords(valid_time=sfc_times).sel(
          valid_time=xr.DataArray(hr.to_numpy(), dims="points"),
          method="nearest",
      )
      ds_pl_aligned = ds_pl.assign_coords(valid_time=pl_times).sel(
          valid_time=xr.DataArray(hr.to_numpy(), dims="points"),
          method="nearest",
      )

      u10 = (
          ds_sfc_aligned["u10"]
          .sel(latitude=lats_xr, longitude=lons_xr, method="nearest")
          .to_numpy()
      )
      v10 = (
          ds_sfc_aligned["v10"]
          .sel(latitude=lats_xr, longitude=lons_xr, method="nearest")
          .to_numpy()
      )
      cape = (
          ds_sfc_aligned["cape"]
          .sel(latitude=lats_xr, longitude=lons_xr, method="nearest")
          .to_numpy()
      )

      u850 = (
          ds_pl_aligned["u"]
          .sel(
              pressure_level=850.0,
              latitude=lats_xr,
              longitude=lons_xr,
              method="nearest",
          )
          .to_numpy()
      )
      v850 = (
          ds_pl_aligned["v"]
          .sel(
              pressure_level=850.0,
              latitude=lats_xr,
              longitude=lons_xr,
              method="nearest",
          )
          .to_numpy()
      )
      u700 = (
          ds_pl_aligned["u"]
          .sel(
              pressure_level=700.0,
              latitude=lats_xr,
              longitude=lons_xr,
              method="nearest",
          )
          .to_numpy()
      )
      v700 = (
          ds_pl_aligned["v"]
          .sel(
              pressure_level=700.0,
              latitude=lats_xr,
              longitude=lons_xr,
              method="nearest",
          )
          .to_numpy()
      )

      alt_m = df_b["baroaltitude"].to_numpy()
      u_wind = np.where(
          alt_m < 1500.0, u10, np.where(alt_m <= 3000.0, u850, u700)
      )
      v_wind = np.where(
          alt_m < 1500.0, v10, np.where(alt_m <= 3000.0, v850, v700)
      )

      df_b["u_wind"] = u_wind
      df_b["v_wind"] = v_wind
      df_b["cape_era5"] = cape

      trk = np.deg2rad(df_b["heading"].to_numpy())
      vel = df_b["velocity"].to_numpy()
      gs_e = vel * np.sin(trk)
      gs_n = vel * np.cos(trk)

      ta_e = gs_e - u_wind
      ta_n = gs_n - v_wind

      df_b["tas_kt"] = np.hypot(ta_e, ta_n) * 1.94384
      df_b["alt_ft"] = alt_m * 3.28084

      vs_raw = df_b.groupby("flight_id", sort=False)["vertrate"].transform(
          lambda s: s.rolling(5, center=True, min_periods=1).median()
      )
      df_b["vs_fpm"] = vs_raw.to_numpy() * 196.85

      tbl = pa.Table.from_pandas(df_b, preserve_index=False)
      if writer is None:
        writer = pq.ParquetWriter(
            out_tracks_era5_path, tbl.schema, compression="snappy"
        )
      writer.write_table(tbl)
      total_rows += len(df_b)

      if batch_idx % 20 == 0:
        print(f"  Batch {batch_idx} | Yazılan satır: {total_rows:,}")

      del batch, df_b, ds_sfc_aligned, ds_pl_aligned, tbl
      gc.collect()
  finally:
    if writer is not None:
      writer.close()
    ds_sfc.close()
    ds_pl.close()

  print(
      f"[1D] ERA5 eşleşmeli iz dosyası kaydedildi: {out_tracks_era5_path}"
      f" ({total_rows:,} satır)"
  )


def verify_or_run(data_dir: Path, force: bool = False) -> None:
  """Mevcut hazırlık dosyalarını doğrular; eksik olanları (veya --force ile tümünü) üretir."""
  era5_sfc = data_dir / "era5_surface_oct2026.nc"
  era5_pl = data_dir / "era5_pressure_oct2026.nc"
  weather_pq = data_dir / "istanbul_weather_oct2026_hourly.parquet"
  daily_dir = data_dir / "LTFM_LTFJ_Ekim2026_Parquet"
  raw_tracks_pq = data_dir / "LTFM_LTFJ_Ekim2026_Tamami.parquet"
  flights_pq = data_dir / "istanbul_flights_features_oct2026.parquet"
  clean_tracks_pq = data_dir / "clean_approach_tracks_oct2026.parquet"
  tracks_era5_pq = data_dir / "tracks_with_era5_oct2026.parquet"

  # 1A: Saatlik ERA5 tablosu
  if force or not weather_pq.exists():
    if era5_sfc.exists() and era5_pl.exists():
      build_hourly_weather(era5_sfc, era5_pl, weather_pq)
    else:
      print("[1A] ERA5 .nc dosyaları bulunamadı, saatlik hava tablosu atlandı.")
  else:
    n_w = pq.read_metadata(weather_pq).num_rows
    print(f"[1A] Mevcut doğrulandı: {weather_pq.name} ({n_w:,} satır)")

  # 1B: Sefer bazlı özellik tablosu
  if force or not flights_pq.exists():
    if daily_dir.exists() and weather_pq.exists():
      build_flight_features_from_daily(daily_dir, weather_pq, flights_pq)
    else:
      raise FileNotFoundError(
          f"{flights_pq} bulunamadı ve yeniden üretim için {daily_dir} mevcut"
          " değil."
      )
  else:
    df_fl = pd.read_parquet(flights_pq)
    n_clean = int(apply_stage30_clean_mask(df_fl).sum())
    print(
        f"[1B] Mevcut doğrulandı: {flights_pq.name} (Toplam: {len(df_fl):,} |"
        f" Aşama 3.0 temiz: {n_clean:,})"
    )

  # 1C: Temiz yaklaşma izleri
  if force or not clean_tracks_pq.exists():
    if raw_tracks_pq.exists() and flights_pq.exists():
      build_clean_approach_tracks(flights_pq, raw_tracks_pq, clean_tracks_pq)
    else:
      print(
          f"[1C] {raw_tracks_pq.name} bulunamadı, clean_approach_tracks adımı"
          " atlandı."
      )
  else:
    n_ct = pq.read_metadata(clean_tracks_pq).num_rows
    print(f"[1C] Mevcut doğrulandı: {clean_tracks_pq.name} ({n_ct:,} satır)")

  # 1D: ERA5 rüzgârı eşleşmeli OpenAP girdi izleri
  if force or not tracks_era5_pq.exists():
    if clean_tracks_pq.exists() and era5_sfc.exists() and era5_pl.exists():
      build_tracks_with_era5(clean_tracks_pq, era5_sfc, era5_pl, tracks_era5_pq)
    else:
      print(
          "[1D] Gerekli girdi dosyaları eksik, tracks_with_era5 adımı atlandı."
      )
  else:
    n_te = pq.read_metadata(tracks_era5_pq).num_rows
    print(f"[1D] Mevcut doğrulandı: {tracks_era5_pq.name} ({n_te:,} satır)")


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Aşama 1 & 3.0: Özellik ve yaklaşma izi hazırlama hattı."
  )
  parser.add_argument(
      "--data-dir",
      type=Path,
      default=DEFAULT_DATA_DIR,
      help="Parquet ve ERA5 NetCDF dosyalarının bulunduğu veri klasörü.",
  )
  parser.add_argument(
      "--force",
      action="store_true",
      help="Mevcut ara Parquet dosyalarının üzerine yazarak baştan üret.",
  )
  args = parser.parse_args()
  verify_or_run(args.data_dir, force=args.force)


if __name__ == "__main__":
  main()
