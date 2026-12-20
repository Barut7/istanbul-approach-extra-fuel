"""export_figures.py — rapordaki şekilleri PNG olarak üretir (panelle aynı fonksiyonlar).

Kullanım:
    python export_figures.py                       # ./results -> ./figures
    python export_figures.py --results-dir R --out figures --dpi 220
"""
import argparse
from pathlib import Path

import viz_lib as V

NAMES = {
    "cl_sizes": "01_kume_buyuklukleri", "cl_traits": "02_kume_ozellikleri", "cl_bubble": "03_rota_uzamasi_ve_yakit",
    "cl_extra": "04_kume_fazladan_yakit", "cl_fuel": "05_gerceklesen_ve_referans_yakit", "cl_share": "06_ucus_ve_yakit_payi",
    "cl_co2": "07_fazladan_co2", "cl_per_flight": "08_ucus_basina_co2",
    "metrics": "09_model_basari", "error_signal": "10_hata_ve_kume_farki", "ablation": "11_ablation",
    "ablation_delta": "12_ablation_degisim", "importance": "13_ozellik_onemi", "importance_group": "14_grup_onemi",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=str(next((c for c in (Path(__file__).resolve().parent / "results", Path(__file__).resolve().parent.parent / "results") if c.is_dir()), "results")))
    ap.add_argument("--out", default="figures")
    ap.add_argument("--dpi", type=int, default=200)
    a = ap.parse_args()
    r = V.Results(a.results_dir)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for key, fname in NAMES.items():
        try:
            (out / f"{fname}.png").write_bytes(r.png(key, dpi=a.dpi))
            print(f"[ok]   {fname}")
        except V.NeedData as e:
            print(f"[atla] {fname}: {e}")
    print(f"\nKlasör: {out.resolve()}")


if __name__ == "__main__":
    main()
