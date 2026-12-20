"""viz_lib.py — ISL533 sonuç panelinin şekil kitaplığı (yalnızca results/*.csv ile çalışır).

Girdi dosyaları (repodaki results/ klasörü):
    cluster_fuel_stats.csv   küme × havalimanı özet tablosu
    metrics.csv              model ve taban başarısı
    ablation_results.csv     özellik grubu ekleme deneyi
    feature_importance.csv   permütasyon önemi

Ham veri (data/) gerekmez. Panel ve rapor şekilleri aynı fonksiyonları kullanır.
"""

from __future__ import annotations

import io
import math
import re
from functools import cached_property
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# --------------------------------------------------------------------------------------
# Sabitler: renkler (doğrulanmış palet), etiketler
# --------------------------------------------------------------------------------------
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"

AIRPORTS = ["LTFM", "LTFJ"]
AP_LABEL = {"LTFM": "IST", "LTFJ": "SAW"}
AP_NAME = {"LTFM": "İstanbul Havalimanı (IST · LTFM)", "LTFJ": "Sabiha Gökçen (SAW · LTFJ)"}
AP_COLOR = {"LTFM": "#257de0", "LTFJ": "#f47230"}  # sabit iki renk: IST mavi, SAW turuncu

# Kümeler her havalimanında, medyan fazladan yakıta göre küçükten büyüğe adlandırılır.
CL_NAMES = ["Düşük kayıp", "Orta kayıp", "Yüksek kayıp"]
COL_CLUSTER = {"Düşük kayıp": "#6a4ce2", "Orta kayıp": "#f2a600", "Yüksek kayıp": "#ec4647"}
COL_K = ["#6a4ce2", "#f2a600", "#ec4647", "#00b894", "#257de0", "#ee7fac"]

COL_MODEL = "#008a17"
COL_BASE = "#8a8a8a"
COL_NEG = "#c4c4c4"
COL_CV = "#6a4ce2"

CO2_PER_KG_FUEL = 3.16   # kg CO2 / kg yakıt (repo ile aynı)

FEATURE_TR = {
    "direct_dist_km": "Giriş mesafesi (a)",
    "typecode": "Uçak tipi (a)",
    "airline_prefix": "Havayolu (a)",
    "airport": "Havalimanı (a)",
    "hour_sin": "Saat, sin (b)",
    "hour_cos": "Saat, cos (b)",
    "day_of_week": "Haftanın günü (b)",
    "hourly_traffic_density": "Saatlik trafik yoğunluğu (c)",
    "wind_speed_10m": "Rüzgâr hızı, yer (d)",
    "wind_dir_sin": "Rüzgâr yönü, sin (d)",
    "wind_dir_cos": "Rüzgâr yönü, cos (d)",
    "cape": "CAPE, fırtına enerjisi (d)",
    "wind_speed_850hPa": "Rüzgâr hızı, 850 hPa (d)",
}
GROUP_TR = {"a": "a · uçak, giriş", "b": "b · saat, gün", "c": "c · trafik", "d": "d · hava"}
ABLATION_TR = {
    "a": "a\nuçak, giriş",
    "a+b": "a+b\n+ saat, gün",
    "a+b+c": "a+b+c\n+ trafik",
    "a+b+c+d": "a+b+c+d\n+ hava",
}

FILES = {  # anahtar: (dosya adı, hangi sayfaları besler)
    "cluster_fuel": ("cluster_fuel_stats.csv", "Kümeler, Yakıt ve CO₂"),
    "metrics": ("metrics.csv", "Tahmin modeli"),
    "ablation": ("ablation_results.csv", "Tahmin modeli"),
    "importance": ("feature_importance.csv", "Tahmin modeli"),
}


class NeedData(Exception):
    """Bir şekil için gereken dosya yok."""


def apply_style() -> None:
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlecolor": INK, "axes.labelcolor": INK2, "axes.edgecolor": "#bdbdbd",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "legend.frameon": False, "legend.fontsize": 9, "figure.dpi": 100,
    })


apply_style()


def fmt(x, nd: int = 0) -> str:
    """Türkçe sayı biçimi: 1.234,5"""
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "–"
    s = f"{x:,.{nd}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def _title(fig, title: str, subtitle: str | None = None) -> None:
    fig.suptitle(title, x=0.012, y=0.995, ha="left", va="top", fontsize=12.5, fontweight="bold", color=INK)
    if subtitle:
        fig.text(0.012, 0.935, subtitle, ha="left", va="top", fontsize=9, color=INK2)


def _note(fig, text: str) -> None:
    fig.text(0.012, 0.005, text, ha="left", va="bottom", fontsize=8, color=INK2)


def _finish(fig, top=0.90, bottom=0.08):
    fig.tight_layout(rect=(0, bottom, 1, top))


def fig_png(fig, dpi: int = 160) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return buf.getvalue()


# --------------------------------------------------------------------------------------
# Veri
# --------------------------------------------------------------------------------------
class Results:
    def __init__(self, results_dir: str | Path):
        self.dir = Path(results_dir)
        self._png: dict = {}

    def inventory(self) -> list[tuple[str, bool, str]]:
        return [(f, (self.dir / f).exists(), pages) for f, pages in FILES.values()]

    def _read(self, key: str) -> pd.DataFrame:
        name = FILES[key][0]
        p = self.dir / name
        if not p.exists():
            raise NeedData(f"{name} bulunamadı. Klasör: {self.dir}")
        return pd.read_csv(p)

    @cached_property
    def metrics(self) -> pd.DataFrame:
        return self._read("metrics")

    @cached_property
    def ablation(self) -> pd.DataFrame:
        return self._read("ablation")

    @cached_property
    def importance(self) -> pd.DataFrame:
        return self._read("importance")

    @cached_property
    def has_quartiles(self) -> bool:
        """CSV'de gerçek Q1/Q3 sütunları var mı? (kutu grafiği kesin mi yaklaşık mı çizilecek)"""
        try:
            d = self._read("cluster_fuel")
        except NeedData:
            return False
        return {"q1_extra_fuel_kg", "q3_extra_fuel_kg"} <= set(d.columns)

    @cached_property
    def clusters(self) -> pd.DataFrame:
        """Küme tablosu + adlandırma + türetilmiş toplamlar."""
        d = self._read("cluster_fuel").copy()
        parts = []
        for ap in AIRPORTS:
            g = d[d["airport"] == ap].sort_values("med_extra_fuel_kg").reset_index(drop=True)
            if g.empty:
                continue
            names = CL_NAMES if len(g) == 3 else [f"Küme {i + 1}" for i in range(len(g))]
            g["cname"] = names
            g["rank"] = range(len(g))
            g["extra_fuel_t"] = g["n_flights"] * g["mean_extra_fuel_kg"] / 1000.0
            g["extra_co2_t"] = g["extra_fuel_t"] * CO2_PER_KG_FUEL
            g["extra_share_pct"] = 100 * g["extra_fuel_t"] / g["extra_fuel_t"].sum()
            parts.append(g)
        return pd.concat(parts, ignore_index=True)

    def png(self, name: str, dpi: int = 160, **kw) -> bytes:
        key = (name, dpi, tuple(sorted(kw.items())))
        if key not in self._png:
            self._png[key] = fig_png(FIGURES[name](self, **kw), dpi)
        return self._png[key]


def _ccolor(name: str, i: int = 0) -> str:
    return COL_CLUSTER.get(name, COL_K[i % len(COL_K)])


def _ap_axes(df: pd.DataFrame, size=(5.4, 4.2), sharey=False):
    aps = [a for a in AIRPORTS if a in set(df["airport"])]
    if not aps:
        raise NeedData("Havalimanı satırı yok.")
    fig, axes = plt.subplots(1, len(aps), figsize=(size[0] * len(aps), size[1]), sharey=sharey, squeeze=False)
    return fig, aps, axes[0]


def _cl_bar_panel(ax, g, col, label_fn, ylabel=None):
    ax.bar(range(len(g)), g[col], color=[_ccolor(n, i) for i, n in enumerate(g["cname"])], width=0.62)
    top = g[col].max()
    for i, v in enumerate(g[col]):
        ax.text(i, v + top * 0.02, label_fn(g.iloc[i]), ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(g)))
    ax.set_xticklabels(g["cname"])
    ax.set_ylim(0, top * 1.3)
    if ylabel:
        ax.set_ylabel(ylabel)


# --------------------------------------------------------------------------------------
# 1) Kümeler: kim, ne kadar, nasıl uçuyor
# --------------------------------------------------------------------------------------


def fig_cl_traits(r: Results):
    c = r.clusters
    specs = [("med_path_ext_ratio", "Yol uzama oranı (medyan)", lambda v: fmt(v, 2)),
             ("med_direct_dist_km", "Giriş mesafesi, km (medyan)", lambda v: fmt(v, 0)),
             ("holding_pct", "“Uzatılmış yaklaşma” işareti taşıyan uçuş (%)", lambda v: fmt(v, 0))]
    aps = [a for a in AIRPORTS if a in set(c["airport"])]
    fig, axes = plt.subplots(len(aps), 3, figsize=(12.5, 3.6 * len(aps)), squeeze=False)
    for ri, ap in enumerate(aps):
        g = c[c["airport"] == ap]
        for ci, (col, ttl, f) in enumerate(specs):
            ax = axes[ri][ci]
            ax.bar(range(len(g)), g[col], color=[_ccolor(n, i) for i, n in enumerate(g["cname"])], width=0.62)
            for i, v in enumerate(g[col]):
                ax.text(i, v + g[col].max() * 0.02, f(v), ha="center", fontsize=9)
            ax.set_xticks(range(len(g)))
            ax.set_xticklabels([n.replace(" kayıp", "\nkayıp") for n in g["cname"]], fontsize=9)
            ax.set_ylim(0, g[col].max() * 1.22)
            if ri == 0:
                ax.set_title(ttl, fontsize=10)
            if ci == 0:
                ax.set_ylabel(AP_LABEL[ap], fontsize=11, fontweight="bold", color=AP_COLOR[ap])
    _title(fig, "Kümelerin rota özellikleri")
    _note(fig, "Yol uzama oranı = uçulan yol / doğrudan mesafe (1,0 = düz yaklaşma). Giriş mesafesi: uçağın ilk görüldüğü noktadan havalimanına kuş uçuşu.")
    _finish(fig, top=0.94, bottom=0.05)
    return fig


def fig_cl_bubble(r: Results):
    c = r.clusters
    fig, aps, axes = _ap_axes(c, (5.6, 4.6), sharey=True)
    for ax, ap in zip(axes, aps):
        g = c[c["airport"] == ap]
        ax.scatter(g["med_path_ext_ratio"], g["med_extra_fuel_kg"], s=g["n_flights"] / g["n_flights"].max() * 1700 + 120,
                   c=[_ccolor(n, i) for i, n in enumerate(g["cname"])], alpha=0.9, edgecolor="white", linewidth=2)
        for _, x in g.iterrows():
            ax.annotate(f"{x['cname']}\ngiriş ≈ {fmt(x['med_direct_dist_km'], 0)} km",
                        (x["med_path_ext_ratio"], x["med_extra_fuel_kg"]), xytext=(0, 24 + 8 * math.sqrt(x["n_flights"] / g["n_flights"].max() * 10)),
                        textcoords="offset points", ha="center", fontsize=8.5, color=INK)
        ax.set_xlabel("Yol uzama oranı (medyan)")
        ax.set_xlim(g["med_path_ext_ratio"].min() - 0.15, g["med_path_ext_ratio"].max() + 0.15)
        ax.set_title(AP_NAME[ap], fontsize=10.5)
        ax.grid(axis="x")
    axes[0].set_ylabel("Medyan fazladan yakıt (kg / uçuş)")
    axes[0].set_ylim(0, c["med_extra_fuel_kg"].max() * 1.45)
    _title(fig, "Rota uzaması, yakıt maliyetiyle her zaman aynı sırada değil")
    _note(fig, "Balon büyüklüğü = uçuş sayısı. Giriş mesafesi kısa kümede oran yüksek görünse de mutlak ek mesafe küçük kalabilir.")
    _finish(fig, top=0.93, bottom=0.06)
    return fig


# --------------------------------------------------------------------------------------
# 2) Yakıt ve CO₂
# --------------------------------------------------------------------------------------










# --------------------------------------------------------------------------------------
# 3) Tahmin modeli
# --------------------------------------------------------------------------------------


def _base_mae(r: Results):
    try:
        m = r.metrics
        b = m[m["model"].str.contains("base", case=False)]
        return float(b["test_MAE_kg"].iloc[0]) if len(b) else None
    except NeedData:
        return None


def fig_ablation(r: Results):
    a, base = r.ablation.copy(), _base_mae(r)
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    x = np.arange(len(a))
    ax.plot(x, a["test_MAE_kg"], color=COL_MODEL, lw=2.4, marker="o", ms=8, label="Test MAE (25–31 Ekim)")
    ax.plot(x, a["cv_MAE_kg"], color=COL_CV, lw=2.0, marker="s", ms=6, ls="--", label="Çapraz doğrulama MAE (1–24 Ekim)")
    if base is not None:
        ax.axhline(base, color=COL_BASE, lw=1.6, ls=":")
        ax.text(-0.05, base - 0.5, "ortalama tabanı (test)", ha="left", va="top", fontsize=9, color=INK2)
    for i, row in a.iterrows():
        ax.text(i, row["test_MAE_kg"] - 1.2, fmt(row["test_MAE_kg"], 1), ha="center", va="top", fontsize=9, color=COL_MODEL, fontweight="bold")
        ax.text(i, row["cv_MAE_kg"] + 1.2, fmt(row["cv_MAE_kg"], 1), ha="center", va="bottom", fontsize=9, color=COL_CV)
    ax.set_xticks(x)
    ax.set_xticklabels([ABLATION_TR.get(s, s) for s in a["feature_set"]])
    ax.set_ylabel("MAE (kg)")
    lo = min(a["test_MAE_kg"].min(), a["cv_MAE_kg"].min())
    hi = max(a["test_MAE_kg"].max(), a["cv_MAE_kg"].max(), base or 0)
    ax.set_ylim(lo - 8, hi + 8)
    ax.legend(loc="upper left", ncol=2)
    _title(fig, "Özellik grupları eklendikçe hata nasıl değişiyor? (ablation)")
    _note(fig, "Her adımda bir önceki grubun üstüne yeni grup eklenir; aşağı inmek = tahmin iyileşiyor. Ortalama tabanıyla yalnızca test çizgisi karşılaştırılır.")
    _finish(fig, top=0.93, bottom=0.06)
    return fig






def _group_of(feature: str) -> str:
    m = re.search(r"\((\w)\)$", FEATURE_TR.get(feature, ""))
    return m.group(1) if m else "?"






# ======================================================================================
# Çeşitlendirilmiş şekiller (çubuk grafik yerine halka, kutu, dumbbell, eğim, lollipop)
# ======================================================================================
from matplotlib.patches import Rectangle  # noqa: E402


def _spread(vals: list[float], gap: float) -> list[float]:
    """Üst üste binen etiket konumlarını en az `gap` aralıkla açar (sırayı korur)."""
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    pos = [vals[i] for i in order]
    for k in range(1, len(pos)):
        if pos[k] - pos[k - 1] < gap:
            pos[k] = pos[k - 1] + gap
    out = [0.0] * len(vals)
    for k, i in enumerate(order):
        out[i] = pos[k]
    return out


def fig_cl_sizes(r: Results):
    """Küme büyüklükleri: halka grafik."""
    c = r.clusters
    aps = [a for a in AIRPORTS if a in set(c["airport"])]
    fig, axes = plt.subplots(1, len(aps), figsize=(5.6 * len(aps), 4.4), squeeze=False)
    for ax, ap in zip(axes[0], aps):
        g = c[c["airport"] == ap].reset_index(drop=True)
        wedges, _ = ax.pie(g["n_flights"], colors=[_ccolor(n, i) for i, n in enumerate(g["cname"])], startangle=90,
                           counterclock=False, wedgeprops=dict(width=0.38, edgecolor="white", linewidth=2.5))
        ax.text(0, 0.07, fmt(g["n_flights"].sum()), ha="center", va="center", fontsize=17, fontweight="bold")
        ax.text(0, -0.15, "uçuş", ha="center", va="center", fontsize=10, color=INK2)
        for w, (_, row) in zip(wedges, g.iterrows()):
            ang = np.deg2rad((w.theta1 + w.theta2) / 2)
            x, y = math.cos(ang), math.sin(ang)
            ax.text(1.14 * x, 1.14 * y, f"{row['cname']}\n{fmt(row['n_flights'])} (%{fmt(row['share_pct'], 1)})",
                    ha="left" if x >= 0 else "right", va="center", fontsize=9.5)
        ax.set_xlim(-1.95, 1.95)
        ax.set_ylim(-1.3, 1.3)
        ax.set_title(AP_NAME[ap], fontsize=10.5, loc="center")
        ax.grid(False)
    _title(fig, "Kümelerin büyüklüğü (Ekim 2026, temiz iniş sayısı)")
    _note(fig, "Kümeler yalnızca rota geometrisine göre bulundu; adlar, medyan fazladan yakıta göre küçükten büyüğe verildi.")
    _finish(fig, top=0.93, bottom=0.05)
    return fig


def _quartile_cols(g: pd.DataFrame):
    need = {"q1_extra_fuel_kg", "q3_extra_fuel_kg"}
    if need <= set(g.columns):
        return g["q1_extra_fuel_kg"], g["q3_extra_fuel_kg"], True
    half = g["iqr_extra_fuel_kg"] / 2.0
    return g["med_extra_fuel_kg"] - half, g["med_extra_fuel_kg"] + half, False


def _whisker_cols(g: pd.DataFrame):
    """Bıyık sütunlarını bulur: 'whis...' (alt/üst, Tukey) ya da p05/p95. Döner: (alt, üst, etiket); bulunamayan None olur."""
    cols = list(g.columns)
    lo = hi = None
    label = ""
    if {"p05_extra_fuel_kg", "p95_extra_fuel_kg"} <= set(cols):
        return g["p05_extra_fuel_kg"], g["p95_extra_fuel_kg"], "P5–P95"
    wc = [x for x in cols if "whis" in x.lower()]
    for x in wc:
        n = x.lower()
        if any(k in n for k in ("low", "lo", "min", "alt", "lower")):
            lo = g[x]
        elif any(k in n for k in ("high", "hi", "max", "up", "ust", "üst", "upper")):
            hi = g[x]
    if lo is not None or hi is not None:
        label = "Tukey bıyığı (Q1−1,5×IQR ile Q3+1,5×IQR sınırı içindeki en uç uçuş)"
    return lo, hi, label


def fig_cl_extra(r: Results):
    """Kümelere göre fazladan yakıt: kutu grafiği (Q1–Q3 kutusu, medyan çizgisi, ortalama elmas)."""
    c = r.clusters
    fig, aps, axes = _ap_axes(c, (5.6, 4.6), sharey=True)
    exact = r.has_quartiles
    ymax = 0.0
    ymin = 0.0
    for ax, ap in zip(axes, aps):
        g = c[c["airport"] == ap].reset_index(drop=True)
        q1, q3, _ = _quartile_cols(g)
        w_lo, w_hi, w_label = _whisker_cols(g)
        for i, row in g.iterrows():
            col = _ccolor(row["cname"], i)
            ax.add_patch(Rectangle((i - 0.24, q1[i]), 0.48, q3[i] - q1[i], facecolor=col, alpha=0.85,
                                   edgecolor=col if exact else INK2, linewidth=1.2, linestyle="-" if exact else "--"))
            ax.plot([i - 0.24, i + 0.24], [row["med_extra_fuel_kg"]] * 2, color=INK, lw=2.4, zorder=3)
            if w_lo is not None:
                ax.plot([i, i], [w_lo[i], q1[i]], color=INK2, lw=1.1)
                ax.plot([i - 0.08, i + 0.08], [w_lo[i]] * 2, color=INK2, lw=1.1)
            if w_hi is not None:
                ax.plot([i, i], [q3[i], w_hi[i]], color=INK2, lw=1.1)
                ax.plot([i - 0.08, i + 0.08], [w_hi[i]] * 2, color=INK2, lw=1.1)
            ax.scatter([i], [row["mean_extra_fuel_kg"]], marker="D", s=44, color="white", edgecolor=INK, linewidth=1.4, zorder=4,
                       label="ortalama" if (ap == aps[0] and i == 0) else None)
            top = w_hi[i] if w_hi is not None else q3[i]
            ymin = min(ymin, w_lo[i] if w_lo is not None else q1[i])
            ymax = max(ymax, top, row["mean_extra_fuel_kg"])
            ax.text(i + 0.29, row["med_extra_fuel_kg"], f"medyan\n{fmt(row['med_extra_fuel_kg'], 0)} kg", va="center", fontsize=8.8)
        ax.set_xlim(-0.6, len(g) - 0.15)
        ax.set_xticks(range(len(g)))
        ax.set_xticklabels(g["cname"])
        ax.axhline(0, color="#999999", lw=0.9)
        ax.set_title(AP_NAME[ap], fontsize=10.5)
        ax.text(0.02, 0.97, f"Kruskal–Wallis ε² = {fmt(g['epsilon_squared'].iloc[0], 2)}", transform=ax.transAxes,
                va="top", fontsize=9, color=INK2)
    for ax in axes:
        ax.set_ylim(min(-ymax * 0.05, ymin * 1.08), ymax * 1.18)
    axes[0].set_ylabel("Fazladan yakıt (kg / uçuş)")
    axes[0].legend(loc="upper left", bbox_to_anchor=(0.0, 0.92))
    _title(fig, "Kümelere göre uçuş başına fazladan yakıt (kutu grafiği)")
    if exact:
        _note(fig, "Kutu = çeyrekler arası aralık (Q1–Q3), siyah çizgi = medyan, elmas = ortalama" + (f", çizgiler = {_whisker_cols(c)[2]}." if _whisker_cols(c)[2] else "."))
    else:
        _note(fig, "Kutu yüksekliği gerçek IQR (Q3−Q1); CSV'de Q1/Q3 olmadığı için kutu medyan etrafında ortalanmış YAKLAŞIK çizilmiştir (kesikli kenar). Dağılım sağa çarpık olduğundan gerçek kutu aşağı kaymış olabilir.")
    _finish(fig, top=0.92, bottom=0.07)
    return fig


def fig_cl_fuel(r: Results):
    """Gerçekleşen ve referans yakıt: dumbbell (halter) grafiği."""
    c = r.clusters
    aps = [a for a in AIRPORTS if a in set(c["airport"])]
    fig, axes = plt.subplots(1, len(aps), figsize=(5.8 * len(aps), 3.9), sharex=True, squeeze=False)
    xmax = max(c["med_fuel_kg"].max(), c["med_ref_fuel_kg"].max())
    for ax, ap in zip(axes[0], aps):
        g = c[c["airport"] == ap].reset_index(drop=True)
        for i, row in g.iterrows():
            col = _ccolor(row["cname"], i)
            ax.plot([row["med_ref_fuel_kg"], row["med_fuel_kg"]], [i, i], color=col, lw=4, alpha=0.45, solid_capstyle="round", zorder=1)
            ax.scatter([row["med_ref_fuel_kg"]], [i], s=95, color="white", edgecolor=INK2, linewidth=2, zorder=3,
                       label="Referans yakıt" if (ap == aps[0] and i == 0) else None)
            ax.scatter([row["med_fuel_kg"]], [i], s=120, color=col, edgecolor="white", linewidth=1.5, zorder=4)
            ax.text(row["med_ref_fuel_kg"], i - 0.26, fmt(row["med_ref_fuel_kg"], 0), ha="center", va="bottom", fontsize=8.5, color=INK2)
            ax.text(row["med_fuel_kg"], i - 0.26, fmt(row["med_fuel_kg"], 0), ha="center", va="bottom", fontsize=8.5)
            d = row["med_fuel_kg"] - row["med_ref_fuel_kg"]
            ax.text(xmax * 1.36, i, f"{'+' if d >= 0 else '−'}{fmt(abs(d), 0)} kg", ha="right", va="center", fontsize=10, fontweight="bold",
                    color=INK)
        ax.set_yticks(range(len(g)))
        ax.set_yticklabels(g["cname"])
        ax.invert_yaxis()
        ax.set_xlim(0, xmax * 1.4)
        ax.set_ylim(len(g) - 0.5, -0.6)
        ax.set_xticks([t for t in ax.get_xticks() if t <= xmax * 1.1])
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x")
        ax.set_xlabel("Yaklaşma yakıtı (kg / uçuş, medyan)")
        ax.set_title(AP_NAME[ap], fontsize=10.5)
    _title(fig, "Gerçekleşen yakıt, referans yakıtın ne kadar üstünde?",
           "Beyaz nokta: referans yakıt · Renkli nokta: gerçekleşen yakıt · Sağdaki değer: fark")
    _note(fig, "Beyaz nokta = referans (benzer uçuşların alt çeyrek medyanı), renkli nokta = gerçekleşen medyan yakıt. Sağdaki değer iki medyanın farkıdır.")
    _finish(fig, top=0.86, bottom=0.07)
    return fig


def fig_cl_share(r: Results):
    """Alan grafiği (Marimekko): genişlik = uçuş payı, yükseklik = uçuş başına fazladan yakıt, alan = toplam fazladan yakıt."""
    c = r.clusters
    aps = [a for a in AIRPORTS if a in set(c["airport"])]
    fig, axes = plt.subplots(1, len(aps), figsize=(5.9 * len(aps), 4.7), sharey=True, squeeze=False)
    ymax = c["mean_extra_fuel_kg"].max()
    for ax, ap in zip(axes[0], aps):
        g = c[c["airport"] == ap].sort_values("rank").reset_index(drop=True)
        x = 0.0
        for i, row in g.iterrows():
            w, h = row["share_pct"], row["mean_extra_fuel_kg"]
            col = _ccolor(row["cname"], int(row["rank"]))
            ax.add_patch(Rectangle((x, 0), w, h, facecolor=col, edgecolor="white", linewidth=2.5))
            if w > 20:
                ax.text(x + w / 2, h / 2, f"{row['cname']}\n%{fmt(row['extra_share_pct'], 0)} yakıt\n({fmt(h, 0)} kg / uçuş)",
                        ha="center", va="center", fontsize=9.5, color="white" if row["cname"] != "Orta kayıp" else INK, fontweight="bold")
            else:
                ax.text(x + w, h + ymax * 0.02, f"{row['cname']}\n%{fmt(row['extra_share_pct'], 0)} yakıt\n({fmt(h, 0)} kg / uçuş)",
                        ha="right", va="bottom", fontsize=8.8, color=INK)
            x += w
        ax.set_xlim(0, 100)
        ax.set_ylim(0, ymax * 1.32)
        ax.set_xlabel("Uçuşların kümedeki payı (%)  →  genişlik")
        ax.set_title(AP_NAME[ap], fontsize=10.5)
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("Uçuş başına ortalama fazladan yakıt (kg)  →  yükseklik")
    _title(fig, "Yüksek kayıplı küme, uçuş payından çok daha büyük fazladan yakıt payı üretiyor")
    _note(fig, "Dikdörtgenin alanı kümenin toplam fazladan yakıtıdır (genişlik × yükseklik). Etiketteki yüzde, havalimanının toplam fazladan yakıtındaki paydır.")
    _finish(fig, top=0.92, bottom=0.06)
    return fig


def fig_cl_co2(r: Results):
    """Bir aylık fazladan CO₂: gruplu nokta (lollipop) grafiği."""
    c = r.clusters
    aps = [a for a in AIRPORTS if a in set(c["airport"])]
    fig, ax = plt.subplots(figsize=(10, 4.9))
    y, ticks, labels = 0.0, [], []
    xmax = c["extra_co2_t"].max()
    for ap in aps:
        g = c[c["airport"] == ap].reset_index(drop=True)
        ax.text(0, y - 0.15, f"{AP_NAME[ap]}  ·  toplam {fmt(g['extra_co2_t'].sum(), 0)} t", fontsize=10.5, fontweight="bold",
                color=AP_COLOR[ap], va="bottom")
        y += 0.65
        for i, row in g.iterrows():
            col = _ccolor(row["cname"], i)
            ax.plot([0, row["extra_co2_t"]], [y, y], color=col, lw=3, solid_capstyle="round")
            ax.scatter([row["extra_co2_t"]], [y], s=170, color=col, edgecolor="white", linewidth=1.5, zorder=3)
            ax.text(row["extra_co2_t"] + xmax * 0.02, y, f"{fmt(row['extra_co2_t'], 0)} t  (%{fmt(row['extra_share_pct'], 0)})",
                    va="center", fontsize=9.5)
            ticks.append(y)
            labels.append(row["cname"])
            y += 0.8
        y += 0.5
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.set_ylim(y - 0.2, -0.5)
    ax.set_xlim(0, xmax * 1.25)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x")
    ax.set_xlabel("Fazladan CO₂ (ton, Ekim 2026)")
    _title(fig, "Kümelere göre bir aylık fazladan CO₂")
    _note(fig, "Fazladan CO₂ = uçuş sayısı × ortalama fazladan yakıt × 3,16. Tahmindir; %80 MTOW kütle varsayımıyla OpenAP'ten hesaplanmıştır. Parantez: havalimanı toplamındaki pay.")
    _finish(fig, top=0.93, bottom=0.06)
    return fig


def fig_cl_per_flight(r: Results):
    """Uçuş başına yaklaşma CO₂'si: iki havalimanının gruplu çubuk grafiği."""
    c = r.clusters
    aps = [a for a in AIRPORTS if a in set(c["airport"])]
    fig, ax = plt.subplots(figsize=(9.4, 4.4))
    w = 0.34
    off = {aps[0]: -w / 2, aps[-1]: w / 2} if len(aps) > 1 else {aps[0]: 0.0}
    ymax = c["med_co2_kg"].max()
    for ap in aps:
        g = c[c["airport"] == ap].sort_values("rank").reset_index(drop=True)
        x = np.arange(len(g)) + off[ap]
        ax.bar(x, g["med_co2_kg"], w, color=AP_COLOR[ap], label=AP_NAME[ap])
        for xi, v in zip(x, g["med_co2_kg"]):
            ax.text(xi, v + ymax * 0.015, fmt(v, 0), ha="center", va="bottom", fontsize=9.5)
    ax.set_xticks(range(3))
    ax.set_xticklabels(CL_NAMES)
    ax.set_ylim(0, ymax * 1.2)
    ax.set_ylabel("Uçuş başına yaklaşma CO₂'si (kg, medyan)")
    ax.legend(loc="upper left", ncol=2)
    _title(fig, "Uçuş başına toplam yaklaşma CO₂'si")
    _note(fig, "Fazladan değil, yaklaşma fazının toplam CO₂'sidir (yakıt × 3,16). Aynı adlı kümeler iki havalimanında birebir aynı rota tipi değildir; fark uçak tipi karışımını da yansıtır.")
    _finish(fig, top=0.92, bottom=0.07)
    return fig


def fig_metrics(r: Results):
    """Model ve taban: MAE için halter, R² için 0–1 ölçeği."""
    m = r.metrics
    base = m[m["model"].str.contains("base", case=False)]
    mod = m[~m["model"].str.contains("base", case=False)]
    if base.empty or mod.empty:
        raise NeedData("metrics.csv içinde taban ve model satırı olmalı.")
    b, t = base.iloc[0], mod.iloc[0]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.8, 3.4), gridspec_kw=dict(width_ratios=[1.15, 1]))
    # MAE
    a1.plot([t["test_MAE_kg"], b["test_MAE_kg"]], [0, 0], color=COL_MODEL, lw=5, alpha=0.4, solid_capstyle="round")
    a1.scatter([b["test_MAE_kg"]], [0], s=190, color=COL_BASE, zorder=3)
    a1.scatter([t["test_MAE_kg"]], [0], s=190, color=COL_MODEL, zorder=3)
    a1.text(b["test_MAE_kg"] + 2, 0.2, f"Taban\n{fmt(b['test_MAE_kg'], 1)} kg", ha="left", fontsize=9.5)
    a1.text(t["test_MAE_kg"] - 2, 0.2, f"Model\n{fmt(t['test_MAE_kg'], 1)} kg", ha="right", fontsize=9.5, fontweight="bold")
    a1.text((b["test_MAE_kg"] + t["test_MAE_kg"]) / 2, -0.28,
            f"−{fmt(b['test_MAE_kg'] - t['test_MAE_kg'], 1)} kg (%{fmt(float(t['improvement_vs_mean_pct']), 1)})", ha="center",
            fontsize=10, color=COL_MODEL, fontweight="bold")
    a1.set_xlim(0, b["test_MAE_kg"] * 1.3)
    a1.set_ylim(-0.5, 0.65)
    a1.set_yticks([])
    a1.grid(axis="y", visible=False)
    a1.grid(axis="x")
    a1.set_xlabel("Test MAE (kg), düşük iyi · eksen sıfırdan başlar")
    a1.set_title("Ortalama mutlak hata", fontsize=10)
    # R2
    a2.plot([0, 1], [0, 0], color="#e1e4ea", lw=10, solid_capstyle="round", zorder=1)
    a2.plot([0, max(t["test_R2"], 0)], [0, 0], color=COL_MODEL, lw=10, solid_capstyle="round", alpha=0.85, zorder=2)
    a2.scatter([b["test_R2"]], [0], s=170, color=COL_BASE, zorder=4)
    a2.scatter([t["test_R2"]], [0], s=170, color=COL_MODEL, edgecolor="white", linewidth=1.5, zorder=4)
    a2.text(max(b["test_R2"], 0) - 0.01, -0.3, f"Taban\n{fmt(b['test_R2'], 3)}", ha="center", va="top", fontsize=9.5, color=INK2)
    a2.text(t["test_R2"], 0.22, f"Model\n{fmt(t['test_R2'], 3)}", ha="center", fontsize=9.5, fontweight="bold")
    a2.text(1.0, 0.22, "mükemmel\n= 1", ha="center", fontsize=9, color=INK2)
    a2.set_xlim(-0.08, 1.08)
    a2.set_ylim(-0.6, 0.65)
    a2.set_yticks([])
    a2.grid(axis="y", visible=False)
    a2.set_xlabel("Test R², yüksek iyi")
    a2.set_title("Açıklanan fark oranı", fontsize=10)
    _title(fig, "Model, “herkese ortalamayı söyleyen” tabana karşı")
    _finish(fig, top=0.86, bottom=0.04)
    return fig


def fig_ablation_delta(r: Results):
    """Her grup eklenince MAE değişimi: lollipop."""
    a = r.ablation.reset_index(drop=True)
    if len(a) < 2:
        raise NeedData("Ablation tablosunda en az iki satır olmalı.")
    steps = [f"+ {ABLATION_TR.get(s, s).split(chr(10))[1].replace('+ ', '')}" for s in a["feature_set"].iloc[1:]]
    d_test = a["test_MAE_kg"].diff().iloc[1:].to_numpy()
    d_cv = a["cv_MAE_kg"].diff().iloc[1:].to_numpy()
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    x = np.arange(len(steps))
    span = max(abs(d_test).max(), abs(d_cv).max())
    for off, arr, col, lab in [(-0.1, d_test, COL_MODEL, "Test"), (0.1, d_cv, COL_CV, "Çapraz doğrulama")]:
        for xi, v in zip(x, arr):
            ax.plot([xi + off] * 2, [0, v], color=col, lw=3, solid_capstyle="round")
        ax.scatter(x + off, arr, s=150, color=col, edgecolor="white", linewidth=1.5, zorder=3, label=lab)
        for xi, v in zip(x, arr):
            ax.text(xi + off + 0.07, v, f"{'+' if v > 0 else '−' if v < 0 else ''}{fmt(abs(v), 1)}", va="center", fontsize=9.5, color=col)
    ax.axhline(0, color="#999999", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(steps)
    ax.set_xlim(-0.5, len(steps) - 0.4)
    ax.set_ylabel("MAE değişimi (kg)")
    ax.set_ylim(-span * 1.4, span * 1.4)
    ax.legend(loc="upper right")
    _title(fig, "Her grup eklenince hata ne kadar değişti?", "Yukarı = hata arttı (kötü), aşağı = hata azaldı (iyi)")
    _note(fig, "Test ve çapraz doğrulama aynı yönde değilse grubun katkısı tutarsızdır.")
    _finish(fig, top=0.86, bottom=0.06)
    return fig


def fig_importance(r: Results):
    """Permütasyon önemi: lollipop + standart sapma çizgisi."""
    d = r.importance.copy().sort_values("mae_increase_kg_mean")
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    y = np.arange(len(d))
    vals = d["mae_increase_kg_mean"].to_numpy()
    cols = [COL_MODEL if v > 0.5 else "#9a9a9a" for v in vals]
    for yi, v, col in zip(y, vals, cols):
        ax.plot([0, v], [yi, yi], color=col, lw=2.6, solid_capstyle="round")
    ax.scatter(vals, y, s=90, color=cols, edgecolor="white", linewidth=1.2, zorder=3)
    if "mae_increase_kg_std" in d:
        ax.errorbar(vals, y, xerr=d["mae_increase_kg_std"].to_numpy(), fmt="none", ecolor="#555555", elinewidth=1, capsize=3, zorder=2)
    for yi, v in zip(y, vals):
        ax.text(v + (0.9 if v >= 0 else -0.9), yi, f"{'+' if v > 0 else '−' if v < 0 else ''}{fmt(abs(v), 1)}",
                va="center", ha="left" if v >= 0 else "right", fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels([FEATURE_TR.get(f, f) for f in d["feature"]])
    ax.axvline(0, color="#999999", lw=1)
    ax.set_xlim(min(vals.min() - 2.2, -0.8), vals.max() * 1.14)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Özelliği karıştırınca test hatasının artışı (kg)")
    ax.legend(handles=[Patch(color=COL_MODEL, label="Model bu özelliğe güveniyor (> 0,5 kg)"),
                       Patch(color="#9a9a9a", label="Katkı yok veya zarar")], loc="lower right")
    _title(fig, "Hangi özellikler tahmine yarıyor? (permütasyon önemi)")
    _note(fig, "Harf: özellik grubu (a uçak/giriş, b zaman, c trafik, d hava). Çizgi: tekrarlar arası standart sapma.")
    _finish(fig, top=0.94, bottom=0.05)
    return fig


def fig_importance_group(r: Results):
    """Grup bazında önem payı: halka grafik."""
    d = r.importance.copy()
    d["grp"] = d["feature"].map(_group_of)
    d["pos"] = d["mae_increase_kg_mean"].clip(lower=0)
    g = d.groupby("grp")["pos"].sum().reindex(list(GROUP_TR)).dropna().sort_values(ascending=False)
    tot = g.sum()
    pal = {"a": "#257de0", "b": "#8a8a8a", "c": "#6a4ce2", "d": "#00b894"}
    fig, ax = plt.subplots(figsize=(10.4, 4.0))
    ax.pie(g.values, colors=[pal.get(k, "#999999") for k in g.index], startangle=90, counterclock=False,
           wedgeprops=dict(width=0.38, edgecolor="white", linewidth=2.5), center=(-0.9, 0))
    ax.text(-0.9, 0.06, f"+{fmt(tot, 1)} kg", ha="center", va="center", fontsize=15, fontweight="bold")
    ax.text(-0.9, -0.17, "toplam önem", ha="center", va="center", fontsize=9, color=INK2)
    for i, (k, v) in enumerate(g.items()):
        yy = 0.62 - i * 0.4
        ax.add_patch(Rectangle((0.35, yy - 0.07), 0.14, 0.14, color=pal.get(k, "#999999")))
        ax.text(0.58, yy, f"{GROUP_TR[k]}", va="center", fontsize=10.5)
        ax.text(3.35, yy, f"+{fmt(v, 1)} kg  (%{fmt(100 * v / tot, 0)})", va="center", ha="right", fontsize=10.5, fontweight="bold")
    ax.set_xlim(-1.95, 3.4)
    ax.set_ylim(-1.15, 1.15)
    ax.set_aspect("equal")
    ax.axis("off")
    _title(fig, "Özellik grubu bazında önem")
    _note(fig, "Yalnızca artı katkılar toplandı. Birbiriyle ilişkili özelliklerde permütasyon önemi her birini gerçekte olduğundan küçük gösterebilir.")
    _finish(fig, top=0.92, bottom=0.06)
    return fig


def fig_error_signal(r: Results):
    """Model hatası ile kümeler arası fark: lollipop + MAE çizgisi."""
    c, m = r.clusters, r.metrics
    t = m[~m["model"].str.contains("base", case=False)]
    mae = float(t["test_MAE_kg"].iloc[0]) if len(t) else None
    fig, aps, axes = _ap_axes(c, (5.4, 4.2), sharey=True)
    ymax = max(c["med_extra_fuel_kg"].max(), mae or 0)
    for ax, ap in zip(axes, aps):
        g = c[c["airport"] == ap].reset_index(drop=True)
        for i, row in g.iterrows():
            col = _ccolor(row["cname"], i)
            ax.plot([i, i], [0, row["med_extra_fuel_kg"]], color=col, lw=3.5, solid_capstyle="round")
            ax.scatter([i], [row["med_extra_fuel_kg"]], s=190, color=col, edgecolor="white", linewidth=1.5, zorder=3)
            ax.text(i, row["med_extra_fuel_kg"] + ymax * 0.05, f"{fmt(row['med_extra_fuel_kg'], 0)} kg", ha="center", fontsize=9.5)
        if mae is not None:
            ax.axhline(mae, color=COL_MODEL, lw=2, ls="--", label=f"Modelin ortalama hatası (MAE): {fmt(mae, 0)} kg")
            ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93))
        ax.set_xlim(-0.6, len(g) - 0.4)
        ax.set_xticks(range(len(g)))
        ax.set_xticklabels(g["cname"])
        ax.set_title(AP_NAME[ap], fontsize=10.5)
        ax.set_ylim(0, ymax * 1.3)
    axes[0].set_ylabel("kg")
    _title(fig, "Modelin hatası, kümeler arasındaki farkla aynı büyüklükte")
    _note(fig, "Yalnızca ölçek karşılaştırması: nokta kümenin medyan fazladan yakıtı, kesikli çizgi modelin uçuş başına ortalama mutlak hatasıdır.")
    _finish(fig, top=0.93, bottom=0.06)
    return fig


FIGURES = {
    "cl_sizes": fig_cl_sizes, "cl_traits": fig_cl_traits, "cl_bubble": fig_cl_bubble,
    "cl_extra": fig_cl_extra, "cl_fuel": fig_cl_fuel, "cl_share": fig_cl_share,
    "cl_co2": fig_cl_co2, "cl_per_flight": fig_cl_per_flight,
    "metrics": fig_metrics, "ablation": fig_ablation, "ablation_delta": fig_ablation_delta,
    "importance": fig_importance, "importance_group": fig_importance_group, "error_signal": fig_error_signal,
}


# --------------------------------------------------------------------------------------
# Özet: sayılar dosyalardan hesaplanır, elle yazılmış sonuç yoktur
# --------------------------------------------------------------------------------------
def summary_points(r: Results) -> dict:
    out: dict = {"kpi": {}, "points": []}
    try:
        c = r.clusters
        out["kpi"]["Analiz edilen iniş"] = fmt(c["n_flights"].sum())
        out["kpi"]["IST / SAW"] = " / ".join(fmt(c.loc[c["airport"] == a, "n_flights"].sum()) for a in AIRPORTS)
        out["kpi"]["Fazladan CO₂ (t, Ekim)"] = fmt(c["extra_co2_t"].sum(), 0)
        top = c[c["rank"] == c["rank"].max()]
        parts = []
        for _, x in top.iterrows():
            parts.append(f"{AP_LABEL[x['airport']]}: uçuşların %{fmt(x['share_pct'], 0)}'i, fazladan yakıtın %{fmt(x['extra_share_pct'], 0)}'ini üretiyor")
        out["points"].append(f"**Pahalı küme, payından fazlasını yakıyor.** En yüksek kayıplı kümede " + "; ".join(parts) + ".")
        lo_hi = []
        for ap in AIRPORTS:
            g = c[c["airport"] == ap]
            if len(g):
                lo_hi.append(f"{AP_LABEL[ap]}: {fmt(g['med_extra_fuel_kg'].min(), 0)}–{fmt(g['med_extra_fuel_kg'].max(), 0)} kg (ε² = {fmt(g['epsilon_squared'].iloc[0], 2)})")
        out["points"].append("**Kümeler yakıtta gerçekten farklı.** Medyan fazladan yakıt, uçuş başına " + "; ".join(lo_hi) + ".")
    except NeedData:
        pass
    try:
        m = r.metrics
        b, t = m[m["model"].str.contains("base", case=False)], m[~m["model"].str.contains("base", case=False)]
        if len(b) and len(t):
            out["kpi"]["Tabana göre iyileşme"] = f"%{fmt(float(t['improvement_vs_mean_pct'].iloc[0]), 1)}"
            out["points"].append(
                f"**Tahmin gücü sınırlı.** Test MAE {fmt(float(t['test_MAE_kg'].iloc[0]), 1)} kg, ortalama tabanı {fmt(float(b['test_MAE_kg'].iloc[0]), 1)} kg; "
                f"test R² = {fmt(float(t['test_R2'].iloc[0]), 3)}. Uçuşlar arası farkın yalnızca küçük bir kısmı açıklanabiliyor.")
    except NeedData:
        pass
    try:
        a = r.ablation.set_index("feature_set")
        order = ["a", "a+b", "a+b+c", "a+b+c+d"]
        names = {"a+b": "saat ve gün", "a+b+c": "trafik", "a+b+c+d": "hava"}
        if set(order) <= set(a.index):
            def sg(v):
                return ("+" if v > 0 else "−") + fmt(abs(v), 1)
            parts = []
            for prev, cur in zip(order[:-1], order[1:]):
                dt = float(a.loc[cur, "test_MAE_kg"] - a.loc[prev, "test_MAE_kg"])
                dc = float(a.loc[cur, "cv_MAE_kg"] - a.loc[prev, "cv_MAE_kg"])
                tag = "ikisi de iyileşti" if (dt < 0 and dc < 0) else ("ikisi de kötüleşti" if (dt > 0 and dc > 0) else "zıt yönde")
                parts.append(f"{names[cur]}: test {sg(dt)}, çapraz doğrulama {sg(dc)} kg ({tag})")
            best = a["test_MAE_kg"].idxmin()
            out["points"].append(
                "**Özellik gruplarının katkısı küçük.** Her grup eklendiğinde hatadaki değişim: " + "; ".join(parts) + ". "
                f"Test MAE'de en düşük değer {best} kümesinde ({fmt(float(a.loc[best, 'test_MAE_kg']), 1)} kg).")
    except NeedData:
        pass
    try:
        i = r.importance.sort_values("mae_increase_kg_mean", ascending=False).head(3)
        names = ", ".join(f"{FEATURE_TR.get(f, f).split(' (')[0]} (+{fmt(v, 1)} kg)" for f, v in zip(i["feature"], i["mae_increase_kg_mean"]))
        out["points"].append(f"**En önemli özellikler:** {names}.")
    except NeedData:
        pass
    return out
