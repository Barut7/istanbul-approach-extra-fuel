"""app.py — ISL533 sonuç paneli (Aşama 4: görselleştirme ve sunum).

Yalnızca deponun results/ klasöründeki CSV dosyalarını kullanır; ham veri (data/) gerekmez.
Çalıştırma (app.py ile results/ aynı klasörde):
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

import viz_lib as V
from viz_lib import AP_LABEL, AP_NAME, AIRPORTS, NeedData, fmt

HERE = Path(__file__).resolve().parent

st.set_page_config(page_title="İstanbul Yaklaşma Verimsizliği", page_icon="✈", layout="wide")
st.markdown(
    """
    <style>
    .block-container {max-width: 1150px; padding-top: 2rem;}
    .okuma {background:#f4f6fa; border-left:4px solid #257de0; padding:0.7rem 1rem; border-radius:4px; font-size:0.95rem; margin:0.4rem 0 1rem 0;}
    .uyari {background:#fff6e5; border-left:4px solid #f2a600; padding:0.7rem 1rem; border-radius:4px; font-size:0.95rem; margin:0.4rem 0 1rem 0;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_res(results_dir: str) -> V.Results:
    return V.Results(results_dir)


def okuma(text: str) -> None:
    st.markdown(f'<div class="okuma"><b>Nasıl okunur?</b> {text}</div>', unsafe_allow_html=True)


def uyari(text: str) -> None:
    st.markdown(f'<div class="uyari"><b>Dikkat.</b> {text}</div>', unsafe_allow_html=True)


def show(name: str, **kw) -> None:
    try:
        png = res.png(name, dpi=150, **kw)
    except NeedData as e:
        st.error(f"Dosya bulunamadı: {e}")
        return
    st.image(png)
    st.download_button("Şekli PNG olarak indir", png, file_name=f"{name}.png", mime="image/png", key=f"dl_{name}")


# ------------------------------------------------------------------------------------------
st.sidebar.title("ISL533 Veri Madenciliği")
st.sidebar.caption("İstanbul havalimanlarında yaklaşma verimsizliği, fazladan yakıt ve CO₂ · Ekim 2026")
PAGES = ["Özet", "Kümeler", "Yakıt ve CO₂", "Tahmin modeli", "Sınırlılıklar ve sözlük"]
page = st.sidebar.radio("Sayfa", PAGES)

with st.sidebar.expander("Sonuç klasörü"):
    results_dir = st.text_input("results klasörü", str(HERE / "results"))
    if st.button("Dosyaları yeniden oku"):
        st.cache_resource.clear()
        st.rerun()
res = get_res(results_dir)
with st.sidebar.expander("Kullanılan dosyalar"):
    for fname, ok, pages in res.inventory():
        st.write(f"{'✅' if ok else '❌'} {fname}")

# ------------------------------------------------------------------------------------------
if page == "Özet":
    st.title("İstanbul havalimanlarında yaklaşma verimsizliği ve fazladan yakıt")
    st.markdown(
        "Ekim 2026'da **İstanbul Havalimanı (IST, LTFM)** ve **Sabiha Gökçen (SAW, LTFJ)** pistlerine inen uçuşların yaklaşma fazını "
        "inceledik. Üç soru soruyoruz: (1) Yaklaşmalar hangi davranış gruplarına ayrılıyor? (2) Her grubun fazladan yakıt ve CO₂ maliyeti "
        "ne kadar? (3) Bu maliyet uçuş öncesi bilgilerle ne kadar tahmin edilebiliyor?"
    )
    s = V.summary_points(res)
    if s["kpi"]:
        cols = st.columns(len(s["kpi"]))
        for c, (k, v) in zip(cols, s["kpi"].items()):
            c.metric(k, v)
    if s["points"]:
        st.subheader("Ana bulgular")
        for p in s["points"]:
            st.markdown(f"- {p}")
    else:
        st.error("results klasöründe CSV dosyası bulunamadı. Soldaki “Sonuç klasörü” yolunu kontrol edin.")
    show("cl_share")
    okuma("Genişlik kümedeki uçuşların payı, yükseklik uçuş başına fazladan yakıttır; dikdörtgenin alanı kümenin toplam fazladan "
          "yakıtıdır. Dar ama yüksek bir dikdörtgen, az sayıda uçuşun pahalı olduğunu gösterir. En büyük alan en büyük kaybı üretir.")

elif page == "Kümeler":
    st.title("Yaklaşma kümeleri")
    st.markdown(
        "Yaklaşma rotalarını **K-Means (k = 3)** ile havalimanı bazında gruplara ayırdık. Kümeleme yalnızca rota geometrisini kullandı: "
        "yol uzama oranı, toplam dönüş ve giriş mesafesi. Yakıt kümelemeye girmedi; bu yüzden “kümeler yakıtta farklı mı?” sorusunun "
        "cevabı döngüsel değil.\n\n"
        "Kümeleri **medyan fazladan yakıta göre** adlandırdık: *Düşük, Orta, Yüksek kayıp*. Küme numaraları (0, 1, 2) iki havalimanında "
        "farklı rotalara denk geldiği için numara yerine bu adlar kullanılır."
    )
    show("cl_sizes")
    okuma("Halkanın her dilimi bir kümedir; dilim büyüklüğü o kümedeki uçuş sayısıdır. Ortadaki sayı havalimanının toplam uçuşudur.")
    show("cl_traits")
    okuma("Her sütun bir rota özelliğidir; renkler kümelerdir. Kümeler yalnızca rota şekline (yol oranı, dönüş miktarı, giriş mesafesi) "
          "göre oluşturuldu. “Uzatılmış yaklaşma” işareti kümelemeye girmedi; kümeler oluştuktan sonra, o kümedeki uçuşların ne kadarının "
          "yol oranı 1,45'i ya da toplam dönüşü 540°'yi aştığını göstermek için hesaplandı. Yüksek kayıplı kümelerde bu pay yüksektir "
          "(IST %84, SAW %99), ama IST'deki Orta kayıp kümesinde de %82'dir: işaret rota şeklini ölçer, yakıtı değil.")
    show("cl_bubble")
    uyari("Rota uzaması ile yakıt maliyeti aynı sırada değil. IST'de giriş mesafesi kısa olan kümenin oranı en yüksek ama maliyeti orta; "
          "mesafe kısa olduğu için aynı oran küçük bir ek yola karşılık gelir. “Uzatılmış yaklaşma” işareti gerçek bekleme (holding) "
          "tespiti değildir; toplam dönüş ve yol oranı eşiğine dayanır.")
    with st.expander("Küme tablosu (CSV'deki sayılar)"):
        try:
            res.clusters
        except NeedData as e:
            st.error(f"Dosya bulunamadı: {e}")
            st.stop()
        t = res.clusters[["airport", "cname", "n_flights", "share_pct", "med_path_ext_ratio", "med_direct_dist_km", "holding_pct",
                          "med_fuel_kg", "med_ref_fuel_kg", "med_extra_fuel_kg", "mean_extra_fuel_kg", "med_co2_kg"]].copy()
        t["airport"] = t["airport"].map(AP_LABEL)
        t.columns = ["Havalimanı", "Küme", "Uçuş", "Pay (%)", "Yol oranı", "Giriş mesafesi (km)", "İşaretli (%)", "Yakıt (kg)",
                     "Referans (kg)", "Fazladan, medyan (kg)", "Fazladan, ortalama (kg)", "CO₂ (kg)"]
        st.dataframe(t.round(2), hide_index=True)

elif page == "Yakıt ve CO₂":
    st.title("Yakıt ve CO₂")
    st.markdown(
        "Her uçuşun yaklaşma yakıtı **OpenAP** uçak performans modeliyle (%80 azami kalkış ağırlığı varsayımı) hesaplandı. "
        "**Fazladan yakıt**, uçuşun yakıtı ile benzer uçuşların (aynı havalimanı, uçak tipi, mesafe grubu) en tasarruflu "
        "çeyreğinin medyanı olan referans arasındaki farktır. CO₂ = yakıt × 3,16."
    )
    t1, t2, t3 = st.tabs(["Kümeler arası fark", "Toplam etki", "CO₂"])
    with t1:
        show("cl_extra")
        if not res.has_quartiles:
            uyari("Kutular yaklaşık çizildi. CSV'de çeyrekler (Q1, Q3) olmadığı için kutunun yüksekliği gerçek IQR'a eşit, ama kutu medyan "
                  "etrafında ortalanmış. Dağılım sağa çarpık olduğu için gerçek kutu daha aşağıdan başlar. "
                  "Kesin kutu için results klasörüne Q1/Q3 sütunlu güncel cluster_fuel_stats.csv dosyasını koyun (README'ye bakın).")
        okuma("Kutu, uçuşların ortadaki yarısını gösterir (Q1–Q3). Siyah çizgi medyan, elmas ortalamadır. Elmas çizginin üstündeyse "
              "az sayıda çok pahalı uçuş ortalamayı yukarı çekiyordur. ε² (Kruskal–Wallis etki büyüklüğü) kümeler arası farkın pratik "
              "büyüklüğüdür: 0,01 küçük, 0,06 orta, 0,14 üzeri büyük sayılır; burada her iki havalimanında da büyüktür.")
        show("cl_fuel")
        okuma("Beyaz nokta referans yakıt, renkli nokta gerçekleşen yakıttır; aradaki çizgi fazladan yakıtın kaynağıdır. "
              "Sağdaki sayı iki medyanın farkıdır.")
    with t2:
        show("cl_share")
        okuma("Genişlik uçuş payı, yükseklik uçuş başına ortalama fazladan yakıttır; alan toplam fazladan yakıtı verir. Yüksek kayıplı "
              "kümeyi hedefleyen bir iyileştirme, uçuş sayısına oranla daha büyük kazanç sağlar.")
    with t3:
        show("cl_co2")
        uyari("Bu değerler ölçüm değil model tahminidir. Kütle varsayımı (%80 MTOW) en büyük belirsizlik kaynağıdır; "
              "CSV'de tek kütle senaryosu olduğu için aralık gösterilemiyor.")
        show("cl_per_flight")
        okuma("Her kümede mavi çubuk IST, turuncu çubuk SAW'dır. Aynı adı taşıyan kümeler iki havalimanında birebir aynı rota tipi değildir.")

elif page == "Tahmin modeli":
    st.title("Tahmin modeli")
    st.markdown(
        "Uçuş bitmeden bilinebilecek bilgilerle (havalimanı, uçak tipi, giriş mesafesi, saat, trafik, hava) uçuşun fazladan "
        "yakıtını tahmin etmeye çalıştık. Model (HistGradientBoosting) 1–24 Ekim verisiyle öğrendi, hiç görmediği 25–31 Ekim haftasında sınandı."
    )
    with st.expander("MAE, R² ve ablation ne demek?"):
        st.markdown(
            "- **MAE**: tahminle gerçek arasındaki farkın ortalaması (kg). Düşük iyidir.\n"
            "- **Taban**: herkese eğitim ortalamasını söyleyen basit tahmin. Modelin değeri bu tabanı ne kadar geçtiğidir.\n"
            "- **R²**: uçuşlar arası farkın ne kadarının açıklandığı. 1 mükemmel, 0 hiç açıklamıyor.\n"
            "- **Ablation**: özellik gruplarını (a uçak/giriş, b saat/gün, c trafik, d hava) adım adım ekleyip hatanın değişimine bakmak.\n"
            "- **Permütasyon önemi**: bir özelliğin değerleri karıştırılınca hata ne kadar artıyorsa model o özelliğe o kadar güveniyordur."
        )
    t1, t2, t3 = st.tabs(["Genel başarı", "Hava ve trafik işe yarıyor mu?", "Özellik önemi"])
    with t1:
        show("metrics")
        show("error_signal")
        uyari("Model tabandan iyi ama fark küçük. Modelin ortalama hatası, kümeler arasındaki medyan fark ile aynı büyüklükte; "
              "bu yüzden model tek tek uçuşlar için değil, daha çok toplu eğilim için kullanılmalı.")
    with t2:
        show("ablation")
        show("ablation_delta")
        okuma("Çizgiler aşağı iniyorsa eklenen grup tahmini iyileştirmiş demektir. Saat ve gün grubu hem testte hem çapraz doğrulamada "
              "hatayı artırır; trafik ve hava grupları ikisinde de hatayı azaltır, ama testteki iyileşme küçüktür (yaklaşık 1,5–2 kg) ve "
              "yalnızca uçak ve giriş mesafesinden oluşan temel küme test hatasında hâlâ en düşük değere sahiptir.")
    with t3:
        show("importance")
        show("importance_group")
        uyari("Giriş mesafesi açık farkla en önemli özelliktir; ancak uçağın izin kutuya ilk girdiği noktadan hesaplandığı için "
              "kutu boyutuna ve ADS-B kapsamasına bağlı olabilir. Gerçek verimsizlikle karıştırılmamalıdır.")

else:
    st.title("Sınırlılıklar ve sözlük")
    st.subheader("Sonuçlar nasıl okunmalı: sınırlılıklar")
    st.markdown(
        "- **Yakıt tahmindir.** Gerçek kütle, kalkış yakıtı ve havayolu verisi yok. OpenAP ortalama bir modeldir; kütle %80 azami kalkış ağırlığı varsayıldı.\n"
        "- **Nedensellik yok.** Hava trafik kontrol kararları, pist kapanmaları ve askerî kısıtlar bilinmiyor; rota uzamasının nedeni çıkarılamaz.\n"
        "- **Tek ay.** Veri yalnızca Ekim 2026; mevsimsel etki yok. 13–17 Ekim'de ADS-B verisi eksik, 18 Ekim sonrası günlük iniş sayısı düşüyor.\n"
        "- **“Uzatılmış yaklaşma” işareti.** Toplam dönüş > 540° veya yol oranı > 1,45 koşulu; gerçek bekleme tespiti değil.\n"
        "- **Giriş mesafesi.** İzin kutuya ilk girdiği noktaya bağlı; kutu boyutu ve ADS-B kapsaması gerçek yaklaşma başlangıcını bozabilir.\n"
        "- **Temizlik filtresi.** Aşırı uç uçuşlar elendi (22.501 temiz sefer); bu, en uç verimsiz uçuşları dışarıda bırakmış olabilir.\n"
        "- **Uçak tipi.** Tipi bulunamayan uçuşlara çağrı işaretine göre yedek tip atandı.\n"
        "- **Küme adları.** Her havalimanında medyan fazladan yakıta göre verildi; iki havalimanındaki aynı adlı kümeler birebir aynı rota tipi değildir.\n"
        "- **Sonuç dosyaları.** Bu panel yalnızca özet sonuç tablolarını gösterir; uçuş bazlı dağılımlar, SHAP ve harita gibi şekiller ham veri gerektirir ve panelde yoktur."
    )
    st.subheader("Sözlük")
    gloss = {
        "IST / LTFM": "İstanbul Havalimanı (ICAO kodu LTFM).",
        "SAW / LTFJ": "Sabiha Gökçen Havalimanı (ICAO kodu LTFJ).",
        "ADS-B": "Uçağın konumunu, irtifasını ve hızını sürekli yayınlaması. OpenSky bu yayınları yerdeki alıcılarla toplar.",
        "Yol uzama oranı": "Uçulan yolun, girişten havalimanına kuş uçuşu mesafeye oranı. 1,0 = doğrudan; 1,5 = %50 uzun.",
        "Holding (bekleme)": "Uçağın pist müsait olana kadar havada daire çizmesi. Bu projedeki işaret gerçek bekleme değil, uzamış yaklaşma işaretidir.",
        "K-Means": "Benzer uçuşları k gruba ayıran yöntem; her uçuş en yakın grup merkezine atanır.",
        "OpenAP": "Açık kaynaklı uçak performans modeli; tip, hız, irtifa ve dikey hızdan yakıt akışı hesaplar.",
        "Referans yakıt": "Benzer uçuşların (havalimanı, uçak tipi, mesafe) en tasarruflu çeyreğinin medyan yakıtı.",
        "Fazladan yakıt": "Uçuşun yakıtı eksi referans yakıt.",
        "Kruskal–Wallis ve ε²": "Üç veya daha fazla grubun dağılımı farklı mı? ε², farkın pratik büyüklüğü.",
        "MAE / R²": "Tahmin hatasının ortalaması (kg) / açıklanan varyans oranı.",
        "Ablation": "Özellik gruplarını adım adım ekleyerek her grubun katkısını ölçmek.",
        "Permütasyon önemi": "Bir özelliği karıştırınca hatanın ne kadar arttığı; büyükse özellik önemlidir.",
        "ERA5": "ECMWF'nin saatlik hava yeniden analiz verisi (yaklaşık 28 km ızgara).",
        "CAPE": "Atmosferdeki konvektif (oraj) enerji; yüksekse fırtına olasılığı artar.",
    }
    for k, v in gloss.items():
        st.markdown(f"**{k}**: {v}")
