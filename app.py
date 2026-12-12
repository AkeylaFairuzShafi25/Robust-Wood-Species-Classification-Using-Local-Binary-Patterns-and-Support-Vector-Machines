import os
import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from lbp_utils import degrade, lbp_features, preprocess

st.set_page_config(page_title="Seberapa Tahan Model Pengenal Kayu?", page_icon="🪵", layout="wide")
BROWN, MID, TAN, CREAM, GREEN, GOLD, RED = "#4A2C17", "#8B5A2B", "#D2A679", "#FBF3E4", "#6B7F4A", "#E3B04B", "#B5482F"

# ---- Ubah sesuai kebutuhan ----
CLASS_NAMES = {str(i): f"Kelas {i}" for i in range(1, 13)}   # ganti dengan nama jenis kayu
DATASET_CREDIT = "Dataset: Wood Species Dataset oleh Panagiotis Barmpoutis, Zenodo, DOI: "10.5281/zenodo.2545611" (https://doi.org/10.5281/zenodo.2545611), lisensi Creative Commons Attribution 4.0 International (CC BY 4.0)."
# --------------------------------

st.markdown("""<style>
.stApp{background:repeating-linear-gradient(90deg,@C@ 0,@C@ 46px,#F4E7CD 47px,@C@ 48px)}
.hero{background:linear-gradient(135deg,@B@,@M@);color:#fff;padding:30px 36px;border-radius:24px;margin-bottom:18px;box-shadow:0 6px 18px #0003}
.hero h1{color:#fff;margin:0;font-size:2.2rem}.hero p{margin:8px 0 0;font-size:1.1rem;color:#F5E6CC}
.card{background:#fff;border-left:9px solid @M@;border-radius:14px;padding:14px 18px;box-shadow:0 3px 10px #0002;height:100%}
.card .t{font-size:.9rem;color:#6b5b4b}.card .v{font-size:2.1rem;font-weight:800;color:@B@}.card .n{font-size:.85rem;color:#6b5b4b}
h2{color:@B@!important;border-bottom:4px solid @T@;padding-bottom:4px;margin-top:34px!important}
.step{background:#fff;border-radius:14px;padding:14px;text-align:center;box-shadow:0 3px 10px #0002}
.stApp,.stApp p,.stApp li,.stApp label,.stApp [data-testid=stMetricValue],.stApp [data-testid=stMetricLabel],.stApp [data-testid=stCaptionContainer]{color:@B@}
.stApp .hero h1{color:#fff!important}.stApp .hero p{color:#F5E6CC!important}
</style>""".replace("@C@", CREAM).replace("@B@", BROWN).replace("@M@", MID).replace("@T@", TAN), unsafe_allow_html=True)


def card(t, v, n, color=MID):
    st.markdown(f"<div class='card' style='border-color:{color}'><div class='t'>{t}</div><div class='v'>{v}</div><div class='n'>{n}</div></div>", unsafe_allow_html=True)


COUNTS = {"1": 936, "2": 200, "3": 1024, "4": 400, "5": 464, "6": 432, "7": 308, "8": 224, "9": 224, "10": 440, "11": 552, "12": 504}
MODEL = pd.DataFrame({"Model": ["1 skala", "3 skala", "Tuning SVM", "Grid 4x4", "Pre-smoothing", "Augmentasi"],
                      "Akurasi": [62.8, 82.1, 86.4, 69.7, 80.4, 77.1], "F1 makro": [56.9, 79.6, 84.6, 64.3, 76.8, 74.6]})
KONDISI = pd.DataFrame({
    "Kondisi": ["Original", "Brightness x0.7", "Brightness x1.3", "Contrast x0.7", "Contrast x1.3", "Blur 3x3", "Blur 5x5", "Noise 10", "Noise 25", "Noise 50", "Resolusi 64", "Resolusi 32"],
    "1 skala": [62.8, 35.5, 58.4, 36.6, 61.4, 27.3, 13.6, 7.8, 7.5, 7.5, 20.6, 7.7],
    "3 skala": [82.1, 62.5, 80.9, 60.9, 82.1, 31.4, 21.5, 9.4, 7.5, 7.5, 21.5, 7.6],
    "Tuning SVM": [86.4, 58.4, 83.4, 58.8, 85.2, 22.9, 12.4, 7.5, 7.5, 7.5, 15.0, 7.5],
    "Grid 4x4": [69.7, 55.4, 68.6, 55.6, 69.4, 34.9, 23.0, 18.2, 6.4, 5.4, 26.2, 7.4],
    "Pre-smoothing": [80.4, 61.7, 71.3, 62.8, 70.5, 63.8, 43.3, 33.0, 17.3, 11.5, 44.8, 16.2],
    "Augmentasi": [77.1, 70.2, 76.9, 69.6, 77.5, 72.9, 72.7, 44.3, 15.0, 12.9, 69.3, 26.2]})
SEV = {  # nama: (level, tanpa augmentasi, dengan augmentasi)
    "Noise (sigma)": ([0, 1, 2, 3, 5, 8, 10, 15, 25], [82.1, 64.1, 44.4, 32.2, 20.6, 13.2, 9.4, 7.9, 7.5], [77.1, 72.5, 67.3, 63.6, 60.5, 53.1, 44.3, 27.8, 15.0]),
    "Blur (sigma)": ([0, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0], [82.1, 82.1, 63.3, 33.0, 23.5, 8.8, 7.5], [77.1, 77.1, 76.1, 74.7, 73.6, 60.8, 27.4]),
    "Resolusi (piksel)": ([128, 112, 96, 80, 64, 48, 32], [82.1, 45.7, 40.7, 33.7, 21.5, 15.2, 7.6], [77.1, 74.2, 73.1, 73.6, 69.3, 58.4, 26.2]),
    "Brightness (faktor)": ([0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5], [42.9, 51.5, 62.5, 70.3, 78.7, 82.1, 82.7, 82.7, 80.9, 63.0, 47.2], [57.3, 65.1, 70.2, 75.3, 77.2, 77.1, 77.9, 77.8, 76.9, 63.6, 49.0]),
    "Contrast (faktor)": ([0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5], [41.8, 50.0, 60.9, 72.0, 78.7, 82.1, 82.3, 82.1, 82.1, 81.7, 82.4], [55.3, 63.5, 69.6, 75.6, 78.4, 77.1, 77.7, 76.9, 77.5, 77.4, 77.2])}
DIAG = pd.DataFrame({"Kondisi": ["Blur 3x3", "Blur 5x5", "Noise 10", "Noise 25-50", "Resolusi 64", "Resolusi 32"], "Prediksi kelas 6 (%)": [0, 58, 92, 100, 38, 99]})

st.markdown("<div class='hero'><h1>🪵 Seberapa Tahan Model Pengenal Kayu?</h1><p>Model mengenali 12 jenis kayu dari tekstur foto. Tapi apa jadinya kalau fotonya buram, berbintik, atau beresolusi rendah?</p></div>", unsafe_allow_html=True)
c = st.columns(4)
with c[0]: card("Akurasi foto bersih", "82,1%", "LBP 3 skala + SVM", MID)
with c[1]: card("Akurasi tertinggi", "86,4%", "setelah penyetelan SVM", GREEN)
with c[2]: card("Setelah noise berat", "7,5%", "model menebak 1 kelas saja", RED)
with c[3]: card("Blur dengan augmentasi", "72,9%", "naik dari 31,4% tanpa augmentasi", GOLD)

st.header("📖 Ceritanya singkat")
s = st.columns(3)
for col, (e, t, d) in zip(s, [("📷", "1. Latih dengan foto bersih", "Model belajar membedakan 12 jenis kayu dari pola serat."),
                              ("🌫️", "2. Rusak fotonya", "Foto uji diberi blur, bintik (noise), resolusi rendah, terang dan kontras diubah."),
                              ("📉", "3. Lihat akurasinya", "Bandingkan dengan foto bersih. Seberapa jauh turunnya?")]):
    col.markdown(f"<div class='step'><div style='font-size:2rem'>{e}</div><b>{t}</b><br><span style='font-size:.9rem'>{d}</span></div>", unsafe_allow_html=True)

st.header("🌳 Datanya")
cl, cr = st.columns([3, 2])
df = pd.DataFrame({"Kelas": [CLASS_NAMES[k] for k in COUNTS], "Jumlah citra": list(COUNTS.values())})
cl.altair_chart(alt.Chart(df).mark_bar(color=MID, cornerRadiusEnd=5).encode(
    x=alt.X("Kelas:N", sort=None, axis=alt.Axis(labelAngle=-40)), y="Jumlah citra:Q",
    tooltip=["Kelas", "Jumlah citra"]).properties(height=280), use_container_width=True)
cr.markdown("**5.708 citra, 12 kelas**, semuanya 200 x 200 piksel (JPEG). Kelas terbesar sekitar 5 kali kelas terkecil, jadi kami melaporkan F1-score makro, bukan akurasi saja. Data dibagi 80:20: **4.566 latih, 1.142 uji**.")
if os.path.exists("contoh_kelas.jpg"):
    cr.image("contoh_kelas.jpg", caption="Satu contoh per kelas")
cr.caption(DATASET_CREDIT)

st.header("🏆 Model mana yang terbaik?")
pil = st.radio("Pilih situasi Anda:", ["Foto saya selalu bersih dan tajam", "Kualitas foto saya bervariasi", "Saya tidak mau melatih ulang model"], horizontal=True)
rek = {"Foto saya selalu bersih dan tajam": ("Tuning SVM", "86,4% di foto bersih. Tapi paling rapuh terhadap blur dan resolusi."),
       "Kualitas foto saya bervariasi": ("Augmentasi", "Unggul di 8 dari 11 kondisi gangguan. Harganya akurasi foto bersih turun 5,1 poin."),
       "Saya tidak mau melatih ulang model": ("Pre-smoothing", "Cukup haluskan foto sedikit sebelum LBP. Murah, ketahanan blur dan noise membaik.")}[pil]
st.success(f"**Rekomendasi: {rek[0]}.** {rek[1]}")
m = MODEL.melt("Model", var_name="Metrik", value_name="Nilai")
st.altair_chart(alt.Chart(m).mark_bar(cornerRadiusEnd=4).encode(
    x=alt.X("Model:N", sort=None, axis=alt.Axis(labelAngle=0)), xOffset="Metrik:N", y=alt.Y("Nilai:Q", title="%"),
    color=alt.Color("Metrik:N", scale=alt.Scale(range=[MID, GREEN])), tooltip=["Model", "Metrik", "Nilai"]).properties(height=300), use_container_width=True)

st.header("🔬 Seberapa tahan terhadap gangguan?")
jenis = st.selectbox("Pilih jenis gangguan:", list(SEV))
xs, a, b = SEV[jenis]
lv = st.select_slider("Geser tingkat gangguan:", options=xs, value=xs[len(xs) // 2])
i = xs.index(lv)
d1, d2 = st.columns(2)
d1.metric("Tanpa augmentasi", f"{a[i]}%", delta=f"{a[i] - a[xs.index(xs[0]) if jenis in ('Noise (sigma)', 'Blur (sigma)') else xs.index(128 if 'Resolusi' in jenis else 1.0)]:.1f} poin dari foto bersih")
d2.metric("Dengan augmentasi", f"{b[i]}%", delta=f"{b[i] - a[i]:+.1f} poin dari model biasa")
long = pd.DataFrame({"Level": [str(x) for x in xs] * 2, "Akurasi": a + b, "Model": ["Tanpa augmentasi"] * len(xs) + ["Dengan augmentasi"] * len(xs)})
ln = alt.Chart(long).mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=3).encode(
    x=alt.X("Level:O", sort=None), y=alt.Y("Akurasi:Q", scale=alt.Scale(domain=[0, 100]), title="Akurasi (%)"),
    color=alt.Color("Model:N", scale=alt.Scale(domain=["Tanpa augmentasi", "Dengan augmentasi"], range=[RED, GREEN])), tooltip=["Model", "Level", "Akurasi"])
rule = alt.Chart(pd.DataFrame({"Level": [str(lv)]})).mark_rule(color=BROWN, strokeDash=[5, 4], size=2).encode(x="Level:O")
st.altair_chart((ln + rule).properties(height=320), use_container_width=True)
st.caption("Augmentasi dilatih pada noise sigma 1-10, blur 0,3-1,5, resolusi 64-112, brightness dan contrast 0,7-1,3. Di luar rentang itu model tetap rapuh.")

st.subheader("Peta panas: 12 kondisi x 6 model")
hm = KONDISI.melt("Kondisi", var_name="Model", value_name="Akurasi")
base = alt.Chart(hm).encode(x=alt.X("Model:N", sort=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("Kondisi:N", sort=None))
st.altair_chart((base.mark_rect().encode(color=alt.Color("Akurasi:Q", scale=alt.Scale(range=["#F3E3C3", TAN, BROWN]), legend=None), tooltip=["Kondisi", "Model", "Akurasi"])
                 + base.mark_text(fontSize=12).encode(text=alt.Text("Akurasi:Q", format=".0f"), color=alt.condition("datum.Akurasi > 50", alt.value("white"), alt.value(BROWN)))).properties(height=380), use_container_width=True)

st.header("🧐 Kenapa akurasi runtuh?")
st.write("Makin parah gangguannya, makin banyak foto yang ditebak sebagai **kelas 6**, sampai semuanya. Akurasi 7,5% = porsi kelas 6 di data uji (86 dari 1.142). Jadi model menebak satu kelas, bukan menebak acak.")
st.altair_chart(alt.Chart(DIAG).mark_bar(color=RED, cornerRadiusEnd=5).encode(y=alt.Y("Kondisi:N", sort=None), x=alt.X("Prediksi kelas 6 (%):Q", scale=alt.Scale(domain=[0, 100])), tooltip=["Kondisi", "Prediksi kelas 6 (%)"]).properties(height=240), use_container_width=True)
st.caption("Dihitung pada model dasar. Penyebabnya (histogram LBP bergeser) masih hipotesis.")

st.header("🎮 Coba sendiri")
pilihan = st.radio("Model", ["final", "augment"], horizontal=True, format_func=lambda x: "Model biasa" if x == "final" else "Model dilatih augmentasi")
path = f"model_{pilihan}.joblib"
if not os.path.exists(path):
    st.warning(f"{path} belum ada di folder aplikasi.")
else:
    @st.cache_resource
    def load(p):
        return joblib.load(p)
    model = load(path)
    up = st.file_uploader("Unggah foto kayu", type=["jpg", "jpeg", "png"])
    g = st.columns(5)
    noise = g[0].slider("Noise", 0, 30, 0); blur = g[1].slider("Blur", 0.0, 3.0, 0.0, 0.1)
    res = g[2].select_slider("Resolusi", options=[32, 48, 64, 80, 96, 112, 128], value=128)
    bright = g[3].slider("Brightness", 0.5, 1.5, 1.0, 0.1); contr = g[4].slider("Contrast", 0.5, 1.5, 1.0, 0.1)
    if up:
        img = preprocess(np.array(Image.open(up).convert("L")))
        deg = degrade(img, noise, blur, res, bright, contr, np.random.default_rng(0))
        for col, (nama, im) in zip(st.columns(2), [("Asli", img), ("Setelah gangguan", deg)]):
            sc = model.decision_function(lbp_features(im).reshape(1, -1))[0]
            top = [CLASS_NAMES.get(str(model.classes_[k]), str(model.classes_[k])) for k in np.argsort(sc)[::-1][:3]]
            col.image(im, caption=nama, clamp=True, width=280)
            col.markdown(f"**Tebakan:** 🥇 {top[0]} | 🥈 {top[1]} | 🥉 {top[2]}")
    else:
        st.info("Unggah foto kayu, lalu geser slider untuk merusaknya dan lihat tebakan model berubah.")

st.header("✅ Kesimpulan")
k = st.columns(3)
with k[0]: card("1. Akurasi bersih menipu", "86,4%", "model paling akurat paling rapuh terhadap blur dan resolusi", GREEN)
with k[1]: card("2. Noise paling merusak", "7,5%", "kenaikan terang dan kontras relatif aman (81% atau lebih)", RED)
with k[2]: card("3. Augmentasi paling efektif", "+15,9 poin", "di dalam rentang latihan; akurasi foto bersih turun 5,1 poin", GOLD)
st.caption("Keterbatasan: data uji tidak seimbang, satu pembagian data, kemiripan antar foto belum diperiksa, gangguan bersifat simulasi. Model demo dilatih ulang untuk dashboard sehingga bisa sedikit berbeda dari tabel.")
