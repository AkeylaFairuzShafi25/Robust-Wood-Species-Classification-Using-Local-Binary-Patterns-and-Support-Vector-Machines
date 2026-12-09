import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from lbp_utils import degrade, lbp_features, preprocess

st.set_page_config(page_title="Robustness LBP + SVM Citra Kayu", layout="wide")

# ---- Ubah bagian ini sesuai kebutuhan ----
CLASS_NAMES = {str(i): f"Kelas {i}" for i in range(1, 13)}   # ganti dengan nama jenis kayu
DATASET_CREDIT = "Dataset: Wood Dataset (Zenodo). [Lengkapi judul, DOI, dan lisensi sesuai halaman Zenodo.]"
# -------------------------------------------

COUNTS = {"2": 200, "9": 224, "8": 224, "7": 308, "4": 400, "6": 432,
          "10": 440, "5": 464, "12": 504, "11": 552, "1": 936, "3": 1024}

EKSPERIMEN = pd.DataFrame({
    "Eksperimen": ["Dasar (1 skala, 10 fitur)", "Final (3 skala, 54 fitur)", "Final + penyetelan SVM",
                   "Grid 4x4", "Pra-penghalusan", "Dilatih augmentasi"],
    "Akurasi (%)": [62.8, 82.1, 86.4, 69.7, 80.4, 77.1],
    "F1 makro (%)": [56.9, 79.6, 84.6, 64.3, 76.8, 74.6],
}).set_index("Eksperimen")

KONDISI = pd.DataFrame({
    "Kondisi": ["Original", "Brightness x0.7", "Brightness x1.3", "Contrast x0.7", "Contrast x1.3",
                "Blur 3x3", "Blur 5x5", "Noise 10", "Noise 25", "Noise 50", "Resolusi 64", "Resolusi 32"],
    "Dasar":              [62.8, 35.5, 58.4, 36.6, 61.4, 27.3, 13.6, 7.8, 7.5, 7.5, 20.6, 7.7],
    "Final":              [82.1, 62.5, 80.9, 60.9, 82.1, 31.4, 21.5, 9.4, 7.5, 7.5, 21.5, 7.6],
    "Final + penyetelan": [86.4, 58.4, 83.4, 58.8, 85.2, 22.9, 12.4, 7.5, 7.5, 7.5, 15.0, 7.5],
    "Dilatih augmentasi": [77.1, 70.2, 76.9, 69.6, 77.5, 72.9, 72.7, 44.3, 15.0, 12.9, 69.3, 26.2],
    "Pra-penghalusan":    [80.4, 61.7, 71.3, 62.8, 70.5, 63.8, 43.3, 33.0, 17.3, 11.5, 44.8, 16.2],
    "Grid 4x4":           [69.7, 55.4, 68.6, 55.6, 69.4, 34.9, 23.0, 18.2, 6.4, 5.4, 26.2, 7.4],
}).set_index("Kondisi")

# nama: (level, akurasi tanpa augmentasi, akurasi dengan augmentasi), semua dalam persen
SEV = {
    "Gaussian noise (sigma)": ([0, 1, 2, 3, 5, 8, 10, 15, 25],
        [82.1, 64.1, 44.4, 32.2, 20.6, 13.2, 9.4, 7.9, 7.5],
        [77.1, 72.5, 67.3, 63.6, 60.5, 53.1, 44.3, 27.8, 15.0]),
    "Gaussian blur (sigma)": ([0, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0],
        [82.1, 82.1, 63.3, 33.0, 23.5, 8.8, 7.5],
        [77.1, 77.1, 76.1, 74.7, 73.6, 60.8, 27.4]),
    "Resolusi (piksel)": ([128, 112, 96, 80, 64, 48, 32],
        [82.1, 45.7, 40.7, 33.7, 21.5, 15.2, 7.6],
        [77.1, 74.2, 73.1, 73.6, 69.3, 58.4, 26.2]),
    "Brightness (faktor)": ([0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5],
        [42.9, 51.5, 62.5, 70.3, 78.7, 82.1, 82.7, 82.7, 80.9, 63.0, 47.2],
        [57.3, 65.1, 70.2, 75.3, 77.2, 77.1, 77.9, 77.8, 76.9, 63.6, 49.0]),
    "Contrast (faktor)": ([0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5],
        [41.8, 50.0, 60.9, 72.0, 78.7, 82.1, 82.3, 82.1, 82.1, 81.7, 82.4],
        [55.3, 63.5, 69.6, 75.6, 78.4, 77.1, 77.7, 76.9, 77.5, 77.4, 77.2]),
}

DIAG = pd.DataFrame({
    "Kondisi": ["Original", "Blur 3x3", "Blur 5x5", "Noise 10", "Noise 25 dan 50", "Resolusi 64", "Resolusi 32"],
    "Kelas dominan": ["1", "1", "6", "6", "6", "6", "6"],
    "Porsi prediksi (%)": [22, 37, 58, 92, 100, 38, 99],
    "Jumlah kelas berbeda": [12, 11, 10, 4, 1, 9, 2],
}).set_index("Kondisi")

st.title("Analisis Robustness Klasifikasi Citra Kayu: LBP + SVM")
tabs = st.tabs(["Ringkasan", "Dataset", "Performa model", "Robustness", "Diagnosis", "Demo interaktif", "Kesimpulan"])

with tabs[0]:
    st.write("Seberapa tahan klasifikasi 12 jenis kayu (LBP + SVM) saat kualitas citra uji menurun? "
             "Model dilatih pada citra bersih, lalu diuji pada citra yang diberi gangguan buatan.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Akurasi citra bersih", "82,1%", help="LBP 3 skala (54 fitur), 1142 data uji")
    c2.metric("Akurasi tertinggi (setelah penyetelan)", "86,4%", help="Tetapi paling rapuh terhadap blur dan resolusi")
    c3.metric("Akurasi setelah noise berat", "7,5%", help="Model menebak satu kelas untuk semua gambar")
    c4.metric("Blur 3x3 dengan augmentasi", "72,9%", delta="+41,5 poin dari 31,4%")
    st.markdown("""
- **Tahan:** kenaikan brightness dan contrast hampir tidak berpengaruh, karena LBP membandingkan terang-gelap antar piksel.
- **Rentan:** noise, blur, dan resolusi rendah merusak model walau akurasi bersihnya tinggi.
- **Akurasi bersih bukan ukuran ketahanan:** model paling akurat (86,4%) justru paling rapuh terhadap blur dan resolusi.
- **Augmentasi** menaikkan ketahanan secara besar di dalam rentang gangguan yang dilatih, dengan harga akurasi bersih turun sekitar 5 poin.
""")

with tabs[1]:
    s = pd.Series(COUNTS).sort_values()
    s.index = [CLASS_NAMES[i] for i in s.index]
    st.bar_chart(s)
    st.write(f"Total {sum(COUNTS.values())} citra, 12 kelas, seluruhnya 200 x 200 piksel berformat JPEG. "
             "Kelas terbesar sekitar 5 kali kelas terkecil. Data dibagi 80:20 (4566 latih, 1142 uji).")
    if os.path.exists("contoh_kelas.jpg"):
        st.image("contoh_kelas.jpg", caption="Satu contoh citra per kelas")
    else:
        st.info("Foto contoh belum ditambahkan (taruh contoh_kelas.jpg di folder yang sama dengan app.py).")
    st.caption(DATASET_CREDIT)

with tabs[2]:
    st.subheader("Perbandingan eksperimen pada citra bersih")
    st.dataframe(EKSPERIMEN, use_container_width=True)
    st.bar_chart(EKSPERIMEN["Akurasi (%)"])
    st.write("Penambahan skala LBP menaikkan akurasi sekitar 19 poin, dan penyetelan SVM menambah sekitar 4 poin.")
    if os.path.exists("cm_original.png"):
        st.image("cm_original.png", caption="Confusion matrix pada citra bersih")

with tabs[3]:
    st.subheader("Kurva tingkat gangguan")
    pilih = st.selectbox("Jenis gangguan", list(SEV))
    xs, a, b = SEV[pilih]
    st.line_chart(pd.DataFrame({"Tanpa augmentasi": a, "Dengan augmentasi": b}, index=[str(x) for x in xs]))
    st.caption("Sumbu y: akurasi (%). Augmentasi dilatih pada noise sigma 1-10, blur sigma 0,3-1,5, "
               "resolusi 64-112, brightness dan contrast 0,7-1,3. Di luar rentang itu model tetap rapuh.")
    st.subheader("Perbandingan eksperimen pada 12 kondisi")
    eks = st.multiselect("Eksperimen", list(KONDISI.columns), default=["Final", "Dilatih augmentasi"])
    if eks:
        st.bar_chart(KONDISI[eks])
    st.dataframe(KONDISI, use_container_width=True)

with tabs[4]:
    st.subheader("Mengapa akurasi runtuh?")
    st.write("Semakin parah gangguannya, semakin banyak citra diprediksi sebagai satu kelas yang sama (kelas 6). "
             "Akurasi 7,5% pada noise berat sama dengan porsi kelas 6 di data uji (86 dari 1142), "
             "jadi model menebak satu kelas, bukan menebak acak.")
    st.dataframe(DIAG, use_container_width=True)
    st.caption("Dihitung pada model dasar. Penjelasan penyebab (histogram LBP bergeser ke pola yang dikaitkan dengan "
               "kelas 6) masih berupa hipotesis.")

with tabs[5]:
    pilihan = st.radio("Model", ["final", "augment"], horizontal=True,
                       format_func=lambda x: "Model biasa" if x == "final" else "Model dilatih augmentasi")
    path = f"model_{pilihan}.joblib"
    if not os.path.exists(path):
        st.warning(f"{path} belum ada. Jalankan train_model.py di Colab lalu taruh file model di folder ini.")
    else:
        @st.cache_resource
        def load(p):
            return joblib.load(p)

        model = load(path)
        up = st.file_uploader("Unggah foto kayu", type=["jpg", "jpeg", "png"])
        a, b, c = st.columns(3)
        noise = a.slider("Noise (sigma)", 0, 30, 0)
        blur = a.slider("Blur (sigma)", 0.0, 3.0, 0.0, 0.1)
        res = b.select_slider("Resolusi (piksel)", options=[32, 48, 64, 80, 96, 112, 128], value=128)
        bright = b.slider("Brightness (faktor)", 0.5, 1.5, 1.0, 0.1)
        contr = c.slider("Contrast (faktor)", 0.5, 1.5, 1.0, 0.1)
        if up:
            img = preprocess(np.array(Image.open(up).convert("L")))
            deg = degrade(img, noise, blur, res, bright, contr, np.random.default_rng(0))
            i1, i2 = st.columns(2)
            i1.image(img, caption="Asli", clamp=True, width=300)
            i2.image(deg, caption="Setelah gangguan", clamp=True, width=300)
            for nama, im in [("Asli", img), ("Setelah gangguan", deg)]:
                sc = model.decision_function(lbp_features(im).reshape(1, -1))[0]
                top = np.argsort(sc)[::-1][:3]
                st.write(f"**{nama}:** " + ", ".join(
                    CLASS_NAMES.get(str(model.classes_[k]), str(model.classes_[k])) for k in top)
                    + "  (urutan: paling mungkin dulu)")
        else:
            st.info("Unggah foto kayu untuk mencoba.")

with tabs[6]:
    st.markdown("""
**Kesimpulan**
1. LBP tiga skala dengan SVM mencapai 82,1% pada citra bersih (86,4% setelah penyetelan), jauh di atas satu skala (62,8%).
2. Model tahan terhadap kenaikan kecerahan dan kontras, tetapi sangat rentan terhadap noise, blur, dan resolusi rendah.
3. Akurasi citra bersih bukan ukuran ketahanan.
4. Kegagalan bersifat sistematis: citra rusak cenderung diprediksi sebagai kelas 6.
5. Augmentasi paling efektif di dalam rentang latihan, tetapi model tetap rapuh di luar rentang itu.

**Keterbatasan**
- Data uji tidak seimbang dan ketidakpastian akurasi sekitar plus minus 2-3 poin.
- Satu pembagian data (seed 42); kemiripan antar citra yang bisa menyebabkan kebocoran data belum diperiksa.
- Gangguan bersifat simulasi, bukan kondisi kamera nyata.
- Model demo dilatih ulang untuk dashboard, sehingga akurasinya bisa sedikit berbeda dari tabel.
""")
