# lbp-svm-wood-robustness

Robustness Analysis of Wood Image Classification Using Local Binary Pattern (LBP) and Support Vector Machine (SVM) under Varying Image Quality Conditions.

**Analisis Robustness Klasifikasi Citra Kayu Menggunakan Local Binary Pattern dan Support Vector Machine terhadap Variasi Kualitas Citra**
Tugas Besar — Project Sains Data

> Anggota tim baru: ikuti [PANDUAN_KONTRIBUTOR.md](PANDUAN_KONTRIBUTOR.md).

---

## Tujuan

Mengukur seberapa tahan model klasifikasi citra kayu berbasis **LBP + SVM (RBF)** ketika kualitas citra uji menurun. Model dilatih pada citra asli, lalu diuji pada citra uji yang diberi gangguan.

| Jenis gangguan | Level pada pengujian 12 kondisi | Level pada kurva severity |
|---|---|---|
| Brightness | ×0,7 dan ×1,3 | ×0,5 sampai ×1,5 |
| Contrast | ×0,7 dan ×1,3 | ×0,5 sampai ×1,5 |
| Gaussian blur | kernel 3×3, 5×5 | σ 0 sampai 2,0 |
| Gaussian noise | σ = 10, 25, 50 | σ 0 sampai 25 |
| Resolusi | 64×64, 32×32 | 128 sampai 32 piksel |

Metrik: accuracy, precision, recall, F1-score (macro), dan penurunan accuracy terhadap citra bersih.

## Data

**Wood Species Dataset** (Barmpoutis, 2019), lisensi **CC BY 4.0**: https://zenodo.org/records/2545611

- **12 kelas** kayu (diberi nomor 1–12), **8.543** citra JPEG berukuran **200×200** (halaman Zenodo menyebut 8.544).
- Folder `Train` (5.708 citra, subfolder per kelas) dan `Test` (2.835 citra, berkas langsung; kelas dibaca dari angka setelah `_` pada nama berkas, mis. `1000_1.jpg` = kelas 1). Rasio Train:Test ≈ 2:1 di setiap kelas.
- Kelas **tidak seimbang** (296 sampai 1.532 citra per kelas), sehingga F1-macro dilaporkan berdampingan dengan accuracy.

| Kelas | Total | Train | Test |
| --- | ---: | ---: | ---: |
| 1 | 1,403 | 936 | 467 |
| 2 | 296 | 200 | 96 |
| 3 | 1,532 | 1,024 | 508 |
| 4 | 600 | 400 | 200 |
| 5 | 696 | 464 | 232 |
| 6 | 648 | 432 | 216 |
| 7 | 460 | 308 | 152 |
| 8 | 332 | 224 | 108 |
| 9 | 332 | 224 | 108 |
| 10 | 660 | 440 | 220 |
| 11 | 828 | 552 | 276 |
| 12 | 756 | 504 | 252 |

- Pemeriksaan (`cek_dataset.py`): label di nama berkas cocok dengan nama folder (0 ketidakcocokan) dan tidak ada duplikat persis antara Train dan Test. Dokumentasi dataset tidak menjelaskan cara Train dan Test dibuat (lihat Keterbatasan).
- Semua citra diubah ke grayscale dan di-resize ke **128×128**.

**Sitasi** (wajib menyebut sumber; periksa teks sitasi resmi di halaman Zenodo):

> Barmpoutis, P., Dimitropoulos, K., Barboutis, I., Grammalidis, N., & Lefakis, P. (2018). Wood species recognition through multidimensional texture analysis. *Computers and Electronics in Agriculture*, 144, 241–248.
> Barmpoutis, P. (2019). Wood Species Dataset [Data set]. Zenodo. https://zenodo.org/records/2545611

## Alur pipeline

```
citra → grayscale → resize 128×128 → [degradasi, hanya data uji] → LBP histogram → StandardScaler → SVM RBF → metrik
```

- Degradasi diterapkan **setelah** resize ke 128×128 agar tingkat gangguan konsisten.
- Kondisi acak (noise) diulang 5 kali dengan seed berbeda dan dilaporkan sebagai rata-rata (± std di file CSV).
- **Konfigurasi final:** LBP uniform multi-scale (P,R) = (8,1), (16,2), (24,3), histogram global; StandardScaler; SVM RBF dengan `C=10`, `gamma='scale'`.
- **Strategi perbaikan robustness:** latih dengan augmentasi (`--augment`): tiap citra latih ditambah 2 salinan dengan satu gangguan acak ringan (blur σ 0,3–1,5; noise σ 1–10; resolusi 50%–87,5% dari sisi citra; brightness dan contrast ×0,7–1,3).

## Hasil

> Angka berasal dari satu pembagian data (Train/Test bawaan dataset) dan satu kali pelatihan per model. Dengan 2.835 citra uji, galat sampling accuracy sekitar ±1,6 poin; selisih yang lebih kecil sebaiknya tidak ditafsirkan sebagai tren. Lihat Keterbatasan.

### 1. Fitur, ukuran citra, dan tuning (citra bersih)

| Konfigurasi | F1 validasi silang (latih) | F1-macro uji | Accuracy uji |
| --- | ---: | ---: | ---: |
| LBP global (8,1), C=10 | — | 0.491 | 56.8% |
| LBP grid 4×4, C=10 | — | 0.443 | 50.8% |
| **Multi-scale 128 px, C=10 (final)** | 0.810 | **0.748** | **77.5%** |
| Multi-scale 128 px, tuned (C=100, γ=0,1) | 0.848 | 0.757 | 77.9% |
| Multi-scale 200 px, C=10 | 0.784 | 0.709 | 74.5% |
| Multi-scale 200 px, tuned (C=100, γ=0,1) | 0.840 | 0.733 | 75.7% |
| Multi-scale 128 px + augmentasi | — | 0.724 | 75.1% |

- Multi-scale jauh lebih baik daripada global dan grid. Grid 4×4 justru lebih buruk daripada global pada dataset ini.
- Ukuran asli 200 px **tidak** lebih baik daripada 128 px (baik pada validasi silang maupun data uji), sehingga ukuran kerja tetap 128×128.
- Tuning (`C=100`, `γ=0,1`) menaikkan F1 validasi silang, tetapi keuntungannya di data uji kecil (77,9% vs 77,5%, di dalam galat sampling) dan modelnya sedikit lebih rapuh terhadap gangguan, sehingga `C=10` dipertahankan.
- F1 validasi silang pada data latih (0,81) lebih tinggi daripada F1 uji (0,75); penyebabnya belum bisa dipisahkan (lihat Keterbatasan).

### 2. Pengujian 12 kondisi

| Kondisi | Global | Multi-scale | Multi-scale + augmentasi |
| --- | ---: | ---: | ---: |
| Original | 56.8% | 77.5% | 75.1% |
| Brightness −30% | 32.2% | 55.5% | 66.3% |
| Brightness +30% | 51.7% | 73.7% | 71.7% |
| Contrast −30% | 31.9% | 54.7% | 65.2% |
| Contrast +30% | 54.3% | 77.0% | 74.5% |
| Blur 3×3 | 25.8% | 31.3% | 71.1% |
| Blur 5×5 | 13.0% | 21.8% | 69.7% |
| Noise σ=10 | 7.9% | 9.5% | 43.2% |
| Noise σ=25 | 7.6% | 7.6% | 11.7% |
| Noise σ=50 | 7.6% | 7.6% | 5.5% |
| Resolusi 64×64 | 18.7% | 21.6% | 66.1% |
| Resolusi 32×32 | 7.6% | 7.8% | 26.6% |

- Model yang hanya dilatih dengan citra bersih **runtuh** terhadap noise (σ=10 sudah 9,5%) dan turun jauh pada blur dan penurunan resolusi.
- Menggelapkan citra (brightness atau contrast ×0,7) menurunkan accuracy sekitar 22 poin; mencerahkan (+30%: −3,8 poin) atau menaikkan kontras (+30%: −0,4 poin) berpengaruh kecil.
- Latih dengan augmentasi memulihkan blur 3×3 (31,3% → 71,1%), blur 5×5 (21,8% → 69,7%), resolusi 64 (21,6% → 66,1%), dan sebagian noise σ=10 (9,5% → 43,3%), dengan biaya 2,3 poin pada citra bersih (77,5% → 75,1%).
- Noise σ=25 dan 50 tetap runtuh pada kedua model.

### 3. Kurva severity: tanpa vs dengan augmentasi

Konfigurasi multi-scale. Rentang yang dilatihkan: noise σ 1–10, blur σ 0,3–1,5, resolusi 64–112, brightness dan contrast ×0,7–1,3.

**Gaussian noise (σ)**

| Level | 0 | 1 | 2 | 3 | 5 | 8 | 10 | 15 | 25 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tanpa augmentasi | 77.5% | 61.2% | 43.1% | 31.8% | 19.1% | 12.1% | 9.5% | 8.0% | 7.6% |
| Dengan augmentasi | 75.1% | 71.4% | 66.2% | 61.9% | 58.9% | 51.0% | 43.2% | 24.9% | 11.7% |

**Gaussian blur (σ)**

| Level | 0 | 0.3 | 0.5 | 0.75 | 1.0 | 1.5 | 2.0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tanpa augmentasi | 77.5% | 77.5% | 61.6% | 32.3% | 23.5% | 9.3% | 7.6% |
| Dengan augmentasi | 75.1% | 75.1% | 73.5% | 72.5% | 70.0% | 58.6% | 24.5% |

**Resolusi (piksel)**

| Level | 128 | 112 | 96 | 80 | 64 | 48 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tanpa augmentasi | 77.5% | 42.8% | 38.5% | 34.0% | 21.6% | 16.5% | 7.8% |
| Dengan augmentasi | 75.1% | 72.1% | 71.8% | 71.2% | 66.1% | 55.2% | 26.6% |

**Brightness (faktor)**

| Level | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 | 1.1 | 1.2 | 1.3 | 1.4 | 1.5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tanpa augmentasi | 36.7% | 45.3% | 55.5% | 64.9% | 74.3% | 77.5% | 77.1% | 77.1% | 73.7% | 61.9% | 46.5% |
| Dengan augmentasi | 53.0% | 60.3% | 66.3% | 70.2% | 73.3% | 75.1% | 74.3% | 74.6% | 71.7% | 60.9% | 47.5% |

**Contrast (faktor)**

| Level | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 | 1.1 | 1.2 | 1.3 | 1.4 | 1.5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tanpa augmentasi | 35.7% | 44.9% | 54.7% | 66.1% | 74.2% | 77.5% | 77.7% | 77.1% | 77.0% | 76.3% | 76.2% |
| Dengan augmentasi | 50.4% | 58.9% | 65.2% | 69.9% | 73.0% | 75.1% | 74.5% | 74.2% | 74.5% | 73.5% | 72.9% |

![Perbandingan severity](results/perbandingan_severity_ms_zenodo_vs_severity_ms_aug_zenodo/perbandingan.png)

Tanpa augmentasi, noise σ=1 (satu tingkat dari 255) sudah menurunkan accuracy 16 poin (77,5% → 61,2%), dan pengecilan 128→112 piksel menurunkan 35 poin (→ 42,8%). Blur σ=0,3 tidak berpengaruh; σ=0,5 menurunkan 16 poin.

### 4. Ringkasan: dalam vs luar rentang augmentasi

| Zona | Tanpa augmentasi | Dengan augmentasi | Selisih |
| --- | ---: | ---: | ---: |
| Citra bersih | 77.5% | 75.1% | −2.3 |
| Dalam rentang latih | 52.5% | **68.8%** | +16.3 |
| Luar rentang latih | 36.2% | 47.7% | +11.5 |

| Gangguan | Dalam rentang: tanpa | Dalam rentang: dengan | Luar rentang: tanpa | Luar rentang: dengan |
| --- | ---: | ---: | ---: | ---: |
| Gaussian blur | 40.8% | 69.9% | 7.6% | 24.5% |
| Resolusi | 34.2% | 70.3% | 12.1% | 40.9% |
| Gaussian noise | 29.5% | 58.8% | 7.8% | 18.3% |
| Brightness | 71.4% | 72.2% | 47.6% | 55.4% |
| Contrast | 72.0% | 72.3% | 58.3% | 63.9% |

Pemulihan terjadi **di dalam** rentang yang dilatihkan, terutama untuk blur, resolusi, dan noise. Brightness dan contrast hampir tidak berubah pada rata-rata (selisih ±1 poin): sisi gelap (×0,7–0,8) membaik sekitar 4–11 poin, tetapi sisi terang turun 2–3 poin karena akurasi bersih ikut turun. Di luar rentang (noise σ≥15, blur σ=2,0, resolusi ≤48, brightness ×1,4–1,5) model tetap lemah. Karena jenis gangguan yang dievaluasi sama dengan yang dilatihkan, bagian "dalam rentang" bukan ujian ketahanan independen; bagian "luar rentang" adalah ujian yang lebih jujur. Baca argumen utama dari kurva per level, bukan dari rata-rata zona.

### 5. Analisis per kelas (E5)

F1 per kelas pada citra bersih (model bersih vs model augmentasi):

| Kelas | Citra uji | F1 model bersih | F1 model augmentasi | Selisih |
| --- | ---: | ---: | ---: | ---: |
| 1 | 467 | 0.839 | 0.797 | -0.042 |
| 2 | 96 | 0.626 | 0.535 | -0.091 |
| 3 | 508 | 0.786 | 0.766 | -0.020 |
| 4 | 200 | 0.792 | 0.787 | -0.005 |
| 5 | 232 | 0.694 | 0.689 | -0.005 |
| 6 | 216 | 0.787 | 0.769 | -0.018 |
| 7 | 152 | 0.702 | 0.693 | -0.009 |
| 8 | 108 | 0.696 | 0.681 | -0.015 |
| 9 | 108 | 0.690 | 0.677 | -0.013 |
| 10 | 220 | 0.729 | 0.732 | +0.003 |
| 11 | 276 | 0.830 | 0.799 | -0.031 |
| 12 | 252 | 0.809 | 0.757 | -0.052 |

- F1 per kelas berkisar 0,63–0,84; tidak ada satu atau dua kelas yang menyeret hasil. Kelas dengan data paling sedikit (2, 8, 9) cenderung F1 terendah, tetapi hubungannya tidak ketat (kelas 4 dengan 200 citra uji: 0,792).
- Biaya augmentasi pada citra bersih tidak merata: terbesar pada kelas 2 (−0,091, kelas terkecil), lalu kelas 12 (−0,052), kelas 1 (−0,042), dan kelas 11 (−0,031).

Kelas yang paling sering diprediksi pada tiap kondisi (angka dalam kurung: persentase prediksi, dan jumlah kelas berbeda yang muncul):

| Kondisi | Model bersih: kelas yang paling sering diprediksi | Model augmentasi: kelas yang paling sering diprediksi |
| --- | ---: | ---: |
| Original | kelas 1 (18,3%; 12 kelas muncul) | kelas 1 (19,5%; 12 kelas muncul) |
| Brightness −30% | kelas 3 (20,1%; 12) | kelas 3 (20,1%; 12) |
| Contrast −30% | kelas 3 (19,3%; 12) | kelas 3 (19,8%; 12) |
| Blur 3×3 | **kelas 6 (39,5%; 11)** | kelas 1 (18,9%; 12) |
| Noise σ=10 | **kelas 6 (95,0%; 8)** | kelas 11 (21,8%; 12) |
| Resolusi 64×64 | **kelas 6 (65,6%; 9)** | kelas 1 (22,1%; 12) |

Pada model bersih, tiga gangguan frekuensi halus yang berlawanan arah (blur menghaluskan, noise menambah detail, pengecilan resolusi membuang detail) mengarahkan prediksi ke **kelas yang sama (kelas 6)**, sampai 95% pada noise σ=10. Pada model augmentasi tidak ada kelas penyerap: prediksi tersebar ke 12 kelas. Ini konsisten dengan dugaan bahwa ketika fitur keluar dari distribusi latih, keputusan SVM ditentukan oleh bias model dan bukan oleh isi tekstur; mekanismenya belum diuji langsung. Peta recall per kelas × kondisi ada di `results/analisis_kelas/heatmap_recall.png`.

## Kesimpulan

1. Pada Wood Species Dataset, LBP multi-scale + SVM RBF mencapai **77,5%** accuracy (F1-macro 0,748) pada citra bersih, jauh di atas LBP global (56,8%) dan grid 4×4 (50,8%).
2. Model yang dilatih hanya dengan citra bersih **sangat rapuh terhadap perubahan detail halus**: noise σ=1 menurunkan accuracy 16 poin, noise σ=10 meruntuhkannya ke 9,5%, dan pengecilan 128→112 piksel menurunkannya 35 poin. Pada runtuhnya, prediksi terkumpul di satu kelas (kelas 6).
3. Gangguan intensitas bersifat **bertahap**: menggelapkan atau menurunkan kontras menurunkan accuracy sedikit demi sedikit (×0,7: sekitar −22 poin), sedangkan kontras sampai ×1,5 (−1,2 poin) dan kecerahan sampai ×1,2 hampir tidak berpengaruh (×1,3: −3,8 poin).
4. **Melatih dengan augmentasi gangguan ringan** memulihkan kinerja di dalam rentang yang dilatihkan (rata-rata 52,5% → 68,8%; blur +29 poin, noise +29 poin, resolusi +36 poin) dan menghilangkan kelas penyerap, dengan biaya 2,3 poin pada citra bersih.
5. Ketahanan hasil augmentasi **terbatas pada rentang yang dilatihkan**, dan noise tetap gangguan tersulit (σ=10 dengan augmentasi: 43,3% vs 75,1% bersih).
6. Model yang lebih disesuaikan ke data latih (ukuran 200 px, tuning `C=100`) cenderung **lebih rapuh** daripada konfigurasi final, walau akurasi bersihnya setara.

## Keterbatasan

- **Satu pembagian data (Train/Test bawaan) dan satu kali latih per model**, tanpa rentang kepercayaan.
- **Cara Train dan Test dibuat tidak terdokumentasi.** F1 validasi silang di data latih (0,81) lebih tinggi daripada F1 uji (0,75). Bisa berarti citra latih saling mirip (misalnya potongan dari sumber yang sama) atau data uji berbeda kondisi; keduanya belum dapat dibedakan. Pemeriksaan kebocoran hanya mencakup duplikat persis.
- **Kelas tidak seimbang**, dan biaya augmentasi tidak merata antar kelas.
- **Pemilihan konfigurasi** (multi-scale, 128 px, `C=10`) memakai F1 validasi silang dan hasil data uji bersamaan, sehingga angka uji sedikit optimistis.
- **Gangguan adalah simulasi** yang diterapkan pada citra 128×128 yang sudah diperkecil dari 200×200; belum tentu mewakili gangguan pengambilan gambar nyata. Degradasi pada resolusi asli sebelum di-resize belum diuji.
- **Evaluasi "dalam rentang"** memakai jenis gangguan yang sama dengan augmentasi latih.
- Penyebab asimetri gangguan intensitas (gelap merusak, terang tidak) dan mekanisme runtuhnya prediksi ke satu kelas belum diuji langsung.

## Struktur repo

```
lbp-svm-wood-robustness/
├── README.md
├── PANDUAN_KONTRIBUTOR.md
├── requirements.txt
├── config.py                  # parameter eksperimen (seed, LBP, SVM, path, LABEL_ALIASES)
├── run_experiment.py          # pengujian 12 kondisi (+ --augment, --presmooth, --cv, --tune, --img-size)
├── run_severity.py            # kurva severity (level halus)
├── bandingkan_severity.py     # membandingkan dua hasil severity
├── analisis_kelas.py          # E5: analisis per kelas
├── cek_dataset.py             # jumlah per kelas, ukuran citra, konsistensi label, duplikat
├── diagnose.py                # distribusi prediksi per kondisi, pergeseran histogram LBP
├── src/
│   ├── data_loader.py         # baca dataset (Train/<kelas>/ dan Test/ datar), cek konsistensi kelas
│   ├── features.py            # LBP (global / grid / multi-scale, pre-smoothing)
│   ├── degradations.py        # brightness, contrast, blur, noise, resolusi, augmentasi acak
│   ├── training.py            # penyusunan data latih (+ augmentasi)
│   ├── model.py               # SVM + tuning GridSearchCV
│   └── evaluate.py            # metrik, run robustness, plot
├── notebooks/
│   └── 01_pipeline_utama.ipynb
├── tests/
│   └── test_pipeline.py       # smoke test (dataset sintetis)
├── results/                   # satu subfolder per eksperimen
└── data/                      # lokal saja, TIDAK di-commit (Train/, Test/)
```

### Peta folder `results/`

| Folder | Isi |
|---|---|
| `baseline_zenodo` | LBP global, `C=10` |
| `grid_zenodo` | LBP grid 4×4 |
| `ms_zenodo` | multi-scale, 128 px (model final, tanpa augmentasi) |
| `ms_cv` | sama dengan `ms_zenodo` + F1 validasi silang |
| `ms_200_cv`, `ms_200_tuned` | multi-scale pada 200 px (`C=10`; tuned) |
| `ms_tuned_zenodo` | multi-scale 128 px + grid search (`C=100`, `γ=0,1`) |
| `ms_aug_zenodo` | multi-scale 128 px + augmentasi |
| `severity_ms_zenodo`, `severity_ms_aug_zenodo` | kurva severity tanpa dan dengan augmentasi |
| `perbandingan_severity_ms_zenodo_vs_severity_ms_aug_zenodo` | grafik dan tabel perbandingan |
| `analisis_kelas` | F1 dan recall per kelas, kelas penyerap, heatmap |
| `cek_dataset.csv` | ringkasan jumlah dan pengecekan dataset |

## Dataset dan setup

Dataset **tidak disimpan di GitHub**. Unduh dari Zenodo (https://zenodo.org/records/2545611) atau dari salinan Drive tim (tautan ada di panduan kontributor), lalu letakkan sehingga `Train` dan `Test` langsung berada di dalam `data/`:

```
data/
├── Train/   1/ 2/ ... 12/      (berkas <nomor_foto>_<kelas>.jpg)
└── Test/    <nomor_foto>_<kelas>.jpg ...
```

Nama folder split tidak peka huruf besar/kecil. Lokasi dicari berurutan: variabel lingkungan `WOOD_DATASET_DIR` → path Google Drive Colab (lihat `config.py`) → folder `data/`.

```bash
git clone https://github.com/AdityaTq/lbp-svm-wood-robustness.git
cd lbp-svm-wood-robustness
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -q
python cek_dataset.py
```

### Google Colab

Cara termudah mencoba tanpa memasang apa pun di laptop: buka `notebooks/01_pipeline_utama.ipynb` di Colab (*File → Open notebook → GitHub*, centang *Include private repos*, pilih repo ini; atau unggah berkas `.ipynb`-nya). Karena repo private, notebook meminta token GitHub yang disimpan di **Secrets** Colab (`GITHUB_TOKEN`) dan dataset dihubungkan lewat shortcut Google Drive; langkah rincinya ada di sel pertama notebook. Setelah itu cukup **Runtime → Run all**.

## Mereproduksi hasil

> **Penting:** konfigurasi bawaan `config.py` masih LBP global (baseline). Untuk konfigurasi final, **selalu** sertakan `--scales 8,1 16,2 24,3`.

```bash
# Tabel 1: fitur, ukuran, tuning
python run_experiment.py --name baseline_zenodo
python run_experiment.py --grid 4 4 --name grid_zenodo
python run_experiment.py --scales 8,1 16,2 24,3 --cv --name ms_cv
python run_experiment.py --scales 8,1 16,2 24,3 --img-size 200 --cv --name ms_200_cv
python run_experiment.py --scales 8,1 16,2 24,3 --img-size 200 --tune --name ms_200_tuned
python run_experiment.py --scales 8,1 16,2 24,3 --tune --name ms_tuned_zenodo

# Tabel 2: 12 kondisi
python run_experiment.py --scales 8,1 16,2 24,3 --name ms_zenodo
python run_experiment.py --scales 8,1 16,2 24,3 --augment --name ms_aug_zenodo

# Tabel 3 dan 4: kurva severity dan perbandingan
python run_severity.py --scales 8,1 16,2 24,3 --name severity_ms_zenodo
python run_severity.py --scales 8,1 16,2 24,3 --augment --name severity_ms_aug_zenodo
python bandingkan_severity.py severity_ms_zenodo severity_ms_aug_zenodo

# Tabel 5 dan 6: analisis per kelas
python analisis_kelas.py --scales 8,1 16,2 24,3
```

Hasil tersimpan di `results/<nama>/`.

## Rencana eksperimen

- [x] **E0 — Baseline:** LBP global (8,1)
- [x] **E1 — Tuning SVM:** `C=100`, `γ=0,1` terpilih, tidak dipakai (keuntungan uji kecil, lebih rapuh)
- [x] **E2 — LBP grid 4×4**
- [x] **E3 — LBP multi-scale** (8,1), (16,2), (24,3)
- [x] **E4 — Kurva severity** (noise, blur, resolusi, brightness, contrast)
- [x] **E5 — Analisis per kelas** (F1, recall, kelas penyerap)
- [x] **E7 — Latih dengan augmentasi** gangguan ringan
- [ ] **E8 — Pre-smoothing** sebelum LBP pada dataset ini (opsi `--presmooth` sudah tersedia)
- [ ] **E6 — Kebocoran data:** duplikat persis sudah dicek (nol); kemiripan antar citra Train dan Test belum
- [ ] **E9 — Pengulangan:** beberapa seed augmentasi dan pelatihan untuk rentang kepercayaan
- [ ] **E10 — Degradasi pada resolusi asli** (200×200) sebelum resize

## Pembagian tugas

| Bagian | Penanggung jawab | File utama |
|---|---|---|
| Dataset, loader, cek leakage | _isi nama_ | `src/data_loader.py`, `cek_dataset.py` |
| Fitur LBP | _isi nama_ | `src/features.py` |
| Degradasi citra + augmentasi | _isi nama_ | `src/degradations.py`, `src/training.py` |
| SVM, tuning, evaluasi | _isi nama_ | `src/model.py`, `src/evaluate.py` |
| Visualisasi + laporan | _isi nama_ | `bandingkan_severity.py`, `analisis_kelas.py`, `results/` |

## Alur kerja Git

1. **Jangan push langsung ke `main`.** Buat branch per tugas: `git checkout -b fitur/nama-fitur`.
2. Commit kecil dengan pesan jelas, lalu buka **Pull Request** dan minta minimal satu review.
3. Jalankan `pytest -q` sebelum PR.
4. Ubah parameter eksperimen hanya di `config.py`, jangan di-hardcode.
5. Bersihkan output notebook sebelum commit: `pip install nbstripout && nbstripout --install`.
6. Satu eksperimen = satu `--name` unik, supaya hasil tidak saling menimpa.
7. Jangan commit dataset atau token.

## Catatan

- Folder `Test` hanya untuk evaluasi akhir; tuning parameter memakai data latih (validasi silang).
- Notebook `notebooks/01_pipeline_utama.ipynb` adalah versi interaktif pipeline yang sama (pilih konfigurasi, augmentasi, dan kondisi demo lewat formulir) dan bisa dijalankan di Google Colab maupun lokal. Hasil resmi di README dihasilkan dari skrip di atas.
- Jika kelas tidak seimbang, lihat juga hasil per kelas, bukan hanya accuracy.
