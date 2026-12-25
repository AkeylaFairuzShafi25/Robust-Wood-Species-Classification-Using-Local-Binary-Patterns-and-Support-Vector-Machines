"""Konfigurasi terpusat. Ubah parameter eksperimen HANYA di sini
supaya seluruh anggota tim memakai pengaturan yang sama."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------- Reproducibility
SEED = 42
N_NOISE_RUNS = 5          # pengulangan untuk kondisi acak (Gaussian noise)

# ---------------------------------------------------------------- Dataset
# Urutan prioritas lokasi dataset:
#   1. Environment variable WOOD_DATASET_DIR
#   2. Google Drive (jika dijalankan di Colab)
#   3. folder ./data lokal
_COLAB_PATH = Path("/content/drive/MyDrive/Tubes PSD/Data")


def get_dataset_dir() -> Path:
    env = os.environ.get("WOOD_DATASET_DIR")
    if env:
        return Path(env)
    if _COLAB_PATH.exists():
        return _COLAB_PATH
    return ROOT / "data"


DATASET_DIR = get_dataset_dir()

# Pemetaan nama kelas -> nama yang benar (untuk memperbaiki typo antar split TANPA mengubah
# dataset). Dataset Wood Species (Zenodo) tidak memerlukannya. Contoh jika dibutuhkan: {"7017": "7012"}
LABEL_ALIASES = {}
OUTPUT_DIR = ROOT / "results"

# ---------------------------------------------------------------- Preprocessing
IMG_SIZE = (128, 128)     # (lebar, tinggi) setelah resize

# ---------------------------------------------------------------- LBP
LBP_METHOD = "uniform"
LBP_SCALES = [(8, 1)]     # daftar (P, R). Contoh multi-scale: [(8, 1), (16, 2), (24, 3)]
LBP_GRID = (1, 1)         # (baris, kolom). (1, 1) = histogram global (baseline); (4, 4) = grid

# ---------------------------------------------------------------- SVM
SVM_DEFAULT = {"C": 10, "gamma": "scale", "kernel": "rbf"}
SVM_GRID = {
    "svm__C": [0.1, 1, 10, 100],
    "svm__gamma": ["scale", 0.01, 0.1, 1],
}
CV_FOLDS = 5
