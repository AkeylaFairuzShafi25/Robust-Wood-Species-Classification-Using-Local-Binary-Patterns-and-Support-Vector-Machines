"""Membaca dataset citra kayu.

Dua tata letak split didukung (nama folder split tidak peka huruf besar/kecil):
  1. <split>/<kelas>/<berkas>     -> label = nama folder kelas      (contoh: Train/1/100_1.jpg)
  2. <split>/<berkas>             -> label = angka setelah '_' pada nama berkas
                                     (contoh: Test/1000_1.jpg -> kelas '1')
Nama berkas berpola  <nomor_foto>_<kelas>.<ekstensi>  (Wood Species Dataset, Zenodo 2545611).

Semua citra langsung diubah ke grayscale dan di-resize ke IMG_SIZE saat dibaca,
sehingga degradasi kualitas selalu diterapkan pada ukuran yang sama.
"""
import re
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def find_subdir(root, name):
    """Cari subfolder tanpa peduli huruf besar/kecil (Train == train). None jika tidak ada."""
    root = Path(root)
    if not root.exists():
        return None
    for p in root.iterdir():
        if p.is_dir() and p.name.lower() == name.lower():
            return p
    return None


def parse_filename(path):
    """'100_1.jpg' -> (100, '1'); (None, None) jika nama tidak berpola <foto>_<kelas>."""
    m = re.fullmatch(r"(\d+)_(\d+)", Path(path).stem)
    if not m:
        return None, None
    return int(m.group(1)), m.group(2)


def class_order(classes):
    """Urutan kelas natural: '1','2',...,'10','11','12' (bukan '1','10','11','12','2')."""
    def key(c):
        c = str(c)
        return (0, int(c), "") if c.isdigit() else (1, 0, c)
    return sorted(classes, key=key)


def iter_image_files(split_dir, label_aliases=None):
    """Hasilkan (path, label) untuk semua citra di satu split (kedua tata letak)."""
    aliases = label_aliases or {}
    split_dir = Path(split_dir)
    if not split_dir.exists():
        return
    for p in sorted(split_dir.iterdir()):
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS:
                    yield f, aliases.get(p.name, p.name)
        elif p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            _, label = parse_filename(p)
            if label is None:
                print("Peringatan: nama berkas tidak berpola <foto>_<kelas>, dilewati:", p.name)
                continue
            yield p, aliases.get(label, label)


def preprocess_image(image_bgr, img_size):
    """BGR -> grayscale -> resize. Mengembalikan array uint8 2D."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, img_size, interpolation=cv2.INTER_AREA)


def read_split(split_dir, img_size, label_aliases=None):
    """Baca satu split. Return (list citra gray, list label)."""
    images, labels = [], []
    for path, label in iter_image_files(split_dir, label_aliases):
        img = cv2.imread(str(path))
        if img is None:
            print("Peringatan: gambar tidak terbaca:", path)
            continue
        images.append(preprocess_image(img, img_size))
        labels.append(label)
    return images, labels


def load_dataset(dataset_dir, img_size, seed=42, test_size=0.20, label_aliases=None):
    """Return X_train, X_test, y_train, y_test (X berupa list citra gray).

    - Jika ada folder train & test: train(+valid) dipakai melatih, test untuk uji.
    - Jika tidak: subfolder kelas dibaca langsung lalu dibagi stratified.
    """
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Folder dataset tidak ditemukan: {dataset_dir}")

    if label_aliases is None:   # default: ambil dari config.LABEL_ALIASES
        try:
            import config
            label_aliases = getattr(config, "LABEL_ALIASES", {})
        except ImportError:
            label_aliases = {}

    train_dir = find_subdir(dataset_dir, "train")
    valid_dir = find_subdir(dataset_dir, "valid") or find_subdir(dataset_dir, "val")
    test_dir = find_subdir(dataset_dir, "test")

    if train_dir and test_dir:
        X_train, y_train = read_split(train_dir, img_size, label_aliases)
        if valid_dir:
            X_valid, y_valid = read_split(valid_dir, img_size, label_aliases)
            X_train += X_valid
            y_train += y_valid
        X_test, y_test = read_split(test_dir, img_size, label_aliases)
        if not X_train or not X_test:
            raise ValueError("Data train atau test kosong. Periksa struktur folder.")
        check_class_consistency(y_train, y_test)
        mode = "train" + ("(+valid)" if valid_dir else "") + " / test dari folder"
    else:
        X_all, y_all = read_split(dataset_dir, img_size, label_aliases)
        if not X_all:
            raise ValueError("Tidak ada gambar ditemukan di " + str(dataset_dir))
        X_train, X_test, y_train, y_test = train_test_split(
            X_all, y_all, test_size=test_size, random_state=seed, stratify=y_all
        )
        mode = f"split stratified {int((1 - test_size) * 100)}:{int(test_size * 100)}"

    print(f"Mode: {mode} | latih={len(X_train)} uji={len(X_test)} "
          f"kelas={len(set(y_train))}")
    return X_train, X_test, np.array(y_train), np.array(y_test)


def check_class_consistency(y_train, y_test):
    """Hentikan program jika himpunan kelas train dan test tidak sama.
    Kasus umum: nama folder kelas berbeda (typo) antar split."""
    train_cls, test_cls = set(y_train), set(y_test)
    if train_cls == test_cls:
        return
    only_train = class_order(train_cls - test_cls)
    only_test = class_order(test_cls - train_cls)
    raise ValueError(
        "Kelas pada train dan test tidak sama!\n"
        f"  Hanya ada di train: {only_train}\n"
        f"  Hanya ada di test : {only_test}\n"
        "Periksa nama folder/berkas kelas (mungkin typo). Jika sudah dipastikan satu kelas yang sama, "
        "isi LABEL_ALIASES di config.py, contoh: {\"7017\": \"7012\"}"
    )
