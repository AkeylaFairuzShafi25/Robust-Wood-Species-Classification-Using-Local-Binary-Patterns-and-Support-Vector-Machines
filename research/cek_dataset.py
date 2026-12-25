"""Pemeriksaan dataset (Wood Species Dataset, Zenodo 2545611, atau struktur serupa).

Memeriksa:
  1. jumlah citra per kelas per split dan keseimbangan kelas
  2. ukuran citra (apakah seragam)
  3. konsistensi label: nomor kelas di nama berkas vs nama folder
  4. kemungkinan kebocoran: duplikat persis, nama berkas sama di train & test, dan
     seberapa sering nomor foto uji bertetangga (n-1 / n+1) dengan foto latih di kelas yang sama
Hasil ringkas disimpan di results/cek_dataset.csv

Jalankan:  python cek_dataset.py
"""
import hashlib
from collections import defaultdict
from pathlib import Path

import pandas as pd
from PIL import Image

import config
from src.data_loader import class_order, find_subdir, iter_image_files, parse_filename

root = Path(config.DATASET_DIR)
aliases = getattr(config, "LABEL_ALIASES", {})

rows, hashes = [], defaultdict(list)
for split in ("train", "valid", "test"):
    sdir = find_subdir(root, split)
    if sdir is None:
        continue
    for f, label in iter_image_files(sdir, aliases):
        with Image.open(f) as im:
            size, fmt = im.size, im.format
        hashes[hashlib.md5(f.read_bytes()).hexdigest()].append((split, label, f.name))
        num, name_label = parse_filename(f)
        rows.append({"split": split, "kelas": label, "foto": num,
                     "kelas_di_nama_berkas": name_label,
                     "dalam_folder_kelas": f.parent != sdir,
                     "ukuran": f"{size[0]}x{size[1]}", "format": fmt,
                     "kb": f.stat().st_size / 1024, "nama": f.name})

if not rows:
    raise SystemExit(f"Tidak ada citra ditemukan di {root}")
df = pd.DataFrame(rows)
order = class_order(df["kelas"].unique())

print("\n== 1. Jumlah citra per kelas per split ==")
ct = pd.crosstab(df["kelas"], df["split"]).reindex(order)
ct["total"] = ct.sum(axis=1)
print(ct.to_string())
print(f"Total: {len(df)} citra | kelas: {len(order)} | "
      f"terbanyak/tersedikit = {ct['total'].max()}/{ct['total'].min()} "
      f"(rasio {ct['total'].max() / ct['total'].min():.2f})")

print("\n== 2. Ukuran citra ==")
print(df["ukuran"].value_counts().to_string())
print("Format:", df["format"].value_counts().to_dict())
print(f"Rata-rata ukuran berkas: {df['kb'].mean():.1f} KB")

print("\n== 3. Konsistensi label (nomor kelas di nama berkas vs nama folder) ==")
dlm = df[df["dalam_folder_kelas"]]
bad = dlm[dlm["kelas_di_nama_berkas"].astype(str) != dlm["kelas"].astype(str)]
print(f"Berkas di dalam folder kelas : {len(dlm)}")
print(f"Tidak cocok dengan nama folder: {len(bad)}")
if len(bad):
    print(bad[["split", "kelas", "nama"]].head(10).to_string(index=False))

print("\n== 4. Kemungkinan kebocoran antara train dan test ==")
dups = {h: v for h, v in hashes.items() if len(v) > 1}
cross = {h: v for h, v in dups.items() if len({x[0] for x in v}) > 1}
print(f"Duplikat persis lintas split : {len(cross)}")
for h, v in list(cross.items())[:5]:
    print("  ", v)

tr = df[df["split"].isin(["train", "valid"])]
te = df[df["split"] == "test"]
same_name = set(zip(tr["kelas"], tr["nama"])) & set(zip(te["kelas"], te["nama"]))
print(f"Nama berkas sama di train & test (kelas sama): {len(same_name)}")

summary = []
tot_te = tot_nb = 0
print("\nNomor foto per kelas (rentang) dan tetangga:")
for c in order:
    trn = set(tr[tr["kelas"] == c]["foto"].dropna().astype(int))
    ten = list(te[te["kelas"] == c]["foto"].dropna().astype(int))
    nb = sum(1 for n in ten if (n - 1) in trn or (n + 1) in trn)
    tot_te += len(ten)
    tot_nb += nb
    pct = nb / len(ten) * 100 if ten else float("nan")
    print(f"  kelas {c:>3}: train {min(trn) if trn else '-'}..{max(trn) if trn else '-'} | "
          f"test {min(ten) if ten else '-'}..{max(ten) if ten else '-'} | "
          f"foto uji dgn tetangga di train: {nb}/{len(ten)} ({pct:.0f}%)")
    summary.append({"kelas": c, "n_train": len(trn), "n_test": len(ten),
                    "uji_bertetangga_di_train": nb, "persen": round(pct, 1)})
if tot_te:
    print(f"\nTotal foto uji yang bernomor bertetangga dengan foto latih: "
          f"{tot_nb}/{tot_te} ({tot_nb / tot_te * 100:.0f}%)")
print("Catatan: tetangga hanya petunjuk. Dokumentasi dataset tidak menyebut apakah nomor "
      "berdekatan berasal dari gambar atau sampel kayu yang sama; periksa di makalah sumber. "
      "Duplikat persis tidak mendeteksi potongan (crop) dari foto yang sama.")

config.OUTPUT_DIR.mkdir(exist_ok=True)
out = ct.join(pd.DataFrame(summary).set_index("kelas")[["uji_bertetangga_di_train", "persen"]])
out.to_csv(config.OUTPUT_DIR / "cek_dataset.csv")
print("\nTersimpan di", config.OUTPUT_DIR / "cek_dataset.csv")
