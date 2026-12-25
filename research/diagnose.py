"""Diagnosis: kenapa accuracy runtuh pada blur / noise / resolusi?

Menghasilkan di results/diagnosis/:
  - distribusi_prediksi.csv : jumlah prediksi per kelas pada tiap kondisi
  - histogram_lbp.png       : rata-rata histogram LBP per kondisi (pergeseran fitur)
Juga mencetak ringkasan di terminal.

Jalankan:  python diagnose.py            (opsi: --grid 4 4 --dataset <path>)
"""
import argparse
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from src.data_loader import load_dataset
from src.degradations import CONDITIONS
from src.evaluate import run_robustness
from src.features import extract_features
from src.model import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", nargs=2, type=int, default=list(config.LBP_GRID))
    ap.add_argument("--dataset", default=None)
    args = ap.parse_args()
    grid, scales = tuple(args.grid), config.LBP_SCALES
    out = config.OUTPUT_DIR / "diagnosis"
    out.mkdir(parents=True, exist_ok=True)

    X_tr, X_te, y_tr, y_te = load_dataset(args.dataset or config.DATASET_DIR,
                                          config.IMG_SIZE, config.SEED)
    F_tr = extract_features(X_tr, scales, grid, config.LBP_METHOD)
    model = build_model(**config.SVM_DEFAULT).fit(F_tr, y_tr)
    classes = list(model.classes_)

    print("\n== Jumlah data per kelas ==")
    print(pd.DataFrame({"latih": pd.Series(y_tr).value_counts(),
                        "uji": pd.Series(y_te).value_counts()}).fillna(0).astype(int).sort_index())

    _, preds = run_robustness(model, X_te, y_te, seed=config.SEED, n_noise_runs=1,
                              scales=scales, grid=grid, method=config.LBP_METHOD)

    rows = {}
    print("\n== Prediksi per kondisi (kelas yang paling sering diprediksi) ==")
    for name, p in preds.items():
        c = Counter(p)
        rows[name] = {k: c.get(k, 0) for k in classes}
        top, n = c.most_common(1)[0]
        print(f"{name:20s} -> {top} ({n}/{len(p)} = {n/len(p):.0%}) | kelas berbeda: {len(c)}")
    pd.DataFrame(rows).T.to_csv(out / "distribusi_prediksi.csv")

    # rata-rata histogram LBP per kondisi (hanya histogram global agar mudah dibaca)
    show = ["Original", "Brightness +30%", "Gaussian Blur 3x3",
            "Gaussian Noise 10", "Resolution 64x64"]
    rng = np.random.default_rng(config.SEED)
    fig, ax = plt.subplots(figsize=(11, 5))
    width = 0.8 / len(show)
    for i, name in enumerate(show):
        fn = CONDITIONS[name][0]
        feats = extract_features([fn(im, rng) for im in X_te], scales, (1, 1), config.LBP_METHOD)
        mean = feats.mean(axis=0)
        ax.bar(np.arange(len(mean)) + i * width, mean, width, label=name)
    ax.set_xlabel("Bin LBP (uniform; bin terakhir = pola non-uniform)")
    ax.set_ylabel("Proporsi rata-rata")
    ax.set_title("Pergeseran histogram LBP akibat degradasi")
    ax.legend()
    plt.tight_layout()
    fig.savefig(out / "histogram_lbp.png", dpi=150)
    print("\nDisimpan di", out)


if __name__ == "__main__":
    main()