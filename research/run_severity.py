"""E4 - Kurva severity: akurasi sebagai fungsi tingkat gangguan (level halus).

Model dilatih SEKALI pada citra bersih, lalu diuji pada banyak level gangguan
supaya terlihat di mana tepatnya model mulai gagal.

Contoh:
    python run_severity.py
    python run_severity.py --scales 8,1 16,2 24,3 --name severity_ms
    python run_severity.py --scales 8,1 16,2 24,3 --augment --name severity_ms_aug
Hasil: results/<name>/severity.csv dan severity.png
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

import config
from src.data_loader import load_dataset
from src.degradations import (change_brightness, change_contrast,
                              gaussian_blur_sigma, gaussian_noise,
                              reduce_resolution)
from src.features import extract_features
from src.model import build_model
from src.training import build_train_features

def build_sweeps(W):
    """(label sumbu x, daftar level, fungsi(img, level, rng), apakah acak) per jenis gangguan.
    Level resolusi relatif terhadap sisi citra W (128 -> 128,112,96,80,64,48,32)."""
    res_levels = [W, W * 7 // 8, W * 3 // 4, W * 5 // 8, W // 2, W * 3 // 8, W // 4]
    return {
        "Gaussian noise": ("Sigma noise", [0, 1, 2, 3, 5, 8, 10, 15, 25],
                           lambda im, v, rng: gaussian_noise(im, v, rng) if v > 0 else im.copy(), True),
        "Gaussian blur": ("Sigma blur", [0, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0],
                          lambda im, v, rng: gaussian_blur_sigma(im, v), False),
        "Resolusi": ("Ukuran sisi (piksel)", res_levels,
                     lambda im, v, rng: reduce_resolution(im, int(v)) if v < W else im.copy(), False),
        "Brightness": ("Faktor kecerahan", [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5],
                       lambda im, v, rng: change_brightness(im, v), False),
        "Contrast": ("Faktor kontras", [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5],
                     lambda im, v, rng: change_contrast(im, v), False),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", nargs=2, type=int, default=list(config.LBP_GRID))
    ap.add_argument("--name", default="severity")
    ap.add_argument("--scales", nargs="+", default=None, help="contoh: 8,1 16,2 24,3")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--img-size", type=int, default=None, help="sisi citra (persegi); bawaan config.IMG_SIZE")
    ap.add_argument("--presmooth", type=float, default=0.0)
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--n-aug", type=int, default=2)
    args = ap.parse_args()
    grid = tuple(args.grid)
    scales = ([tuple(int(v) for v in x.split(",")) for x in args.scales]
              if args.scales else config.LBP_SCALES)
    out = config.OUTPUT_DIR / args.name
    out.mkdir(parents=True, exist_ok=True)

    img_size = (args.img_size, args.img_size) if args.img_size else config.IMG_SIZE
    SWEEPS = build_sweeps(img_size[0])
    X_tr, X_te, y_tr, y_te = load_dataset(args.dataset or config.DATASET_DIR,
                                          img_size, config.SEED)
    F_tr, y_fit = build_train_features(X_tr, y_tr, scales, grid, config.LBP_METHOD,
                                       args.presmooth, args.augment, args.n_aug, config.SEED)
    print("Data latih efektif:", len(y_fit), "| augment:", args.augment, "| presmooth:", args.presmooth)
    model = build_model(**config.SVM_DEFAULT).fit(F_tr, y_fit)

    rows = []
    for title, (xlabel, levels, fn, is_random) in SWEEPS.items():
        n_runs = config.N_NOISE_RUNS if is_random else 1
        for v in levels:
            accs, f1s = [], []
            for r in range(n_runs):
                rng = np.random.default_rng(config.SEED + r)
                feats = extract_features([fn(im, v, rng) for im in X_te],
                                         scales, grid, config.LBP_METHOD, args.presmooth)
                pred = model.predict(feats)
                accs.append(accuracy_score(y_te, pred))
                f1s.append(f1_score(y_te, pred, average="macro", zero_division=0))
            rows.append({"Gangguan": title, "Level": v,
                         "Accuracy": np.mean(accs), "Accuracy std": np.std(accs),
                         "F1-macro": np.mean(f1s), "N run": n_runs})
            print(f"{title:15s} level={v:<6} acc={np.mean(accs):.4f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "severity.csv", index=False)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (title, (xlabel, *_)) in zip(axes.ravel(), SWEEPS.items()):
        d = df[df["Gangguan"] == title]
        ax.errorbar(range(len(d)), d["Accuracy"], yerr=d["Accuracy std"], marker="o", capsize=3)
        ax.set_xticks(range(len(d)))
        ax.set_xticklabels(d["Level"], rotation=45)
        ax.set_ylim(0, 1)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Accuracy")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes.ravel()[-1].axis("off")
    plt.tight_layout()
    fig.savefig(out / "severity.png", dpi=150)
    print("Hasil disimpan di", out)


if __name__ == "__main__":
    main()
