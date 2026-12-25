"""E5 - Analisis per kelas: kelas mana yang paling cepat gagal, dan kelas mana yang
'menyerap' prediksi saat model runtuh.

Melatih dua model dengan konfigurasi sama: (A) hanya citra bersih, (B) dengan augmentasi,
lalu mengevaluasi keduanya pada beberapa kondisi gangguan.

Contoh:
    python analisis_kelas.py --scales 8,1 16,2 24,3
Hasil di results/analisis_kelas/:
    f1_per_kelas_bersih.csv   precision/recall/F1/jumlah uji per kelas (model A dan B, citra bersih)
    recall_per_kelas.csv      recall per kelas per kondisi (kedua model)
    kelas_penyerap.csv        kelas yang paling sering diprediksi pada tiap kondisi
    heatmap_recall.png        recall per kelas x kondisi (A vs B)
"""
import argparse
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, recall_score

import config
from src.data_loader import class_order, load_dataset
from src.degradations import CONDITIONS
from src.evaluate import run_robustness
from src.model import build_model
from src.training import build_train_features

KONDISI = ["Original", "Brightness -30%", "Contrast -30%", "Gaussian Blur 3x3",
           "Gaussian Noise 10", "Resolution 64x64"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", nargs=2, type=int, default=list(config.LBP_GRID))
    ap.add_argument("--scales", nargs="+", default=None, help="contoh: 8,1 16,2 24,3")
    ap.add_argument("--img-size", type=int, default=None)
    ap.add_argument("--n-aug", type=int, default=2)
    ap.add_argument("--dataset", default=None)
    args = ap.parse_args()
    grid = tuple(args.grid)
    scales = ([tuple(int(v) for v in x.split(",")) for x in args.scales]
              if args.scales else config.LBP_SCALES)
    img_size = (args.img_size, args.img_size) if args.img_size else config.IMG_SIZE
    out = config.OUTPUT_DIR / "analisis_kelas"
    out.mkdir(parents=True, exist_ok=True)

    X_tr, X_te, y_tr, y_te = load_dataset(args.dataset or config.DATASET_DIR, img_size, config.SEED)
    classes = class_order(set(y_tr))
    subset = {k: CONDITIONS[k] for k in KONDISI}

    results, rows_f1, rows_rec, rows_abs = {}, [], [], []
    for nama, aug in (("A: bersih", False), ("B: augmentasi", True)):
        print("Melatih model", nama, "...", flush=True)
        F, y = build_train_features(X_tr, y_tr, scales, grid, config.LBP_METHOD,
                                    0.0, aug, args.n_aug, config.SEED)
        model = build_model(**config.SVM_DEFAULT).fit(F, y)
        _, preds = run_robustness(model, X_te, y_te, seed=config.SEED, n_noise_runs=1,
                                  scales=scales, grid=grid, method=config.LBP_METHOD,
                                  conditions=subset)
        results[nama] = preds
        rep = classification_report(y_te, preds["Original"], labels=classes,
                                    output_dict=True, zero_division=0)
        for c in classes:
            rows_f1.append({"model": nama, "kelas": c, "precision": rep[c]["precision"],
                            "recall": rep[c]["recall"], "f1": rep[c]["f1-score"],
                            "n_uji": int(rep[c]["support"])})
        for kond, pred in preds.items():
            rec = recall_score(y_te, pred, labels=classes, average=None, zero_division=0)
            for c, r in zip(classes, rec):
                rows_rec.append({"model": nama, "kondisi": kond, "kelas": c, "recall": r})
            top, n = Counter(pred).most_common(1)[0]
            rows_abs.append({"model": nama, "kondisi": kond, "kelas_terbanyak_diprediksi": top,
                             "persen_prediksi": round(n / len(pred) * 100, 1),
                             "jumlah_kelas_berbeda_diprediksi": len(set(pred))})

    f1 = pd.DataFrame(rows_f1)
    rec = pd.DataFrame(rows_rec)
    absb = pd.DataFrame(rows_abs)
    f1.to_csv(out / "f1_per_kelas_bersih.csv", index=False)
    rec.to_csv(out / "recall_per_kelas.csv", index=False)
    absb.to_csv(out / "kelas_penyerap.csv", index=False)

    print("\n== F1 per kelas pada citra bersih ==")
    pv = f1.pivot(index="kelas", columns="model", values="f1").reindex(classes).round(3)
    pv["n_uji"] = f1[f1["model"] == "A: bersih"].set_index("kelas")["n_uji"]
    print(pv.to_string())

    print("\n== Kelas yang paling sering diprediksi per kondisi ==")
    print(absb.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    for ax, nama in zip(axes, results):
        m = rec[rec["model"] == nama].pivot(index="kelas", columns="kondisi", values="recall")
        m = m.reindex(index=classes, columns=KONDISI)
        im = ax.imshow(m.values, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(KONDISI)))
        ax.set_xticklabels(KONDISI, rotation=40, ha="right")
        ax.set_yticks(range(len(classes)))
        ax.set_yticklabels(classes)
        ax.set_title(f"Recall per kelas - model {nama}")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="white" if v < 0.6 else "black", fontsize=7)
    axes[0].set_ylabel("Kelas")
    fig.colorbar(im, ax=axes, shrink=0.8, label="Recall")
    fig.savefig(out / "heatmap_recall.png", dpi=150, bbox_inches="tight")
    print("\nTersimpan di", out)


if __name__ == "__main__":
    main()