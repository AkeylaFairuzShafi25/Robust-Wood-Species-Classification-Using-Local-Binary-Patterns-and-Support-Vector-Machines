"""Jalankan seluruh pipeline dari terminal (alternatif notebook).

Contoh:
    python run_experiment.py                       # baseline LBP global
    python run_experiment.py --grid 4 4            # LBP grid 4x4
    python run_experiment.py --scales 8,1 16,2     # multi-scale
    python run_experiment.py --tune                # tuning SVM dengan CV
    python run_experiment.py --img-size 200        # ukuran asli 200x200 tanpa resize
    python run_experiment.py --cv                  # tampilkan F1 validasi silang (data latih)
    python run_experiment.py --augment             # latih dengan augmentasi gangguan ringan
    python run_experiment.py --presmooth 1.0       # Gaussian blur sigma=1 sebelum LBP
    python run_experiment.py --name lbp_grid4x4    # nama eksperimen -> results/<name>/
"""
import argparse
import json

import config
from src.data_loader import class_order, load_dataset
from src.evaluate import plot_accuracy, plot_confusion, plot_drop, run_robustness
from src.model import build_model, tune_model
from src.training import build_train_features


def parse_scales(items):
    return [tuple(int(v) for v in s.split(",")) for s in items]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", nargs=2, type=int, default=list(config.LBP_GRID))
    ap.add_argument("--scales", nargs="+", default=None, help="contoh: 8,1 16,2")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--name", default="baseline")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--img-size", type=int, default=None, help="sisi citra (persegi); bawaan config.IMG_SIZE")
    ap.add_argument("--cv", action="store_true", help="cetak F1-macro validasi silang pada data latih")
    ap.add_argument("--presmooth", type=float, default=0.0, help="sigma blur sebelum LBP")
    ap.add_argument("--augment", action="store_true", help="latih dengan salinan citra terdegradasi")
    ap.add_argument("--n-aug", type=int, default=2, help="jumlah salinan augmentasi per citra")
    args = ap.parse_args()

    grid = tuple(args.grid)
    scales = parse_scales(args.scales) if args.scales else config.LBP_SCALES
    dataset_dir = args.dataset or config.DATASET_DIR
    out = config.OUTPUT_DIR / args.name
    out.mkdir(parents=True, exist_ok=True)

    img_size = (args.img_size, args.img_size) if args.img_size else config.IMG_SIZE
    X_tr, X_te, y_tr, y_te = load_dataset(dataset_dir, img_size, config.SEED)
    F_tr, y_tr = build_train_features(X_tr, y_tr, scales, grid, config.LBP_METHOD,
                                      args.presmooth, args.augment, args.n_aug, config.SEED)
    print("Data latih efektif:", len(y_tr), "| augment:", args.augment, "| presmooth:", args.presmooth)

    cv_f1 = None
    if args.cv:
        if args.augment:
            print("Catatan: --cv dilewati untuk --augment (salinan augmentasi bocor antar fold).")
        else:
            from sklearn.model_selection import StratifiedKFold, cross_val_score
            folds = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=config.SEED)
            sc = cross_val_score(build_model(**config.SVM_DEFAULT), F_tr, y_tr, cv=folds,
                                 scoring="f1_macro", n_jobs=-1)
            cv_f1 = (float(sc.mean()), float(sc.std()))
            print(f"F1-macro validasi silang (data latih, parameter bawaan): {sc.mean():.4f} ± {sc.std():.4f}")

    if args.tune:
        model, _ = tune_model(F_tr, y_tr, config.SVM_GRID, config.CV_FOLDS, config.SEED)
    else:
        model = build_model(**config.SVM_DEFAULT).fit(F_tr, y_tr)

    summary, preds = run_robustness(
        model, X_te, y_te, seed=config.SEED, n_noise_runs=config.N_NOISE_RUNS,
        scales=scales, grid=grid, method=config.LBP_METHOD,
        presmooth=args.presmooth)

    print(summary.round(4).to_string(index=False))
    orig = summary[summary["Kondisi"] == "Original"].iloc[0]
    if cv_f1:
        print(f"\nF1-macro: CV latih {cv_f1[0]:.4f} vs uji (Original) {orig['F1-score']:.4f}")
    info = {"args": vars(args), "img_size": list(img_size), "scales": [list(x) for x in scales],
            "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
            "cv_f1_macro": cv_f1, "test_accuracy": float(orig["Accuracy"]),
            "test_f1_macro": float(orig["F1-score"])}
    json.dump(info, open(out / "info.json", "w"), indent=2, default=str)
    summary.to_csv(out / "hasil_robustness.csv", index=False)
    plot_accuracy(summary, out / "accuracy.png")
    plot_drop(summary, out / "penurunan_accuracy.png")
    plot_confusion(y_te, preds["Original"], class_order(model.classes_),
                   "Confusion Matrix - Original", out / "cm_original.png")
    print("Hasil disimpan di", out)


if __name__ == "__main__":
    main()
