"""Bandingkan dua hasil run_severity.py (mis. tanpa vs dengan augmentasi).

Contoh:
    python bandingkan_severity.py severity_ms severity_ms_aug
Hasil: results/perbandingan_<a>_vs_<b>/ (grafik, tabel CSV, ringkasan di terminal)

Rentang augmentasi latih (harus sama dengan src/degradations.random_degradation):
    noise sigma 1-10 | blur sigma 0.3-1.5 | resolusi 50%-87,5% dari sisi citra | brightness & contrast 0.7-1.3
"""
import sys

import matplotlib.pyplot as plt
import pandas as pd

import config

RANGE = {  # jenis gangguan -> (min, max) rentang yang dilihat saat latihan augmentasi
    "Gaussian noise": (1, 10),
    "Gaussian blur": (0.3, 1.5),
    "Resolusi": (64, 112),
    "Brightness": (0.7, 1.3),
    "Contrast": (0.7, 1.3),
}
CLEAN = {"Gaussian noise": 0, "Gaussian blur": 0, "Resolusi": 128}


def zona(row):
    if row["Gangguan"] in CLEAN and row["Level"] == CLEAN[row["Gangguan"]]:
        return "bersih"
    lo, hi = RANGE[row["Gangguan"]]
    return "dalam rentang" if lo <= row["Level"] <= hi else "luar rentang"


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    a, b = sys.argv[1], sys.argv[2]
    da = pd.read_csv(config.OUTPUT_DIR / a / "severity.csv")
    W = int(da[da["Gangguan"] == "Resolusi"]["Level"].max())   # sisi citra (tanpa degradasi)
    RANGE["Resolusi"] = (W // 2, W * 7 // 8)
    CLEAN["Resolusi"] = W
    db = pd.read_csv(config.OUTPUT_DIR / b / "severity.csv")
    m = da.merge(db, on=["Gangguan", "Level"], suffixes=(f" [{a}]", f" [{b}]"))
    m["Zona"] = m.apply(zona, axis=1)
    m["Selisih (B-A)"] = m[f"Accuracy [{b}]"] - m[f"Accuracy [{a}]"]

    out = config.OUTPUT_DIR / f"perbandingan_{a}_vs_{b}"
    out.mkdir(parents=True, exist_ok=True)
    m.to_csv(out / "perbandingan.csv", index=False)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, g in zip(axes.ravel(), RANGE):
        d = m[m["Gangguan"] == g].sort_values("Level")
        ax.axvspan(*RANGE[g], alpha=0.12, label="rentang augmentasi")
        ax.plot(d["Level"], d[f"Accuracy [{a}]"], "o-", label=f"A: {a}")
        ax.plot(d["Level"], d[f"Accuracy [{b}]"], "s-", label=f"B: {b}")
        ax.set_ylim(0, 1.02)
        ax.set_title(g)
        ax.set_xlabel("Level gangguan")
        ax.set_ylabel("Accuracy")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    axes.ravel()[-1].axis("off")
    plt.tight_layout()
    fig.savefig(out / "perbandingan.png", dpi=150)

    print("\n== Rata-rata accuracy per zona ==")
    tab = m.groupby("Zona")[[f"Accuracy [{a}]", f"Accuracy [{b}]", "Selisih (B-A)"]].mean().round(4)
    print(tab.to_string())
    print("\n== Rata-rata per jenis gangguan, DALAM rentang augmentasi ==")
    inr = m[m["Zona"] == "dalam rentang"]
    print(inr.groupby("Gangguan")[[f"Accuracy [{a}]", f"Accuracy [{b}]"]].mean().round(4).to_string())
    print("\n== Rata-rata per jenis gangguan, LUAR rentang augmentasi ==")
    outr = m[m["Zona"] == "luar rentang"]
    print(outr.groupby("Gangguan")[[f"Accuracy [{a}]", f"Accuracy [{b}]"]].mean().round(4).to_string())
    print("\nTersimpan di", out)


if __name__ == "__main__":
    main()
