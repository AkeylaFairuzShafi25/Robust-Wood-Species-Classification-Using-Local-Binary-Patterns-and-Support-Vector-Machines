"""Evaluasi robustness: jalankan model pada setiap kondisi kualitas citra."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)

from .degradations import CONDITIONS
from .features import extract_features


def calculate_metrics(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "F1-score": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def run_robustness(model, X_test, y_test, seed=42, n_noise_runs=5,
                   scales=((8, 1),), grid=(1, 1), method="uniform", conditions=None,
                   presmooth=0.0):
    """Return (summary_df, predictions).

    Kondisi deterministik dijalankan 1x. Kondisi acak (noise) diulang
    `n_noise_runs` kali dengan seed berbeda lalu dirata-rata (+ std).
    """
    conditions = conditions or CONDITIONS
    rows, predictions = [], {}

    for name, (fn, is_random) in conditions.items():
        n_runs = n_noise_runs if is_random else 1
        run_metrics = []
        for run in range(n_runs):
            rng = np.random.default_rng(seed + run)
            transformed = [fn(img, rng) for img in X_test]
            feats = extract_features(transformed, scales, grid, method, presmooth)
            y_pred = model.predict(feats)
            run_metrics.append(calculate_metrics(y_test, y_pred))
            if run == 0:
                predictions[name] = y_pred

        df = pd.DataFrame(run_metrics)
        row = {"Kondisi": name, "N run": n_runs}
        for col in df.columns:
            row[col] = df[col].mean()
            row[col + " std"] = df[col].std(ddof=0)
        rows.append(row)

    summary = pd.DataFrame(rows)
    base = summary.loc[summary["Kondisi"] == "Original", "Accuracy"].iloc[0]
    summary["Penurunan Accuracy"] = base - summary["Accuracy"]
    return summary, predictions


def plot_accuracy(summary, path=None):
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.bar(summary["Kondisi"], summary["Accuracy"], yerr=summary["Accuracy std"], capsize=3)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy pada Pengujian Robustness")
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=55, ha="right")
    plt.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def plot_drop(summary, path=None):
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.bar(summary["Kondisi"], summary["Penurunan Accuracy"])
    ax.axhline(0, linewidth=1)
    ax.set_ylabel("Penurunan Accuracy")
    ax.set_title("Penurunan Accuracy terhadap Citra Original")
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=55, ha="right")
    plt.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def plot_confusion(y_true, y_pred, labels, title, path=None):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(10, 8))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(
        ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
    ax.set_title(title)
    plt.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig
