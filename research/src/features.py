"""Ekstraksi fitur Local Binary Pattern (LBP) berbentuk histogram.

Mendukung:
- histogram global (grid=(1,1))  -> baseline, sama seperti notebook awal
- histogram per sel grid         -> mempertahankan informasi spasial
- multi-scale (beberapa pasang P,R)
"""
import cv2
import numpy as np
from skimage.feature import local_binary_pattern


def _n_bins(P, method):
    return P + 2 if method == "uniform" else 2 ** P


def _hist(codes, n_bins):
    hist, _ = np.histogram(codes.ravel(), bins=np.arange(0, n_bins + 1))
    hist = hist.astype("float32")
    return hist / (hist.sum() + 1e-7)


def extract_lbp_feature(gray, scales=((8, 1),), grid=(1, 1), method="uniform", presmooth=0.0):
    """Hitung vektor fitur LBP dari satu citra grayscale uint8.

    presmooth: sigma Gaussian blur yang diterapkan SEBELUM LBP (0 = nonaktif).
    """
    if presmooth and presmooth > 0:
        gray = cv2.GaussianBlur(gray, (0, 0), sigmaX=presmooth)
    rows, cols = grid
    h, w = gray.shape
    parts = []
    for P, R in scales:
        codes = local_binary_pattern(gray, P=P, R=R, method=method)
        n_bins = _n_bins(P, method)
        for i in range(rows):
            for j in range(cols):
                cell = codes[i * h // rows:(i + 1) * h // rows,
                             j * w // cols:(j + 1) * w // cols]
                parts.append(_hist(cell, n_bins))
    return np.concatenate(parts)


def extract_features(images, scales=((8, 1),), grid=(1, 1), method="uniform", presmooth=0.0):
    return np.array([extract_lbp_feature(img, scales, grid, method, presmooth) for img in images])
