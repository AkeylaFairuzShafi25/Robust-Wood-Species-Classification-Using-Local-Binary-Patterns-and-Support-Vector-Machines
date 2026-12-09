"""Fungsi bersama: ekstraksi fitur LBP dan gangguan kualitas citra."""
import cv2
import numpy as np
from skimage.feature import local_binary_pattern

IMG_SIZE = 128
SCALES = [(8, 1), (16, 2), (24, 3)]   # 10 + 18 + 26 = 54 fitur


def preprocess(img):
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


def lbp_features(gray):
    feats = []
    for P, R in SCALES:
        lbp = local_binary_pattern(gray, P, R, method="uniform")
        h, _ = np.histogram(lbp, bins=P + 2, range=(0, P + 2), density=True)
        feats.append(h)
    return np.concatenate(feats)


def degrade(img, noise=0.0, blur=0.0, res=IMG_SIZE, bright=1.0, contr=1.0, rng=None):
    """Brightness dan contrast berupa faktor pengali (1.0 = asli)."""
    out = img.astype(np.float32)
    out = np.clip(out * bright, 0, 255)
    m = out.mean()
    out = np.clip(m + contr * (out - m), 0, 255).astype(np.uint8)
    if blur > 0:
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=blur)
    if res < IMG_SIZE:
        small = cv2.resize(out, (res, res), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    if noise > 0:
        rng = rng or np.random.default_rng()
        out = np.clip(out.astype(np.float32) + rng.normal(0, noise, out.shape), 0, 255).astype(np.uint8)
    return out
