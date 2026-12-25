"""Penyusunan data latih (opsional dengan augmentasi gangguan ringan)."""
import numpy as np

from .degradations import random_degradation
from .features import extract_features


def build_train_features(X_train, y_train, scales, grid, method,
                         presmooth=0.0, augment=False, n_aug=2, seed=42):
    """Return (fitur, label). Jika augment=True, tiap citra latih ditambah n_aug salinan
    yang diberi gangguan acak ringan (blur, noise, resolusi, brightness/contrast)."""
    images, labels = list(X_train), list(y_train)
    if augment:
        rng = np.random.default_rng(seed)
        for _ in range(n_aug):
            for img, y in zip(X_train, y_train):
                images.append(random_degradation(img, rng))
                labels.append(y)
    feats = extract_features(images, scales, grid, method, presmooth)
    return feats, np.array(labels)
