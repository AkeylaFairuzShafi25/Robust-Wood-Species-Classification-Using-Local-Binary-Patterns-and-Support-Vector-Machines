"""Smoke test dengan dataset sintetis (tanpa perlu dataset asli).
Jalankan:  pytest -q   atau   python tests/test_pipeline.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_loader import load_dataset
from src.degradations import CONDITIONS
from src.evaluate import run_robustness
from src.features import extract_lbp_feature
from src.model import build_model


def _make_fake_dataset(root, n_per_class=12, size=200):
    rng = np.random.default_rng(0)
    for k, name in enumerate(["jati", "mahoni", "pinus"]):
        d = Path(root) / name
        d.mkdir(parents=True)
        for i in range(n_per_class):
            # tekstur garis dengan frekuensi berbeda per kelas
            x = np.arange(size)[None, :].repeat(size, 0)
            img = 127 + 60 * np.sin(x / (2 + 3 * k)) + rng.normal(0, 8, (size, size))
            cv2.imwrite(str(d / f"{i}.png"), np.clip(img, 0, 255).astype(np.uint8))


def test_feature_shapes():
    img = (np.random.default_rng(1).random((128, 128)) * 255).astype(np.uint8)
    assert extract_lbp_feature(img).shape == (10,)
    assert extract_lbp_feature(img, grid=(4, 4)).shape == (160,)
    assert extract_lbp_feature(img, scales=[(8, 1), (16, 2)]).shape == (10 + 18,)


def test_presmooth_and_augment():
    from src.degradations import random_degradation
    from src.training import build_train_features
    imgs = [(np.random.default_rng(i).random((128, 128)) * 255).astype(np.uint8) for i in range(5)]
    labels = ["a", "b", "a", "b", "a"]
    f0, y0 = build_train_features(imgs, labels, [(8, 1)], (1, 1), "uniform")
    f1, y1 = build_train_features(imgs, labels, [(8, 1)], (1, 1), "uniform", presmooth=1.0, augment=True, n_aug=2)
    assert f0.shape == (5, 10) and f1.shape == (15, 10) and len(y1) == 15
    out = random_degradation(imgs[0], np.random.default_rng(0))
    assert out.shape == imgs[0].shape and out.dtype == np.uint8
    big = (np.random.default_rng(9).random((200, 200)) * 255).astype(np.uint8)
    for seed in range(20):
        o = random_degradation(big, np.random.default_rng(seed))
        assert o.shape == (200, 200) and o.dtype == np.uint8


def test_degradations_keep_shape_and_dtype():
    img = (np.random.default_rng(2).random((128, 128)) * 255).astype(np.uint8)
    rng = np.random.default_rng(0)
    for name, (fn, _) in CONDITIONS.items():
        out = fn(img, rng)
        assert out.shape == img.shape and out.dtype == np.uint8, name


def test_noise_is_reproducible():
    img = np.full((64, 64), 100, np.uint8)
    fn = CONDITIONS["Gaussian Noise 25"][0]
    a = fn(img, np.random.default_rng(7))
    b = fn(img, np.random.default_rng(7))
    assert np.array_equal(a, b)


def test_zenodo_layout_and_case_insensitive():
    """Train/<kelas>/<foto>_<kelas>.jpg dan Test/<foto>_<kelas>.jpg (label dari nama berkas)."""
    import tempfile
    from src.data_loader import class_order, parse_filename
    assert parse_filename("1000_12.jpg") == (1000, "12")
    assert parse_filename("abc.jpg") == (None, None)
    assert class_order(["10", "2", "1", "12"]) == ["1", "2", "10", "12"]
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        for c in (1, 2, 3):
            d = Path(tmp) / "Train" / str(c)
            d.mkdir(parents=True)
            for i in range(6):
                cv2.imwrite(str(d / f"{i}_{c}.png"), (rng.random((60, 60)) * 255).astype(np.uint8))
        (Path(tmp) / "Test").mkdir()
        for c in (1, 2, 3):
            for i in range(10, 12):
                cv2.imwrite(str(Path(tmp) / "Test" / f"{i}_{c}.png"), (rng.random((60, 60)) * 255).astype(np.uint8))
        X_tr, X_te, y_tr, y_te = load_dataset(tmp, (128, 128))
        assert len(X_tr) == 18 and len(X_te) == 6
        assert sorted(set(y_te)) == ["1", "2", "3"] and sorted(set(y_tr)) == ["1", "2", "3"]


def test_end_to_end(tmp_path=None):
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        _make_fake_dataset(tmp)
        X_tr, X_te, y_tr, y_te = load_dataset(tmp, (128, 128), seed=42)
        from src.features import extract_features
        model = build_model().fit(extract_features(X_tr), y_tr)
        summary, _ = run_robustness(model, X_te, y_te, n_noise_runs=2)
        assert len(summary) == len(CONDITIONS)
        assert summary.loc[summary["Kondisi"] == "Original", "Penurunan Accuracy"].iloc[0] == 0


if __name__ == "__main__":
    test_feature_shapes(); test_presmooth_and_augment(); test_degradations_keep_shape_and_dtype()
    test_noise_is_reproducible(); test_zenodo_layout_and_case_insensitive(); test_end_to_end()
    print("Semua test lulus.")
