"""Transformasi penurunan kualitas citra (diterapkan pada citra grayscale uint8
berukuran IMG_SIZE). Setiap kondisi adalah fungsi f(image, rng) -> image."""
import cv2
import numpy as np


def change_brightness(image, factor):
    return np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def change_contrast(image, factor):
    mean = image.mean()
    return np.clip((image.astype(np.float32) - mean) * factor + mean, 0, 255).astype(np.uint8)


def gaussian_blur(image, ksize):
    return cv2.GaussianBlur(image, (ksize, ksize), 0)


def gaussian_blur_sigma(image, sigma):
    """Blur dengan sigma kontinu (ukuran kernel dipilih otomatis). sigma=0 -> tanpa blur."""
    if sigma <= 0:
        return image.copy()
    return cv2.GaussianBlur(image, (0, 0), sigmaX=sigma)


def gaussian_noise(image, sigma, rng):
    noise = rng.normal(0, sigma, image.shape)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def reduce_resolution(image, new_size):
    h, w = image.shape[:2]
    small = cv2.resize(image, (new_size, new_size), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def random_degradation(image, rng):
    """Pilih SATU gangguan acak (untuk augmentasi data latih)."""
    kind = int(rng.integers(0, 4))
    if kind == 0:
        return gaussian_blur_sigma(image, rng.uniform(0.3, 1.5))
    if kind == 1:
        return gaussian_noise(image, rng.uniform(1, 10), rng)
    if kind == 2:   # sisi baru = 50%-87,5% ukuran citra (128 px -> 64..112)
        h = image.shape[0]
        return reduce_resolution(image, int(rng.integers(h // 2, h * 7 // 8 + 1)))
    return change_brightness(change_contrast(image, rng.uniform(0.7, 1.3)),
                             rng.uniform(0.7, 1.3))


# nama kondisi -> (fungsi, apakah_acak)
CONDITIONS = {
    "Original":           (lambda im, rng: im.copy(), False),
    "Brightness -30%":    (lambda im, rng: change_brightness(im, 0.7), False),
    "Brightness +30%":    (lambda im, rng: change_brightness(im, 1.3), False),
    "Contrast -30%":      (lambda im, rng: change_contrast(im, 0.7), False),
    "Contrast +30%":      (lambda im, rng: change_contrast(im, 1.3), False),
    "Gaussian Blur 3x3":  (lambda im, rng: gaussian_blur(im, 3), False),
    "Gaussian Blur 5x5":  (lambda im, rng: gaussian_blur(im, 5), False),
    "Gaussian Noise 10":  (lambda im, rng: gaussian_noise(im, 10, rng), True),
    "Gaussian Noise 25":  (lambda im, rng: gaussian_noise(im, 25, rng), True),
    "Gaussian Noise 50":  (lambda im, rng: gaussian_noise(im, 50, rng), True),
    "Resolution 64x64":   (lambda im, rng: reduce_resolution(im, 64), False),
    "Resolution 32x32":   (lambda im, rng: reduce_resolution(im, 32), False),
}
