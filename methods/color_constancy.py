"""Shades-of-gray color constancy for RGB arrays."""
from __future__ import annotations
import numpy as np


def shades_of_gray(image: np.ndarray, *, power: float = 6.0, eps: float = 1e-8) -> np.ndarray:
    """Return illuminant-normalized float RGB image in [0, 1]."""
    x = np.asarray(image, dtype=np.float64)
    if x.ndim != 3 or x.shape[-1] != 3:
        raise ValueError("image must have shape (height, width, 3)")
    if not np.isfinite(x).all() or power <= 0:
        raise ValueError("image must be finite and power must be positive")
    if x.max(initial=0) > 1:
        x = x / 255.0
    x = np.clip(x, 0, 1)
    estimate = np.mean(np.maximum(x, eps) ** power, axis=(0, 1)) ** (1.0 / power)
    target = np.exp(np.mean(np.log(np.maximum(estimate, eps))))
    return np.clip(x * (target / np.maximum(estimate, eps)), 0, 1)
