"""Fixed optical-density unmixing with supplied, documented absorber vectors."""
from __future__ import annotations
import numpy as np


def optical_density(image: np.ndarray, reference: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = np.asarray(image, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    if x.ndim != 3 or x.shape[-1] != 3 or ref.shape != (3,):
        raise ValueError("image must be HxWx3 and reference must have shape (3,)")
    if x.max(initial=0) > 1 or ref.max(initial=0) > 1:
        x, ref = x / 255.0, ref / 255.0
    if (x < 0).any() or (ref <= 0).any() or not np.isfinite(x).all():
        raise ValueError("image/reference values must be finite and reference positive")
    return -np.log(np.clip(x, eps, 1) / np.clip(ref, eps, 1))


def unmix(image: np.ndarray, reference: np.ndarray, absorber_matrix: np.ndarray) -> np.ndarray:
    """Estimate absorber coefficients; matrix shape is (3 channels, n absorbers).

    Column scaling and spectral provenance are part of the model and must be
    recorded by the caller. The returned coefficients are not concentrations.
    """
    A = np.asarray(absorber_matrix, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] != 3 or not np.isfinite(A).all():
        raise ValueError("absorber_matrix must be finite with shape (3, n_absorbers)")
    od = optical_density(image, reference)
    coeff, *_ = np.linalg.lstsq(A, od.reshape(-1, 3).T, rcond=None)
    return coeff.T.reshape(*od.shape[:2], A.shape[1])
