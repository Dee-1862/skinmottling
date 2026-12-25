"""Optical-density ICA with deterministic component-sign normalization."""
from __future__ import annotations
import numpy as np
from sklearn.decomposition import FastICA
from methods.physics_unmix import optical_density


def separate(image: np.ndarray, reference: np.ndarray, *, seed: int = 20261225,
             max_iter: int = 1000, tol: float = 1e-4) -> tuple[np.ndarray, FastICA]:
    od = optical_density(image, reference)
    flat = od.reshape(-1, 3)
    if flat.shape[0] < 10:
        raise ValueError("ICA needs at least 10 pixels")
    model = FastICA(n_components=2, whiten="unit-variance", random_state=seed,
                    max_iter=max_iter, tol=tol)
    components = model.fit_transform(flat)
    # ICA signs are arbitrary. Normalize sign by correlation with OD channel 0;
    # this is deterministic but does not identify a component as blood/melanin.
    for j in range(components.shape[1]):
        if np.corrcoef(components[:, j], flat[:, 0])[0, 1] < 0:
            components[:, j] *= -1
    return components.reshape(*od.shape[:2], 2), model
