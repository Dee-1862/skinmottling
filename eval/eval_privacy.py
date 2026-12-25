"""Tone-attribute probe metrics; these are leakage measures, not privacy guarantees."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.linear_model import LogisticRegression


def fit_linear_probe(train_x: np.ndarray, train_y: np.ndarray):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    return model.fit(train_x, train_y)


def score_probe(model, test_x: np.ndarray, test_y: np.ndarray) -> dict[str, float]:
    pred = model.predict(test_x)
    result = {"balanced_accuracy": float(balanced_accuracy_score(test_y, pred))}
    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(test_x)
        classes = model.classes_
        try:
            result["macro_auroc"] = float(roc_auc_score(test_y, probability, labels=classes,
                                                        multi_class="ovr", average="macro"))
        except ValueError:
            result["macro_auroc"] = float("nan")
    return result


def spatial_noise_features(image: np.ndarray) -> np.ndarray:
    """Per-image channel mean/std; a minimal diagnostic, not a full SNR estimate."""
    x = np.asarray(image, dtype=float)
    if x.ndim == 3:
        x = x[..., None]
    if x.ndim != 4:
        raise ValueError("Expected N x H x W or N x H x W x C")
    axes = (1, 2)
    return np.concatenate([x.mean(axis=axes), x.std(axis=axes)], axis=1)
