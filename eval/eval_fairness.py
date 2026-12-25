"""Grouped bootstrap and counterfactual consistency utilities."""
from __future__ import annotations
import numpy as np
import pandas as pd


def counterfactual_consistency(predictions: np.ndarray, pair_ids: np.ndarray) -> float:
    pred, ids = np.asarray(predictions, float), np.asarray(pair_ids)
    if pred.shape[0] != ids.shape[0]:
        raise ValueError("predictions and pair_ids must have matching first dimension")
    frame = pd.DataFrame({"pair": ids, "pred": pred})
    counts = frame.groupby("pair").size()
    paired = frame[frame["pair"].isin(counts[counts == 2].index)]
    if paired.empty:
        raise ValueError("No exactly-two-member counterfactual pairs")
    return float(paired.groupby("pair")["pred"].agg(lambda x: abs(x.iloc[0] - x.iloc[1])).mean())


def cluster_bootstrap(values: pd.DataFrame, group: str, statistic, *, n_boot: int = 1000,
                      seed: int = 20261225) -> tuple[float, float, float]:
    if group not in values or values[group].isna().any():
        raise ValueError(f"Complete cluster key {group!r} required")
    groups = values[group].unique()
    if len(groups) < 2 or n_boot < 1:
        raise ValueError("Need at least two clusters and positive bootstrap count")
    rng = np.random.default_rng(seed)
    estimate = float(statistic(values))
    draws = []
    for _ in range(n_boot):
        sampled = rng.choice(groups, len(groups), replace=True)
        pieces = [values[values[group] == g].assign(_draw=i) for i, g in enumerate(sampled)]
        draws.append(float(statistic(pd.concat(pieces, ignore_index=True))))
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return estimate, float(lo), float(hi)
