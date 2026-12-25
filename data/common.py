"""Shared manifest validation and grouped split helpers."""
from __future__ import annotations
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def read_manifest(path: Path, *, required: tuple[str, ...] = ("image_path",)) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Create an access-audited CSV manifest first: {path}")
    frame = pd.read_csv(path)
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"Manifest missing required columns: {sorted(missing)}")
    return frame


def grouped_split(frame: pd.DataFrame, group_key: str, *, seed: int = 20261225,
                  test_size: float = 0.15) -> tuple[pd.Index, pd.Index]:
    if group_key not in frame or frame[group_key].isna().any():
        raise ValueError(f"A complete {group_key!r} is required for case-disjoint splits")
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_i, test_i = next(splitter.split(frame, groups=frame[group_key]))
    return frame.index[train_i], frame.index[test_i]
