"""Compute signal CNR summaries from explicitly defined signal/background masks."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def cnr(signal: np.ndarray, background: np.ndarray) -> float:
    a, b = np.asarray(signal, float), np.asarray(background, float)
    if a.size == 0 or b.size == 0 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Signal and background must be nonempty and finite")
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) if min(a.size, b.size) > 1 else 0.0
    if pooled == 0:
        return float("nan")
    return float(abs(a.mean() - b.mean()) / pooled)


def summarize(rows: list[dict]) -> pd.DataFrame:
    required = {"monk", "pipeline", "cnr"}
    frame = pd.DataFrame(rows)
    if not required <= set(frame.columns):
        raise ValueError(f"rows must include {sorted(required)}")
    return frame.groupby(["monk", "pipeline"], as_index=False)["cnr"].agg(["mean", "std", "count"]).reset_index()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input_csv", type=Path, help="Per-replicate rows: monk,pipeline,cnr")
    p.add_argument("--output", type=Path, default=Path("results/breakdown_summary.csv"))
    args = p.parse_args()
    frame = pd.read_csv(args.input_csv)
    summary = summarize(frame.to_dict("records"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
