"""Build a layered skin reflectance LUT.

The PyXOpto transport call is intentionally isolated here. PyXOpto versions
expose different model-building APIs, so this module refuses to fabricate a
Monte Carlo result when the dependency or a calibrated model configuration is
missing. Add the version-specific transport adapter here once pinned.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np


def build_lut(output: Path, *, seed: int = 20261225) -> None:
    try:
        import xopto  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "PyXOpto is not installed. Install and pin a supported release, "
            "then configure its layered skin model before building the LUT."
        ) from exc
    raise NotImplementedError(
        "The PyXOpto API/model parameters have not yet been pinned. Do not "
        "substitute an analytic LUT and label it Monte Carlo."
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/cache/reflectance_lut.npz"))
    parser.add_argument("--seed", type=int, default=20261225)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    build_lut(args.output, seed=args.seed)


if __name__ == "__main__":
    main()
