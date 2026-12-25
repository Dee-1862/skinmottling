"""Render counterfactual pairs from a validated reflectance LUT."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np


def render(lut_path: Path, output: Path, *, seed: int = 20261225) -> None:
    if not lut_path.is_file():
        raise FileNotFoundError(f"Validated LUT not found: {lut_path}")
    with np.load(lut_path, allow_pickle=False) as lut:
        required = {"wavelength_nm", "reflectance", "melanin", "hemoglobin"}
        missing = required - set(lut.files)
        if missing:
            raise ValueError(f"LUT is missing required arrays: {sorted(missing)}")
    raise NotImplementedError(
        "Rendering needs camera spectral sensitivities, validated illuminant "
        "spectra, and spatial blood-pattern parameters. Supply these as "
        "versioned configuration before generating images."
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lut", type=Path, default=Path("data/cache/reflectance_lut.npz"))
    parser.add_argument("--output", type=Path, default=Path("data/cache/synthetic"))
    parser.add_argument("--seed", type=int, default=20261225)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    render(args.lut, args.output, seed=args.seed)


if __name__ == "__main__":
    main()
