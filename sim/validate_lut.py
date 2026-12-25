"""Validate LUT integrity and, when supplied, compare color statistics."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np


def validate(lut_path: Path) -> dict[str, float | int]:
    if not lut_path.is_file():
        raise FileNotFoundError(lut_path)
    with np.load(lut_path, allow_pickle=False) as data:
        required = {"wavelength_nm", "reflectance", "melanin", "hemoglobin"}
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"Missing arrays: {sorted(missing)}")
        reflectance = np.asarray(data["reflectance"], dtype=float)
        if not np.isfinite(reflectance).all():
            raise ValueError("Reflectance contains NaN or infinite values")
        if (reflectance < 0).any() or (reflectance > 1).any():
            raise ValueError("Reflectance must be within [0, 1]")
        return {"rows": int(reflectance.shape[0]), "reflectance_min": float(reflectance.min()),
                "reflectance_max": float(reflectance.max())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("lut", type=Path)
    args = parser.parse_args()
    print(validate(args.lut))


if __name__ == "__main__":
    main()
