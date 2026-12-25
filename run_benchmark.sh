#!/usr/bin/env bash
set -euo pipefail

python -m sim.build_lut --output data/cache/reflectance_lut.npz
python -m sim.validate_lut data/cache/reflectance_lut.npz
python -m sim.render_mottling --lut data/cache/reflectance_lut.npz --output data/cache/synthetic

echo "Simulation adapters must be completed before real benchmark evaluation." >&2
