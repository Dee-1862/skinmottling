# Skin optics fairness and privacy benchmark

This repository follows the proposed `configs/`, `sim/`, `data/`, `methods/`,
and `eval/` layout. The manuscript draft is in `paper/manuscript.md`.

## Current state

This is an initial scaffold, not a completed benchmark. The image-processing
utilities and evaluation helpers have initial implementations. Simulation
rendering and adversarial training stop with explicit `NotImplementedError`s
until their scientific inputs and model protocol are specified. Dataset
loaders require an access-audited local manifest or archive; they do not assume
that a dataset is fully public or that its labels support mottling evaluation.

No images or dataset manifests are included. Put eligible source files under
`data/raw/` (ignored by Git), and keep a documented manifest with their actual
paths, labels, group identifiers, license/access basis, and retrieval status.
Do not add restricted images to version control.

## Environment

Create a Python environment and install the pinned dependencies from
`requirements.txt`. PyXOpto is intentionally not assigned an unverified version
or API in this scaffold. Pin the supported release after confirming the
layered-model interface and recording model parameters.

## Components

- `configs/benchmark.yaml`: seeds, groups, and provisional simulation settings.
- `sim/`: LUT integrity checks and guarded simulation entry points.
- `data/`: grouped split helper and source-specific access/manifest utilities.
- `methods/`: color constancy, fixed OD least-squares unmixing, ICA, and an
  adversarial-baseline specification.
- `eval/`: CNR, paired counterfactual, cluster bootstrap, and tone-probe helpers.
- `run_benchmark.sh`: intended orchestration entry point; it will stop until
  the PyXOpto model and renderer are implemented.

## Required before benchmark results

1. Pin PyXOpto and define tissue-layer parameters, absorption spectra,
   scattering, camera sensitivities, illuminant spectra, and a validated
   rendering path.
2. Define counterfactual blood patterns, signal/background masks, and the
   camera pipeline. Store every parameter in versioned configuration.
3. Audit actual dataset access, label semantics, group identifiers, and counts.
   Exclude sources that cannot support case-disjoint evaluation.
4. Freeze downstream tasks, splits, probe capacity, and uncertainty procedures
   before looking at test outcomes.

The current helper functions are not evidence of clinical validity or a formal
privacy guarantee. Treat all results as feasibility or representation analyses
unless an eligible clinical dataset and reference standard are established.
