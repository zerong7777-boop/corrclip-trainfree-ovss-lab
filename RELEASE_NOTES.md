# Release Notes

## v0.1.0

First public release of `corrclip-trainfree-ovss-lab`.

### Included

- CorrCLIP VOC21 reproduction workspace
- train-free first module: `Focused Residual Self-Calibration`
- inference-enhanced configs including `p015`
- system-best route documentation for `CorrCLIP + EoMT + p015`
- qualitative, mechanism, and class-level visualization scripts
- representative report figures under `assets/figures/`

### Key Results

- official reproduced baseline: `mIoU 74.79`
- first module result: `mIoU 74.82`
- local best inference-enhanced result: `mIoU 74.92`
- system-best result: `mIoU 75.30`

### Scope of This Release

This release is intended as a cleaned public research workspace. It keeps the core code, configs, and visual evidence needed to understand and reproduce the main results, while excluding:

- private customer delivery packages
- internal handoff records
- large runtime caches
- local temporary artifacts

### Known Boundaries

- GPU is the recommended path for full evaluation.
- Windows CPU is supported as a feasibility path, not as the primary benchmark environment.
- Some upstream subdirectories remain under their own licenses. See `THIRD_PARTY_NOTICES.md`.
