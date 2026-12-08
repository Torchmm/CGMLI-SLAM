# LIO marginalization numerics implementation plan

> Execute inline with superpowers:executing-plans. The user explicitly authorized this investigation and implementation sequence; preserve the existing dirty workspace and unrelated work.

**Goal:** Trace actual discarded LIO joint modes, implement a numerically consistent S2 marginalization path without lost frames, verify height/bias changes, then isolate fixed-map feedback.

**Architecture:** Capture actual robustified tangent Jacobians, residuals, block layouts and Schur spectra in an isolated diagnostic binary. Use those matrices and analytic information-preservation tests to choose a stable common coordinate/scaling/elimination/rank policy. Validate numerical equivalence and explicit gauge nullspaces before dataset comparisons. Hold initialization, noise, first-pose prior, map radius, matching budgets and solver iterations constant. Keep map controls separate from the numerical change.

**Tech stack:** C++17, Eigen/Ceres, native CUDA build, Python/NumPy/Matplotlib diagnostics; existing CPU/CUDA CTest targets.

**Specification:** User's current message explicitly approves the sequence from the preceding findings. No new UI, dataset calibration, output-frame rotation, arbitrary PSD damping or injected nullspace information.

## Tasks

- [x] Archive production source/configuration/executable hashes and backups; instrument isolated marginalizer copies to capture raw Jacobians, references, actual matrices and spectra, including rejected events. Run identical Hilti prefixes and reconstruct eliminated/retained subspaces offline.
- [x] Add meaningful failing regression tests for the real failure, joint tilt/S2/accelerometer-bias weak modes, translation of world origin, unit changes, exact null directions and genuine indefiniteness. Implement the smallest verified common numerical policy; test CPU/native CUDA and VIO compatibility.
- [x] Run matched, isolated full Hilti LIO controls with identical iteration/time-budget settings. Require no marginalization-induced dropped frames and compare the three surveyed control points, gravity history, bias history and retained spectra. Update production only after numerical validation, then build and run required tests.
- [x] Quantify fixed-map feedback separately using identical initial conditions and a narrowly defined map-commit control. Distinguish actual map-model changes from rigid output transformations and report residual limitations rather than calling sparse checks dense ground truth.

**Completion evidence:** `results/lio_numerics_20261125/verification.json`, `findings_zh.txt`, `evaluation.json`, and `review_receipt.txt`. Final CPU suite 11/11 passes; 12 prior regression cases pass including a review-discovered wholly unsupported separator. Final native LIO, VIO and insertion-only pause controls each retain 3039 states without dropped frames or indefinite warnings. Default Release was rebuilt and passed an 80-state smoke with the existing time budget. Fixed-map control preserves spatial pruning and freezes only new insertions in three anchor-time intervals. Numerical consistency is fixed, but most of the world-Z error remains; sparse GCP and map-control limitations are stated explicitly.

## Review focus

- Never silently clip material negative information or add damping to gauge directions.
- Preserve H/b (or their square-root equivalents), including weak gradients, in consistent state coordinates.
- Rank tests must not change under world translation or harmless variable rescaling.
- Captured matrices belong to the actual accepted/rejected solve lineage; diagnostic runs are labeled separately from user logs.
- Dataset height comparison uses lever-arm compensated GCPs, yaw and translation only; SE3/Up projections are diagnostics.
- No change to the established 2-second startup, map size/age policy or initial tilt prior to hide a marginalization failure.
