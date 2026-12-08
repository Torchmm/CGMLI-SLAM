# Predictive Visual Tracking Implementation Plan

> Execute inline with superpowers:executing-plans. Preserve unrelated local work.

**Goal:** Verify good IMU predictions without RANSAC and recover from geometry
search failures caused by large prediction errors.

**Architecture:** Fixed-map frontend LM, isolated association proposals with an
explicit current-pose override, staged recovery, and a strict visual recovery
certificate checked again after joint optimization.

**Tech Stack:** Existing C++17/Eigen/PoseLib/OpenCV, MSVC and module regressions.

**Spec:** ../specs/2026-11-30-predictive-visual-tracking-design.md

## Constraints and review focus

* No changes to historical measurements, map coordinates, IMU factors or priors.
* Bootstrap/rotation-only/insufficient-rank geometry must not take the fast path.
* A broad recovery must retain descriptor uniqueness and physical stereo gates.
* Wrong/empty/NaN data must fail atomically; counts must never masquerade as bool.
* Post-solve acceptance must still agree with independently verified recovery.

## Tasks

- [x] Add failing solver regression for sampling-free prediction refinement;
      implement in AbsolutePoseSolver and verify convergence/rank/invalid input.
- [x] Add failing association regression for displaced predictions; implement
      wide/appearance recovery modes and a current-pose override; verify normal
      gates, unchanged estimator and stereo restrictions.
- [x] Integrate prediction refinement, fallback RANSAC, geometry recovery and
      corrected-pose rematching. Add frontend regressions for fast/recovery/fail.
- [x] Add YAML switches, post-solve certificate handling, path diagnostics and
      frontend documentation. Build and run relevant native regressions.
- [x] Run an isolated real parking01 VIO comparison, inspect trajectory and
      matching-path logs, then deploy the verified executable if it is not busy.

## Execution ledger

2026-11-30: Working tree contains extensive pre-existing changes. Work in place,
back up every touched file, do not reset or commit unrelated changes. User has
selected the implementation approach in the preceding discussion and requested
implementation; routine choices are handled within that authorization.

Red verification: original geometric solver still sampled21 times on an accurate
prediction; all three new module regressions failed on missing fast/recovery
behavior. Sampling-free solver probe is green (zero samples,5.0e-11m error).
Initial full module build required a single-node unsandboxed compiler launch
after sandbox MSBuild worker communication stalled; only task-owned workers
were stopped. No user SLAM process was stopped.

Independent review found two acceptance gaps: rotation-only fallback could
suppress mature-map recovery, and <10 pre-staged landmarks could skip recovery's
post-solve >=30-landmark requirement. Added distant-seed ablation and post-solve
negative regressions; recovery now runs before retaining nonmetric fallback,
and its surviving-support check is unconditional on pre-staged support.

Final validation: both Windows applications built after explicitly invalidating
the affected objects; do not edit source while MSBuild owns its tracking files.
All five new regressions pass, including 3m/0.3rad corrupt prediction, distant-seed
rotation hiding wrong translation, negative descriptors, no historical mutation,
and post-solve support/bias/certificate rejection. Full module suite:114/119 pass.
The five failures reproduce with the untouched November9 module executable;
the old executable also has an additional IMU cached-write failure now passing.
Static checks: frontend215/215, pose177/177, ORB192/192, pipeline1211/1211.

Isolated parking01 first60s, identical input/calibration/config except switches:
control399 vs enabled474 visual tracking updates;0 vs78 zero-sampling frames;
46194 vs36166 total actual RANSAC iterations; enabled12 wide-recovery frames.
Both complete without dropped inputs or a terminal fault. LIO20s smoke completes
with75 accepted states and59 lidar updates. Frozen historical LIO trajectory
hash remains unchanged. All private outputs are in
results/predictive_tracking_20261130; no user dataset was rewritten.

Truth overlap32.676–59.976s, yaw+translation fit without scale/tilt correction:
3D RMSE control108.324m vs enabled14.528m; Z RMSE4.549m vs0.109m.
The remaining horizontal error is unacceptable for accurate VIO. These tests
validate frontend recovery and bounded acceptance, not overall VIO accuracy
or the LIO tilt issue. No claim of either accuracy issue being fixed is made.

Deployment complete: no CGMLI-SLAM process was running. Copied the tested binary
to CGMLI-SLAM/x64/Release/CGMLI-SLAM.exe, verified SHA256
940d44d442ece37f86da568f3392004a2ac2a66c6eb310b48bebef40ff3e2795.
Original application remains backed up under results/predictive_tracking_20261130/before.
