# OKVIS2-X prediction recovery implementation plan

**Goal:** Replace the current prediction-error recovery chain with the local OKVIS2-X match-to-map flow; retain PoseLib GP3P/P3P and project ORB descriptors.

**Spec:** User explicitly requests complete replacement after reviewing the comparison table. No additional design choice or approval is needed. Implement in the current dirty project without reverting unrelated work.

**Architecture:** A private frontend backend checkpoint performs mature-map matching, optional absolute RANSAC, newest-state-only optimization, four-pixel outlier removal, seed/motion/stereo matching and triangulation, then optional second absolute RANSAC/optimization. Commit the complete checkpoint once; do not marginalize or publish during frontend refinement. Historical values, gravity and calibration remain fixed during these local solves. Preserve the normal joint backend afterward.

## Global constraints

- Match radius 3+0.06f with IMU, 3+0.34f without IMU; RANSAC trigger 3+0.006f.
- First local solve: 2 iterations, +2 for large error, +4 for failed RANSAC; remove outliers and solve two more iterations. Second RANSAC on first failure or <=3 mature matches after initialization; +4 iterations if second RANSAC fails.
- Absolute RANSAC maximum 50 iterations, >=10 observations and >0.7 inlier ratio. Insufficient observations return failure, correcting the reference's bool conversion bug.
- No normal-tracking relative RANSAC, Wide/Appearance recovery, fixed IMU consistency rejection, or strong-recovery quota. Relative RANSAC is initialization-only.
- Keep strict IMU startup, existing global map/marginalization, calibration, dataset format and LIO processing intact.
- Retain project measurement ownership and prohibit reuse of absorbed observations.

## Review focus

- A good prediction skips sampling and refines newest pose/velocity/bias without publishing.
- A prediction outside the old consistency gate but inside the projection search recovers by absolute pose.
- Weak map support attempts seeds and absolute pose again without a normal relative fallback.
- Random descriptors / fewer than ten correspondences never falsely certify RANSAC success.
- Failure rolls back all frontend changes; historical states and frozen prior never change during local refinement.

## Tasks

- [x] Add behavioral regression for the new recovery path; run against old implementation and capture failure.
- [x] Add nonpublishing newest-state refinement API with frozen history/map/gravity/calibration, and staged association phases.
- [x] Replace frontend control flow, budgets, gates, reports and pipeline coupling; update affected tests/static contracts/documentation.
- [x] Build native and module binaries; run frontend/backend/pipeline regression and real scene prefix replay.
- [x] Review final task diff, correct defects, verify and deploy the built native binary.

## Rulings and progress

- Existing source contains extensive user changes; baseline copies and build logs live under results/okvis_recovery_20261202. No git reset, clean or automatic commit.
- Reference bugs (integer-to-bool return, division by zero in reprojection averaging) are not intended recovery behavior and will not be copied.
- Core tracking regressions: 27/27 passed after matching cached-index radius was aligned with the new per-camera search radius. Newest-state privacy regression passed separately.
- Independent review required by requesting-code-review identified timing metadata, temporal mature-point reattachment and border search parity issues. All fixed and independently reviewed; the dedicated border test passed after its observed red failure.
- Border regression failed before the fix and passed afterward. Full first validation replay produced 1208 states with zero backend drops; a separate ten-second replay exposed one existing Schur-PSD rejection. Both runs archived under before_initialization_rollback_fix.
- Final integration audit found rollback re-enabled startup fixation by clearing initialization. New regression failed before fix. Pipeline now checkpoints the pre-association frontend initialization flag together with the estimator and restores both on failure, covering rejected first initialization and drops after accepted initialization.
- Final validation: native/module builds succeeded; all 28 tracking cases and new private-refinement case passed. Complete module suite 115/120; the five failing names/reasons exactly match the existing 2026-11-30 run. Source/API checks 217/217, ORB checks 192/192, pipeline checks 1211/1211.
- Final binary replay: ten-second prefix 79 states; full four-camera sequence 1208 states, 4908 images, no frontend transaction failures, backend dropped frames, queue drops or terminal fault. Full replay elapsed 113.625 seconds. Production executable replaced atomically and hash-verified; see results/okvis_recovery_20261202/deployment.json.
- Follow-up outside this strategy replacement: existing marginalization numerical behavior is not repaired by this change. The earlier validation's single Schur-PSD rejection is retained in before_initialization_rollback_fix; successful final replays do not prove that condition is eliminated.
