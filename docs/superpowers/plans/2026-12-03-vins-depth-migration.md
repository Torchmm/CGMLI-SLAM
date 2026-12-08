# VINS-style depth migration implementation plan

> Execute inline in the current authorized working tree. Preserve all existing uncommitted work; isolate before snapshots, binaries, logs and replay outputs in results/vins_migration_20261203. Do not commit/reset this tree.

**Goal:** Replace production VIO's retained historical anchor poses with VINS-Fusion-style marginalization followed by depth-value migration and surviving observation reconstruction.

**Design / user-approved scope:** The user explicitly selected VINS-Fusion's approximate depth migration, without exact transport of the old landmark joint probability model. OLD eliminates the outgoing pose, speed/bias and its anchored inverse ranges using the existing square-root service. Save accepted world geometry before elimination. Afterwards keep sufficiently supported track identities, select a surviving measured anchor, initialize a fresh inverse range, and rebuild surviving visual costs under fresh factor IDs. Reusing surviving observations after old-chart elimination is an explicit VINS-style approximation; do not label it lossless or claim independent evidence. Keep the project's spherical bearings, generalized camera rig, calibrated timing and range bounds. No retained reference poses in production VIO. SECOND_NEW regains native IMU merging and redundant observer removal. LIO behavior remains unchanged.

**Architecture:** Add an opt-in backend migration policy so existing strict/retained-reference tests remain useful. Production VIO enables migration by default, disables retained references, and exposes the selection in YAML. The old exact chart audit remains a legacy diagnostic and is not applied to migration. Migration is staged transactionally with graph/store/frame cleanup and fresh cost IDs; retirement receipts exclude successfully migrated identities. Incoming priors are never modified in place.

**Tech:** C++17, existing Eigen/Ceres square-root marginalizer, MSBuild native/module targets, existing four-camera replay.

## Tasks

- [x] 1. Add RED regressions for OLD migration of a mature point, state-only historical prior, repeated eviction without references, surviving-anchor observer eviction, time-offset/cross-camera geometry and unsupported-track cleanup. Record existing baseline failures.
- [x] 2. Implement capture/eliminate/migrate/rebuild and integrate parameters, promotion eligibility and logging. Preserve rollback and legacy modes. Run new regressions GREEN and full module suite.
- [x] 3. Build native Release; replay the same 1208-update dataset with unchanged IMU-only ZUPT. Compare full elapsed time, mature matches, static displacement and zero reference/prior-landmark counts. Review and deploy the verified executable with a baseline hash guard.

## Review focus

- Fresh inverse ranges must not be confused with old prior coordinates or stale factor IDs.
- Only observations of successfully migrated tracks may be reused; generic consumed-view protection remains in other modes.
- Time-bearing correction and wide-angle cameras cannot assume positive camera Z or pinhole Z-depth.
- One surviving ray, nonpositive/out-of-bounds range, unavailable geometry and external landmark constraints must not leave invalid mature points.
- Trajectory/map receipts must not retire a migrated track or retain an outgoing pose implicitly.

## Ledger

- Root cause established: retained references increased separator dimensions (median 76 to 220, maximum 112 to 715), disabled two-frame solve and expanded full-run time 206.866 to 484.083 seconds. User explicitly requests the approximate VINS policy instead.
- Workspace decision: current workspace is the user's authorized integration target and contains extensive prior work. Use per-file snapshots and isolated build/run artifacts; no branch/reset/commit.
- Task 1 complete: RED module built successfully. All four new migration cases failed on the intended assertions; the two existing marginalization failures remain priorCoupledRetirement/reanchorInformationAudit. Evidence: red_marginalization.log.
- Implementation choice: spherical cameras migrate range by projection onto a measured time-corrected unit ray, not pinhole Z-depth. Nonpositive/out-of-bounds ranges retire rather than introduce an arbitrary INIT_DEPTH; at least two surviving camera observations are required. Native SECOND_NEW retains its existing exact-Schur fallback for non-replayable/external constraints.
- Static backend check: 585/587, existing missing filter registration checks for RetainedLandmarks.cpp and SquareRootMarginalization.cpp; this task does not change the VS project/filter files. Runtime and numeric verification are still required.
- First GREEN verification: all four new cases passed; full module run 137 cases, original five failures unchanged. Native Release built successfully. No deployment yet.
- Fresh final review: vins_migration_review identified three important boundary defects (new promotion supported only by outgoing ray; singular rebuilt residual after projection; silently relaxing fixed/custom-bounded depth). All accepted as findings. Three new review cases reproduced the intended failures in review_red_marginalization.log before fixes.
- Review fix pass: validate/evaluate all rebuilt costs for each candidate before commitment and try another measured anchor; restore the frontend survivor-baseline/parallax check for fresh promotions and require two surviving views regardless of anchor ownership; retire explicitly fixed/custom-bound coordinates instead of giving them default freedom. Final module/native rebuild and replay pending.
- Final review fixes verified: all three review regression cases RED→GREEN; fresh full suite 140 cases, 135 pass and the original five failures with unchanged reasons. Final native/module builds both exit 0. Prefix replay: 79 updates, no terminal fault/drop, zero reference poses and zero landmark prior keys; truncated-prefix source has one uncovered boundary epoch, as before. Full replay started after builds finished so build CPU load does not contaminate its throughput measurement.
- Task 3 complete: full replay 1208 accepted / 1205 visual tracking updates, no drops/faults/uncovered epochs; 215.942 s / 5.594 Hz versus retained-reference 484.083 s / 2.495 Hz. All 1198 evictions have reference_poses=0 and prior_landmarks=0; median/max separator 76/130. Static 116.5–118 s net displacement 2.66 mm, but the 115–118 s transition still has 51.93 mm net displacement; no global accuracy or fully fixed drift claim. Detailed mixed matching/static comparisons and all baseline failures recorded in analysis.md/verification.json.
- Deployment complete: verified native SHA256 21ec9922626ffd3e69d320d83f31fc647c50dda67b6748a2163f98fc744d9467 installed at the existing Release path; previous 01e24968... executable backed up. deployment.json confirms source/config/runtime hashes and target replacement. No commits/reset or unrelated source changes.
