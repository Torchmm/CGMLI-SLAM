# Retained mature landmarks implementation plan

> Execute in the current session using executing-plans and test-driven-development. Preserve the user's existing uncommitted workspace; before/ hashes and file copies in results/retained_landmarks_20261203 define the review baseline.

**Goal:** Keep reliably observed mature landmarks geometrically available after their anchor leaves the chronological window, with joint pose/depth/history information and eventual cleanup.

**Architecture:** Keep the existing inverse-range chart. An outgoing anchor needed by a mature landmark with surviving active-window support becomes an optimized reference pose, rather than a frozen map pose or an approximate fixed-ray chart reset. Marginalize its speed/bias through the existing square-root service; keep its nonlinear visual measurements exactly once. When its mature points lose all active-window support, eliminate those ranges and any now-unused reference poses jointly. The chronological window remains the configured size; reference poses have separate metadata/snapshot accounting. No generic scalar chart swap or prior-coordinate approximation is claimed.

**Tech:** C++17, Eigen, Ceres, existing square-root marginalization and native MSBuild/module harness.

## Constraints and review focus

- Legacy backend option remains available for controlled comparisons; production VIO selects the retention policy. Pure LiDAR behavior is unaffected.
- Reference camera pose stays a variable in the joint graph. Preserve camera extrinsic/time-offset dependencies and prior cross terms.
- OLD and SECOND_NEW must preserve the same geometry. SECOND_NEW must not merge away IMU support while keeping the middle pose as a reference.
- Live observations remain live until actually consumed; never resubmit Absorbed measurements.
- Publish reference pose corrections to trajectory history without freezing them as retired non-keyframes. Keep active-state counts and current-state selection unchanged.
- Cleanup must remove stale geometry, reference payloads and prior keys coherently; failed transactions roll back reference metadata too.
- Prior-coupled landmarks must use the general optimizer path when the scalar independent-landmark path is invalid. Measure performance and reference counts on the real sequence.

## Task 1: Behavioral regression and retained-reference topology

- [x] Add an opt-in backend option with no behavior initially; add failing tests for OLD/SECOND_NEW mature retention, an outgoing observer whose anchor survives, a real speed-bias/range/pose coupled prior, and eventual reference cleanup.
- [x] Build and run the tests against old topology; expect an assertion that the mature point was lost.
- [x] Add reference-only frame metadata and saved marginalized speed/bias for historical reporting. Select mature support from valid participating observations in chronological frames. Keep needed poses/ranges; eliminate outgoing speed/bias and unsupported reference geometry with the normal square-root method.
- [x] Validate frame membership, factor lifetime and immutable anchor geometry. Run the new cases and full module suite; compare the known five baseline failures by name/reason.

## Task 2: Production integration and history corrections

- [x] Add optional YAML/parameter selection, enable current VIO config, publish reference states separately from active states, and incorporate their corrected poses into local/global history without premature relative-pose freezing.
- [x] Add integration/history regression checks. Keep reference poses out of the two-frame fast solve; retain all required historical variables in the full solve and prior.
- [x] Run the module suite and native Release build. Review the before/ diff, including metadata copying and reference release.

## Task 3: Real-data verification and review

- [x] Replay the same four-camera sequence with IMU-only ZUPT unchanged, isolated output/config/log paths. Compare mature matching, reference count, pose jitter and solve time against the previous IMU-only run. Report any remaining limitations.
- [x] Obtain the fresh read-only final review required by executing-plans; address important findings with a failing regression and rerun relevant/full checks.
- [x] Deploy only the verified native binary, guarded by its recorded baseline hash. Save verification/report artifacts; no commits/reset of the pre-existing dirty project.

## Execution ledger

- Design decision: retain the existing joint anchor chart as an optimized reference pose rather than pretend a scalar fixed-bearing swap is an exact coordinate transform. Cost: additional reference-pose variables and possible dense landmark-prior coupling, to be measured.
- Workspace decision: use isolated results/config/output/build artifacts and before/ snapshots; do not commit the user's pre-existing dirty source tree.

- Task 1/2 complete: OLD/SECOND_NEW retention, surviving-anchor depth, coupled prior, cleanup and real publication/history regressions pass. Source/header integration was done together so frame metadata and snapshots could not diverge.
- Final review: fresh read-only retained_landmark_final_review. Map receipt and permanent reference-SB pending defects reproduced RED (132 cases, 7 failures including original five), then fixed GREEN. Duplicate receipt accounting treated as part of the receipt audit contract and fixed with an exact count assertion.
- Performance ruling: real prefix exposed ~1.4 s large Jacobi SVD bottleneck. Preserve the SVD mathematics and cutoff, use divide-and-conquer for larger matrices with precise floating point. Added analytic 400D weak/null-space checks. Prefix time 61.47 s to 22.83 s; final full throughput remains 2.50 Hz and is disclosed.
- Final verification: 133 cases, 128 pass, original five baseline failures unchanged; six new cases pass. Full replay 1208 states, no drops/faults, max 50 references, cleanup exercised. Mixed static/association results recorded without a global-accuracy claim.
- Deployment complete: verified native SHA256 01e249684218b06c7d438b1c1f44f8e633a03a58a49bfc3442da7d6d33d466ef installed with a baseline-hash guard; previous executable retained in before/.
