# Two-second stationary IMU startup implementation plan

> **For agentic workers:** Execute inline in the authorized current workspace. Use test-driven-development and verification-before-completion. Preserve unrelated dirty files; do not commit or delegate this small change.

**Goal:** Require at least 2 seconds of continuously acceptable IMU startup data, with local stationarity and consistency checks, and enough retained history to start successfully.

**Architecture:** Keep the existing IMU-only initializer and physical thresholds. Inspect overlapping 0.5-second windows at 0.25-second spacing, including both ends; require pairwise mean-acceleration differences <= 0.10 m/s² and mean-gyro differences <= 0.01 rad/s. Use one duration policy for interval extraction and pipeline retention, include the sample bracketing the requested start, and do not update output state on rejection.

**Tech stack:** C++17, Eigen, existing Ceres/IMU core, CMake/CTest, native MSBuild.

**Spec:** User's instruction in this conversation: default continuous 2-second stationarity, check subwindow consistency, synchronize the former 0.5-second extraction and 0.6-second retention.

## Constraints and review focus

- Keep gravity magnitude, noise, calibration, initial bias/velocity semantics, and the initialized estimator model unchanged.
- Preserve timestamp order/gap/nonfinite checks and failure atomicity.
- Reject a short quiet tail after motion, sparse/discontinuous sampling, and short motion bursts hidden by global covariance.
- Cover non-grid-aligned frame times so sample quantization cannot prevent startup forever.
- Test the real pipeline across repeated failed startup attempts, not just a manually retained IMU deque.
- Single-pose static IMU cannot distinguish every constant acceleration/rotation from bias; do not claim otherwise.

## Tasks

- [x] Add dedicated CTest cases for minimum duration, subwindow covariance and mean consistency, irregular timestamps, failure atomicity and rolling pipeline startup; run against the old core and record expected failures.
- [x] Update ImuStationarityOptions, ImuError::initPose, BodyImuFactor initialization/history policy, ThreadedSlam retention/logging, and existing native fixtures. Run new and existing suites.
- [x] Build CPU and native offline applications. Check raw Hilti/Quad IMU startup behavior with the production initializer, run a short real Hilti replay, inspect the patch, and record verification without claiming the Z drift is fixed.

## Execution record

Old implementation: five requirement groups failed and the gap-recovery control passed (`results/startup_two_seconds_20261125/red.log`). New implementation: six groups passed; all eleven CTest targets passed, including the existing native pipeline regressions. CPU and native Release applications built successfully. Native Hilti LIO initialized with 401 samples spanning 2.00003 seconds and emitted 80 states in the short replay. Quad's first ten seconds were rejected by the new consistency/motion checks; offline EOF reports no accepted states (exit 1, terminal_fault=0), as expected for this strict-start policy. Early replay setup attempts used obsolete prefix manifests and failed before initialization; isolated manifests were regenerated from checked, unmodified binary copies. Source/config snapshots and replay receipts are retained in the result folder.
