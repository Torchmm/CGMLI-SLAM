# Static bootstrap map and plane validation implementation plan

**Goal:** Implement the user's request to seed LiDAR matching from a continuous half second after two-second IMU initialization of stationary full clouds and reference Voxel-SLAM's plane checks.

**Architecture:** Keep the existing hierarchical hash map and retired-state ownership. Bootstrap prepares retain all points and IMU stationarity evidence; retirement accumulates one continuous post-initialization static interval before fitting and exposing a map. Motion, missing coverage, inconsistent IMU means or changed calibration reset the interval. Plane classification combines minimum support, an absolute smallest-eigenvalue bound and shape checks; association also respects the observed plane footprint.

**Scope:** User explicitly requested modification of this current engineering workspace. Preserve all pre-existing changes; no worktree or commits. VIO startup and gravity modeling remain outside this change.

**Reference:** Local Voxel-SLAM `VoxelSLAM/src/voxel_map.hpp`: `recut` requires N>5; `plane_judge` checks lambda0<min_eigen_value and lambda0/lambda2<layer threshold (configuration inverted in voxelslam.cpp); `match` checks tangential squared distance<=9*lambda2 plus 3-sigma distance. Adapt alongside this project's existing lambda0/lambda1, 2-D support, curvature and NIS safeguards.

- [x] Add and run failing regression cases for broad nonplanar support, plane footprint, retaining all bootstrap points, and delayed continuous-static map publication.
- [x] Implement configurable plane checks in shared CPU/CUDA math and reader/YAML defaults. Preserve uncertainty propagation.
- [x] Implement full-cloud stationary bootstrap metadata, continuity/reset, common static placement and half-second map publication. Preserve retirement-only writes and normal tracking budgets.
- [x] Ensure full initial geometry reaches subdivided cells and GPU input/deskew supports clouds above the former 65536-point batch size.
- [x] Update legacy map fixtures, add interruption/duplicate/calibration/missing-IMU tests and verify CPU/CUDA agreement.
- [x] Build current native executable, run the complete test suite, then replay real Hilti data to verify duration, points, matching and trajectory outcomes.
- [x] Review diff against the task-start snapshots and document exact reference checks, final implementation behavior, validation and limitations.

Ruling (latest user steering): minimum/default LiDAR static accumulation is 0.5 s, starting after the unchanged 2 s IMU initialization. Do not reuse pre-initialization clouds. The earlier 1 s real replay failed to initialize because motion began after about 0.8 s; retain that result as evidence, not as the final replay.
