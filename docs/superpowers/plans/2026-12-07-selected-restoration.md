# Selected restoration implementation plan

> Execute in this session with executing-plans, preserving the user's current restored working copy through a verified backup. User explicitly selected the existing numbered design; no new approval gate is needed.

**Goal:** Restore exactly 02,06,09,11,10,08,12,13,15,17,18,25 from POST_BASELINE_CHANGES.md.

**Architecture:** Apply task-relative historical changes onto the restored Nov23 source, adapting dependencies explicitly. Keep the existing gravity model, initial reference weights and normal-equation marginalization. Do not restore pooled/shared/progressive matching, private frontend workspaces, online-gravity conditioning or retained joint anchor poses. Work in the requested project with a full source/config/build-metadata/binary backup because Git HEAD does not describe this historical dirty working copy.

**Tech stack:** C++17, Ceres, Eigen, CUDA, MSBuild/CMake, existing native and CPU regression tests.

**Spec:** results/restore_first_gravity_20261207/POST_BASELINE_CHANGES.md; user selected 12 numbered entries and reaffirmed 08.

## Constraints and review focus

- No reset/clean/commit; no data modification. Preserve historical baseline and pre-rollback snapshots.
- Fixed estimator-world output without adding item01's retired non-keyframe linkage.
- Two-second initialization must change both extraction interval and startup retention; no automatic moving fallback.
- IMU-only runtime ZUPT must carry accepted observation history, reject gaps/rotation, and remain configurable.
- Dynamic hash storage must preserve CPU/CUDA topology and not drop samples during growth.
- Bootstrap map starts after initialization, requires >=0.5s contiguous static scan coverage, resets on motion, uses complete point clouds.
- Mature depth initialization/migration uses keyframe anchors; SECOND_NEW does not migrate.
- Existing marginalization defects remain outside selected scope unless a specific required compatibility issue is demonstrated and explicitly documented.

## Tasks

- [x] Snapshot current source/config/project metadata and EXE; establish seven-test baseline and selected historical RED evidence.
- [x] Restore 08 and 10/11/12/13 with their initialization, cloud and CPU/CUDA regressions.
- [x] Implement 02 fixed-world output and 06 continuous depth-domain guard.
- [x] Restore configurable IMU-only runtime ZUPT (09), raw IMU retention and publication-safe evidence updates.
- [x] Restore OKVIS-style recovery (15), only required direct-refinement APIs, no later matching optimizations.
- [x] Restore VINS migration (17) adapted to current marginalization and keyframe-only policy (18); exclude retained reference state algorithm.
- [x] Restore 1–4-camera reader (25); do not add unselected dataset YAMLs wholesale.
- [x] Register tests/source files in CMake/VS; build native and CPU; run complete applicable regressions.
- [x] Replay static-start LIO and available four-camera VIO, check input loss, terminal faults, ZUPT, migration policies and output finite values. Strict Quad waiting is an expected initialization outcome, not a successful trajectory.
- [x] Review source diff against excluded items, rebuild/deploy verified EXE, write reproducible completion report.
