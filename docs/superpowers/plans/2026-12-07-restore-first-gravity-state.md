# Restore first gravity-direction version

**Goal:** Restore the current engineering workspace to the2026-11-23 version immediately after the first persistent gravity-direction state was added, as explicitly requested by the user.

**Source of truth:** results/gravity_state_impl_20261123/before_hashes.json, before/, source_changes.json and changes.patch. Core reconstruction was already audited in memory.174 baseline paths verified;39 changed/added files match recorded post-change hashes. Three documentation/static-check files were not included in the original snapshot/patch; search later backups for exact hashes and record any non-core fallback transparently.

**Scope:** Preserve current code/config/project files and native/module executables with a manifest before changing anything. Build a staged target from the existing Git commit plus the historical snapshot/patch; quarantine later source/config additions so no post-target code participates. Keep datasets, results, logs, .git, credentials and external libraries unchanged. Current working tree is the explicitly requested integration target; use staging and backup under results rather than creating a separate Git branch/worktree. No git reset/clean/commit/push.

- [x] Reconstruct target and resolve the three non-core gaps where possible; verify target manifests.
- [x] Back up current source/config/project metadata and executable(s), record tracked/untracked changes.
- [x] Restore validated source/config/build files, quarantining later source/config files reversibly.
- [x] Build historical native Release and historical CMake tests using isolated output directories and the original validation settings.
- [x] Run historical tests and Quad-Easy LIO replay (ground truth evaluation only); verify source hashes and deploy rebuilt native EXE.
- [x] Record restored scope, remaining non-core limitations, and exact backup/recovery paths.

Ledger: This is restoration of known historical code, not a new algorithm implementation; verify hashes and existing historical tests rather than introduce new behavior. All moves must resolve inside the workspace and backup targets before mutation. Retain every backup and artifact.

Reconstruction:178 historical-hash paths verified,210 total target files; missing config README and frontend checker recovered by matching exact hashes in later backups. Pipeline checker unavailable by post-change hash; retain Git baseline version and document.32 auxiliary noncompiled files derive from Git HEAD.250 current files backed up and verified; later source/config additions quarantined, no source/config extras left active. Independent reviewer confirmed all compiled VS/CMake references have historical hash coverage and no Important/Critical finding.

Build environment: fresh CMake configure needed the existing LAPACK imported-target wrapper; initial CUDA compiler probe hit the known PDB manager mismatch, resolved with original `_CL_=/Z7` probe setting, no source edits. Native build succeeded using original validation targets and fresh outputs. Quad-Easy full replay1986 accepted states, zero fault/drop, numeric trajectory components exactly match the archived native_quad_final trajectory. Historical CMake test build pending. VS .user Release arguments adapted from removed post-target own-device YAML to restored Quad-Easy YAML/data, with original user settings backed up.

Completion: native build, fresh CMake build and all7 historical tests passed. Quad-Easy1986-state CSV is byte-identical to the2026-11-23 native_quad_final reference; max position/attitude/velocity/bias numeric differences0. Source target210 files and178 historical hashes verified;250 pre-restore backup hashes verified. Rebuilt native SHA256ef911335a7886eb188d48a5ee6b6531d4f7d7d138547f4b26d637e0ffecb4167 deployed atomically. The newer unrebuilt standalone module EXE was quarantined rather than left beside the restored app. No .git history/reset/commit, datasets, results or logs removed. Complete before_restore and quarantined_current retained; see RESTORATION.md and verification.json.
