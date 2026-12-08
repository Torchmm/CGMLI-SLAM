# OKVIS-style pooled matching implementation plan

**Goal:** Pool seed references by landmark (at most three per target camera), reuse the same reference pool in mature/seed matching, exclude observed historical features from motion matching, and run simultaneous stereo only for keyframes.

**Architecture:** A private immutable reference pool retains descriptor rows and original keys, shared between the mature and seed proposals. Per-reference source-to-target transforms preserve the existing spherical gates in pooled CPU/CUDA matching, including mixed zero/nonzero baselines. Match results still pass identity-aware ratio/mutual tests and existing multi-view triangulation. A stereo enable flag follows the existing keyframe decision. Keep the legacy Phase::All diagnostic path compatible.

**Spec:** User explicitly selected these four changes after the source comparison; no further design approval needed. Reference selection for seeds uses camera orientation/proximity/recency (no invented seed depth); mature scoring stays unchanged. Per-target-camera limit follows OKVIS's pool organization.

**Constraints:** Preserve current dirty workspace and user's configuration. Snapshot changed sources/executable; isolate builds and outputs under results/okvis_matching_20261204. No commit/reset, no IMU/solver threshold changes, keep previous timing fields. No GPU synchronization added.

**Review focus:** Pooled references have different source poses/cameras; seed ratio neighbors must be distinct landmark IDs; failed triangulation must retain seed identity; non-keyframes must not create stereo tasks; stale reference pools must be rejected; CPU/CUDA pooled geometry must agree.

- [x] Add RED regressions for capped/shared seed pool, source-specific geometry CPU/CUDA parity, observed-source exclusion and keyframe-only stereo.
- [x] Implement shared pools, per-query geometry, motion exclusions and stereo trigger; document/log pool reuse and task counts.
- [x] Build module/native Release, run relevant and full regressions, replay actual prefix versus existing baseline and inspect track/phase metrics.
- [x] Independent review, resolve issues, deploy verified executable and report limitations.

Ledger: Applying writing-plans, TDD and inline executing-plans. Existing baseline:142 module cases, five pre-existing failures. Changes operate in existing authorized dirty tree with before snapshots; previous EXE88639afa... has timing instrumentation. History frame selection is not changed by this request.

Ledger: Initial matching suite12/12 passed, including source-specific CPU/CUDA geometry and pooled seed triangulation. Review identified stale source-signature and delayed stereo recovery issues. Added regressions; red_review_contract fails for missing sourceIdentities before implementing signature checks. Fixed seed train-index radius mismatch and enabled actual OKVIS option in regression. Bootstrap/insufficient-mature-support now explicitly selects a stereo keyframe, preserving keyframe-only scheduling while permitting recovery. Final module/native builds running.

Completed: final matching13/13 passed, full module146/5 baseline failures identical by name/reason. Final module/native Release builds succeeded. Same1200-point/camera prefix before/after replays each accepted79 updates with identical tracking paths(77prediction_refined,1map_refined,1startup degraded), no faults/drops. Sample median seed jobs160->4, overall jobs210->48; match58.6759->43.6898ms; full prefix20.3595->14.4062s. Mature phase now includes shared-pool construction(3.154->9.252ms), motion phase did not speed up in this single run(24.847->29.110ms), so no claim every phase improved. GPU frequency uncontrolled and only3periodic samples. Clock/count conservation, pool reuse and keyframe-only stereo checks passed. Independent reviewer rechecked both accepted issues as resolved. Verified/deployed SHA256d02555b2405ca691bb759c05117d3608f617929b7b663203854f5d674e408575; old EXE retained. Current YAML unchanged. No further required work.
