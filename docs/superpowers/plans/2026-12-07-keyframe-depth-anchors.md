# Keyframe depth anchors implementation plan

**Goal:** Follow the requested VINS-Fusion policy: SECOND_NEW does not migrate mature depth anchors; mature visual points use keyframe anchors.

**Spec:** Explicit user instruction in this chat. All behavior choices needed are specified; proceed without a design permission round.

**Architecture:** Restrict frontend promotion to keyframe references, with the undecided current frame ineligible until motion-stage keyframe selection. Apply that decision before batch initialization. In VINS migration mode, reject depth initialization on a non-keyframe, migrate depths only on OLD, and select only surviving keyframes as replacement anchors. Seeds remain tracking metadata and may change raw references on redundant-frame removal. Existing unexpected outgoing mature depths on forced SECOND_NEW retire instead of migrating.

**Constraints:** Preserve dirty workspace/user edits/configuration; no commit/reset. Snapshot task files and deployed executable. Keep generic non-VINS backend behavior intact. Use current Release build setup and isolated replay outputs.

- [x] Snapshot; add/run RED tests for keyframe-only initialization, OLD skipping non-keyframe anchors, and SECOND_NEW not migrating depths.
- [x] Implement frontend/backend policy and document seed versus mature-point behavior.
- [x] Release module/native builds; matching/full regression comparison with five baseline failures; actual data replay.
- [x] Independent final review; verify source/config/binary hashes and deploy tested Release EXE.

Ledger: Applying brainstorming's fully specified task path, writing-plans, TDD and inline executing-plans. No additional user decisions required. Existing frontend has requireKeyframeAnchor=false, and OLD migration chooses the first surviving ray regardless of keyframe status; both must change for the user's premise to hold.

RED: new vinsKeyframeAnchorsAndSecondNew failed on the original implementation with `mature depth must reject a non-keyframe anchor` (red_test.log). Added facade regression for current-frame keyframe decision preceding depth initialization. Existing singular-geometry migration fixture now explicitly marks its camera epochs as keyframes to preserve its intended geometry test under the new invariant. Native/module Release builds and independent review in progress.

Review pass: independent reviewer identified setHealth directly clearing KF identity as an invariant bypass. New health regression failed as expected (red_health_test.log); setHealth now requests demotion through guarded setKeyframe, preserving mature reference classification independently of health. Seed-only invalid frames still demote. Initial facade test used an unsupported20-point density assumption for a small-overlap synthetic rig; narrowed it to the intended contract: real finite depths must exist and all must have KF anchors. Final module rebuild in progress; final native build will follow serially.

User's additional GitHub provenance check completed: main is a30cc4d (2026-11-12); default frontend KF gate=true, but legacy SECOND_NEW reset exists since initial738346d. Local OKVIS frontend replacement on2026-12-02 hardcoded gate=false;2026-12-03 VINS migration collection/call omitted OLD gating. Evidence saved in results/anchor_history_20261207/findings.md. These were local uncommitted changes, not later GitHub commits.

Final module GREEN:153 cases with exact five baseline failures; both new policy/facade cases pass, including health invalidation and seed-only demotion. Matching17/17 pass. First native prefix validation79 accepted/78 tracked, no drops/faults. Final native build serially follows module verification to avoid concurrent linker memory pressure.

Completion: final native/module builds exit0. Final prefix79 accepted/78 tracked. Full replay1208 accepted/1201 tracked, zero frontend association failures, backend rollbacks, terminal faults or queue drops; elapsed187.293s (not a clock-controlled speed comparison). All286 SECOND_NEW removals removed non-keyframes and had zero depth migrations.912 OLD events migrated64042 depths; all58 sampled migration events selected KF anchors. Source/config/binary hash checks passed; config unchanged. Atomically deployed Release SHA256a3fc140b32f65775d5155e2cbcdc8a7a11b657e7b6e5ef2b4bd6ec09219ead76. Backup, task diff, verification/deployment JSON and provenance report retained.
