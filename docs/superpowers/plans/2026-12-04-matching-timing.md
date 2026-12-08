# Matching timing implementation plan

**Goal:** Measure the three VIO association passes separately and split CUDA host submission/wait from device upload, distance, ranking and download intervals.

**Architecture:** Keep the existing matching and synchronization order. Enable detailed CUDA events only for frame%30==0 or VLOG1. Record phase wall clocks before combining proposals; report per-job elapsed sums explicitly as overlapping work, not an additive wall-time budget. Reuse private workspace events and read them after the existing stream synchronization.

**Spec:** User request in this conversation: add three-pass wall clocks and CUDA submission/execution/download/host-wait diagnostics.

**Constraints:** Preserve dirty working tree; snapshot affected files and deployed executable. No matching policy/configuration/GPU power changes, no new GPU synchronization, no commit. Build and replay outputs isolated in results/matching_timing_20261204.

**Review focus:** Sampling off must reset counters; parallel workers must own event sets; failed/CPU fallback cannot masquerade as successful GPU samples; job sums overlap; CPU gaps and cache waits inside CUDA intervals must be labelled accurately.

- [x] Add output-equivalence and timing/reset regression; observe RED for missing interface/counters.
- [x] Add sampled workspace CUDA events, host timers, matcher forwarding and per-phase logging; document timing semantics.
- [x] Build native/module Release, run matching and module regressions, replay actual prefix, verify phase sums and GPU/host counters.
- [x] Review change, deploy verified executable, report observed split and limitations.

Ledger: User explicitly selected the concrete instrumentation described in preceding responses. Using writing-plans and inline execution; no additional design question required. Existing internal matching counters are job sums, not phase wall time. Preserve baseline five known module failures.

RED: red_build_contract.log fails for missing cudaTiming/detailedTiming interfaces. Initial red_build also caught and corrected a test namespace ambiguity before the contract RED. Implementation adds seven sampled CUDA markers per private workspace, no new synchronize; release cleanup is inside enclosing host wall timer. Independent matching_timing_review found no critical/important issues; early failure counters may be incomplete and are documented. Module build currently in Release LTCG; native build/runtime checks remain.

GREEN: matching suite 9/9 passed including detailedTimingPreservesMatching (off/on, four workers, CPU and empty reset). Full module 142 cases, five baseline failures with identical names/reasons, no new failures. Native Release build is linking. Corrected empty-input test to retain valid camera guidance; the prior failure was fixture validation, not matching/timing behavior.

Completed: native Release built; real own-four-camera prefix replay accepted79 updates/tracking78, no drops/faults; sampled frames30/60/90 passed wall/count/device/host invariants. Three phase walls for frame60:3.7736+28.2919+26.0194=58.0849ms. Verified/deployed SHA25688639afa8fd7b6694614a916e4c6c87ee186b2a112ae2a6bded9a9b463a04fb3; before EXE retained. Current user config changed during build (max_num_keypoints600->1200); task never edited it. Replay uses/preserves this current config, so do not interpret measurements as a retrospective split of previous91ms GUI median. Verification enforces unchanged sources/config since replay and records concurrent config change instead of overwriting it. All work complete; no changes to matching policy or synchronization.
