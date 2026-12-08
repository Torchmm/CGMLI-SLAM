# Extraction timing implementation plan

User selected finer timing, with no algorithm/configuration change. Work inline in the authorized dirty tree, preserve before snapshots and isolate build/log/output in results/extraction_timing_20261204; no reset/commit.

- [x] Add profiling-off/on output-equivalence regression, observe missing counters RED before implementation.
- [x] Split ExtractWall into setup/launch/camera0/join/detection-wall/debug; profile feature snapshot capture (resize+copy) and cache maintenance separately. Camera timers separate lock, gravity, extractor, publication, back-projection and validation. Add host CUDA copy/submit/waits using existing synchronization points only, and sampled CPU warp/support/bin timers. Keep legacy totals and label overlapping timers.
- [x] Build native/module Release, run full module suite (five baseline failures), replay same first10seconds, check clock invariants and nonzero sampled geometry/CUDA wait fields. Review instrumentation and deploy verified binary.

Detailed per-candidate clocks are enabled only on periodic logged frames (frame%30==0 or VLOG1); no new GPU barriers/events, no scheduling/feature budget changes. Nonperiodic logs mark detailed_timing=0. Tests compare identical keypoints/descriptors with profiling enabled/disabled. Before executable backed up.

Ledger: RED module built, detailedTimingPreservesExtraction failed exactly because warp/support counters remained zero; evidence red_test.log. Initial implementation complete, native/module Release builds in progress. Snapshot scope decision: captureFeatures remains unchanged, capture_ms groups its resize+copy work and cache_ms isolates historical bookkeeping; avoid unnecessary visualization API changes. A GUI run is needed to measure real snapshot costs; headless replay intentionally records debug_requested=0.

Completed: independent extraction_timing_review found no important defects. New test GREEN; full module141/5 original failures unchanged. Headless and normal GUI prefixes each79 accepted updates with no drops/faults, clocks validated in verification.json. GUI actual also debug_requested=0: current SlamViz output explicitly returns false from wantsFeatureDebug, so previous snapshot hypothesis is corrected, not forced on for measurement. GUI test window closed and process exited0. Native hash17ae9d0e981568a375afbd98de5e9134935a364a0dac6eb98ec3d5956d43017a deployed, backup and deployment.json retained. No algorithm/config changes. Detailed measured limitations in analysis.md.
