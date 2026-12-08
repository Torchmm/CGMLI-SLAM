# Predictive visual tracking and large-error recovery

The user selected the OKVIS2-X approach: skip RANSAC when an IMU prediction is
visually verified, retain robust estimation for inaccurate predictions, and
repair recovery when predicted geometry excludes the true correspondences.

## Approach

Keep the existing atomic frontend association boundary. Use the existing
fixed-map spherical pose LM for a short, sampling-free refinement of a healthy
IMU prediction. Require sufficient independent support, spatial coverage,
finite geometry, low residual and full pose rank; periodically run RANSAC.
Do not solve/marginalize/publish the backend graph inside the frontend.

On failure use normal RANSAC, wider guided matching, then bounded appearance
matching without temporal prediction geometry. Preserve descriptor ambiguity
checks and physical same-epoch stereo geometry. Validate broad recovery with
stronger independent-landmark, camera/coverage and residual support. Rematch
using a verified corrected pose before committing. Failed attempts cannot
mutate history, tracks or the backend. Retain the real IMU factors in the final
joint solve. A strong recovery certificate may replace the prediction-distance
gate only while the optimized pose remains close to that verified visual pose.

## Alternatives considered

* Only reduce RANSAC iterations: does not implement the requested fast path or
  recover correspondences excluded by a bad prediction.
* Optimize the live backend during association: breaks the current staging and
  rollback boundary and would require a much larger backend change.
* Selected: fixed-map frontend refinement plus staged geometric recovery.

Defaults and numeric gates are engineering choices to validate with synthetic
regressions and a short parking01 VIO replay. Expose fast-path/recovery switches
in YAML; retain backward-compatible defaults for omitted keys. Log the selected
path, attempted recovery stages, support and actual RANSAC work.
