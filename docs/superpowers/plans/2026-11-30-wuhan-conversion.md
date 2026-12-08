# Wuhan parking01 data conversion

Goal: Convert the full parking01 MID360 and external ADIS16465 streams into the existing HILTBIN1 input, under H:/数据集/武汉大学/parking01/converted_mid360_adis16465. Originals and production algorithms remain untouched. This follows the user's established no-argument converter preference.

Design: Retain the original right-handed ADIS FRD frame. The estimator aligns measured specific force with world +Z; it does not require an FLU input. Use the official matrix (comments define LiDAR -> ADIS despite its T_lidar_imu key), projected to nearest SO(3) only if rounded entries require it. No measurement axis flips or noise filtering. Convert Livox custom points without geometry changes, use synchronized ROS header + offset_time, and write the last-point output header. Source Livox timebase differs by 37s; audit this for every scan instead of inheriting BotanicGarden timing rules. Select the full original bag, not the separately renamed 3min subset.

Ground truth: ADIS center/body FRD, source world NED. Recover GPS week from the insprobe message and check its UNIX timestamp against the documented SOW formula. Preserve source truth and output NED and ENU variants explicitly; ENU rotates the world only, not the body. Do not extrapolate truth into startup before its first sample.

Steps:
- [x] Add failing conversion-contract checks for unchanged IMU, Livox timing/geometry, ENU pose and SO(3).
- [x] Implement no-argument script with settings inside, indexed chunk selection, non-overwrite output, per-record audit and exact integer timestamps.
- [x] Execute full conversion in the user-authorized dataset directory; verify source counts and complete input coverage.
- [x] Validate all records with the native HiltiBinReader, plus independent ROS parser samples and startup statistics.
- [x] Deliver script, paired calibration/config and data paths, with any remaining startup limitation stated clearly.

Native reader validation is required; successful conversion alone is not a claim of successful SLAM. Static detection and SLAM code are not changed. Noise values in the new example config must be labeled as engineering defaults unless sourced; no parameter is silently tuned to make startup pass.

Observed: some source point offsets are not ordered (first example scan681, 55.189965ms followed by54.762300ms). Retain point order and independent per-point timestamps, using actual min/max for coverage, rather than reject this valid packet order. Added a failing then passing regression for this case. The original incomplete conversion remains marked incomplete until the final validated replacement is ready.

20s isolated smoke replay: production EXE SHA unchanged e73ccc9bc8cd868125447750010ef245a8e13ad4456e0ce91c5f13feb1df5a5c. Startup passes after ~12.6s because the actual sample-span duration previously fell below2s. Native FRD input initializes and maps correctly. Increase only the new config's point buffer from2million to4million to cover that wait; repeated smoke test has zero overflow, 59 LiDAR updates, 51 map commits, rank6/160 matches. No production detector changes.

Final: native reader and file hashes passed for11315 scans,226369 IMU samples,226299648 points,invalid0. Source counts match the original indexed bag, no nonfinite points removed, no LiDAR gaps over20ms.212828 GT poses; full NAV/CSV maximum attitude disagreement0.000090677deg, ENU quaternion world-transform roundtrip passed. Record237684 index rows. The 37s source timebase/header delta is within[36999999755,37000000245]ns over every scan. Source originals untouched; finished conversion receipt complete=true.
