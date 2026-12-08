# Runtime stationary detection and ZUPT implementation plan

**Goal:** Analyze the latest own-device VIO stop drift and add confirmed zero-world-velocity observations to the real backend.

**Spec:** User explicitly requests stationary detection and ZUPT. Latest run run_20261202_175007_43_0 estimates speed growing from approximately 0.33 to 0.72 m/s during 115-118 seconds. Raw IMU is quiet and independent multi-camera LK shows approximately 0.03-0.54 pixel motion over successive half-second intervals, confirming a stationary interval. Runtime ZUPT is currently absent.

**Architecture:** One-second rolling IMU statistics with consistent subwindows plus raw same-camera track displacement over the same interval. Visual history contains only accepted frames and no optimized geometry, velocity or pose. Add one whitened unary velocity factor on each confirmed current state; do not reject that observation merely because predicted velocity is wrong. Normal IMU factors and marginalization transmit its information to pose, biases and retained history. Keep initialization's separate two-second requirements unchanged.

## Requirements

- Default one-second runtime interval, IMU vector std limits 0.5 m/s^2 and 0.05 rad/s, corrected mean angular speed <=0.05 rad/s; retain the existing subwindow consistency checks.
- Default visual confirmation: >=30 common tracks, >=5 per supporting camera, >=80% moving no more than 2 pixels, at least two supported cameras if available (one for monocular).
- Visual reference age approximately one second; insufficient history/support, IMU gaps, rotation or movement reject the detection. Constant-velocity visual motion must not pass merely because IMU is steady.
- Default velocity sigma 0.03 m/s; whitened factor r=v/sigma, with no velocity-based pre-rejection.
- YAML group imu_parameters.zupt exposes enabled, duration/thresholds, visual confirmation and velocity sigma. IMU-only detection is an explicit opt-out of default visual confirmation; LIO without visual static evidence does not silently receive IMU-only ZUPT.
- Increase runtime IMU retention from 0.02 seconds to at least the detector interval plus sample-gap margin. Preserve strict two-second startup.
- Detector feature history commits only after backend acceptance and rolls back pending input with the frame. Preserve normal threading/single-writer ownership.

## Tasks

- [x] Freeze and analyze latest log/trajectory, independently verify quiet-image interval.
- [x] Add failing behavioral tests for stationary/moving/gapped/unsupported inputs and runtime IMU retention.
- [x] Implement detector, configuration, transactional submission and diagnostic logs.
- [x] Verify factor whitening/history transmission, all relevant regressions, actual-data enabled/disabled replay and stop drift.
- [x] Independent review, native/module build and hash-verified deployment. Record existing unrelated failures separately.

## Validation focus

Static detection must not use estimated speed as a prerequisite; it must remain able to correct a false speed. ZUPT must survive window eviction as history rather than being discarded by lightweight processing. Motion onset must disable new factors. Existing 5 module baseline failures remain a separate known issue.

Final evidence: `results/runtime_zupt_20261202/analysis.md` and `verification.json`.
Pipeline static checks 1218/1218; module regressions 123 with the same 5 pre-existing failures.
Same-binary full replay: 115-118s net displacement 1.4818m disabled vs 0.0576m enabled; estimated path lengths 1.5250m vs 0.8717m, so residual corrections/jumps remain. End speed 0.6869 vs 0.0375m/s. Enabled produced1208states/no backend drops; disabled reproduced existing frame90 Schur PSD rejection. Native executable deployed with SHA256 f8a8c3675e110f2df3c4329755f5f424293ae6e1ed6f87b80a3a3074b191af7c; baseline retained in task backup.
