"""Measure accepted window intervals in a single glog offline replay."""
import argparse
import collections
import json
import re
import statistics
from pathlib import Path


WINDOW = re.compile(r"I\d{4} (\d\d):(\d\d):(\d+\.\d+).*?\[Window\] frame=(\d+)\b")


def percentile(samples, fraction):
    index = fraction * (len(samples) - 1)
    lo = int(index)
    return samples[lo] + (index - lo) * (samples[min(lo + 1, len(samples) - 1)] - samples[lo])


def stage_peaks(path):
    """Read explicit durations even in old, second-resolution Windows logs."""
    fields = {
        "Input": ("image_read_ms", "image_wait_ms", "imu_read_ms", "lidar_read_ms",
                  "imu_wait_ms", "lidar_wait_ms", "prefetch_wait_ms", "submit_block_ms"),
        "Pipeline": ("wait_backend_ms", "stage_ms", "process_call_ms"),
        "ExtractWall": ("wall_ms",),
        "Frontend": ("match_ms", "pose_ms", "commit_ms"),
        "Solve": ("linear_solver_ms",),
        "Backend": ("step_ms", "map_commit_ms", "publish_output_ms"),
        "MapJoin": ("wait_ms",),
        "MapView": ("snapshot_ms",),
    }
    peaks = {}
    with path.open(encoding="utf-8", errors="replace") as log:
        for line in log:
            if "[Timing][" not in line:
                continue
            stage = line.split("[Timing][", 1)[1].split("]", 1)[0]
            if stage not in fields:
                continue
            values = dict(re.findall(r"(\w+)=([^\s;]+)", line))
            location = "epoch" if stage == "Input" else "frame"
            for key in fields[stage]:
                if key not in values:
                    continue
                duration = float(values[key])
                peak = peaks.setdefault(key, {"over_1s": 0})
                peak["over_1s"] += int(duration > 1000)
                if duration > peak.get("max_ms", -1):
                    peak["max_ms"] = duration
                    if location in values:
                        peak[location] = int(values[location])
    return peaks


def summarize(path, first_frame, target_hz):
    stamps = []
    measured = []
    motion = collections.Counter()
    summaries = {}
    motion_frames = set()
    motion_timing = collections.defaultdict(list)
    insertions = []
    gate_reuse = []
    host_steps = 0
    solver_samples = 0
    refit_ms, retry_ms, recovered_frames = [], [], set()
    retry = collections.Counter()
    refit_fallback = 0
    window_timing = collections.defaultdict(list)
    validation = collections.Counter()
    transactions = collections.Counter()
    selection = collections.Counter()
    landmark_counts = collections.defaultdict(lambda: collections.defaultdict(list))
    by_peak = collections.defaultdict(lambda: collections.defaultdict(list))
    edits = collections.defaultdict(list)
    overrun = {"adjacent_pairs": 0, "longest_run": 0}
    last_overrun = None
    run_length = 0
    previous_mode = None
    evictions = collections.defaultdict(lambda: collections.defaultdict(list))
    plane_totals = collections.Counter()
    pose_samples = []
    slowest_pose = {}
    joint_linearizations, joint_wait, periodic_copy = [], [], []
    joint_totals = collections.Counter()
    gradient_updates = refresh_rejected = 0
    draws = collections.Counter()
    incremental = collections.Counter()
    step_by_mode = collections.defaultdict(list)
    stages = collections.defaultdict(lambda: collections.defaultdict(list))
    match_samples, periodic_match = [], []
    association = collections.Counter()
    marginal = collections.defaultdict(list)
    reuse = collections.Counter()
    absolute_samples = []
    directional = []
    day = 0
    with path.open(encoding="utf-8", errors="replace") as log:
        for line in log:
            if "[Window] frame=" in line:
                match = WINDOW.search(line)
                if not match:
                    continue
                h, m, sec, frame = match.groups()
                frame = int(frame)
                if frame < first_frame:
                    continue
                time = day + int(h) * 3600 + int(m) * 60 + float(sec)
                if stamps and time < stamps[-1][1] - 43200:
                    day += 86400
                    time += 86400
                interval = re.search(r"\binterval_ms=([\d.+eE-]+)", line)
                if stamps and (frame <= stamps[-1][0] or (not interval and time < stamps[-1][1])):
                    raise ValueError("Nonmonotonic log. Supply a single continuous segment.")
                if stamps and interval:
                    measured.append(float(interval[1]))
                stamps.append((frame, time))
                predecessor = previous_mode if len(stamps) > 1 and stamps[-2][0] + 1 == frame else None
                previous_mode = None
                if " solve_mode=" in line:
                    fields = dict(re.findall(r"(\w+)=([^\s]+)", line))
                    mode = fields["solve_mode"]
                    previous_mode = mode
                    # Counts come from the free inverse-depth blocks of the
                    # actual solve. landmarks_before also contains tracking seeds.
                    for key in ("active_landmarks", "peak_landmarks", "residual_blocks"):
                        if key in fields:
                            landmark_counts[mode][key].append(int(fields[key]))
                    if all(key in fields for key in ("peak_landmarks", "step_ms", "solve_ms")):
                        start = int(fields["peak_landmarks"]) // 100 * 100
                        by_peak[mode][start].append((float(fields["step_ms"]), float(fields["solve_ms"])))
                    # Older logs have reanchored but lack split ownership or load counters.
                    if "reserved_rays" in fields and "cpu_limit" in fields:
                        selection["windows"] += 1
                        for key in ("reanchored", "reserved_rays", "pruned_rays"):
                            selection[key] += int(fields.get(key, 0))
                        for key, counter in (("reserved_rays", "reanchor_windows"), ("pruned_rays", "screened_windows"),
                                             ("prior_landmarks", "prior_depth_windows"), ("cpu_limit", "pressure_windows"),
                                             ("host_match", "host_match_windows")):
                            selection[counter] += int(fields.get(key, 0)) > 0
                    if "journal" in fields:
                        recorded = fields["journal"] == "1"
                        transactions["journal" if recorded else "copy"] += 1
                        transactions["delta"] += int(fields.get("eviction_delta", 0))
                        if "recycled" in fields:
                            transactions["recycled"] += int(fields["recycled"])
                        if "eviction_audit" in fields:
                            transactions["audit"] += int(fields["eviction_audit"])
                        if recorded:
                            for key in ("checked_tracks", "journal_factors", "journal_views"):
                                if key in fields:
                                    edits[key].append(int(fields[key]))
                    if "incremental_validation" in fields:
                        validation["incremental" if fields["incremental_validation"] == "1" else "full"] += 1
                    if predecessor:
                        for key in ("backend_wait", "processing"):
                            if key + "_ms" in fields:
                                value = float(fields[key + "_ms"])
                                window_timing[f"after_{predecessor}_{key}"].append(value)
                                window_timing[f"{predecessor}_to_{mode}_{key}"].append(value)
                    if mode == "motion":
                        motion_frames.add(frame)
                    for suffix in ("step", "solve", "marginalize", "marginalize_validate",
                                   "marginalize_schur", "window_checkpoint", "input_validation",
                                   "stage", "backend_wait", "candidate", "processing"):
                        if suffix + "_ms" in fields:
                            window_timing[f"{mode}_{suffix}"].append(float(fields[suffix + "_ms"]))
                    if "marginalize_ms" in fields and float(fields.get("step_ms", 0)) > 0:
                        # Keep the numerator and denominator paired within each window.
                        sample = (float(fields["marginalize_ms"]), float(fields["step_ms"]))
                        evictions[mode]["all"].append(sample)
                        if fields.get("policy") in ("MARGIN_OLD", "MARGIN_SECOND_NEW"):
                            evictions[mode][fields["policy"]].append(sample)
                    if "processing_ms" in fields:
                        duration = float(fields["processing_ms"])
                        window_timing["all_processing"].append(duration)
                        if duration > 1000 / target_hz:
                            if last_overrun == frame - 1:
                                run_length += 1
                                overrun["adjacent_pairs"] += 1
                            else:
                                run_length = 1
                            last_overrun = frame
                            if run_length > overrun["longest_run"]:
                                overrun.update(longest_run=run_length, first_frame=frame-run_length+1,
                                               last_frame=frame)
                    if "step_ms" in fields and "solve_ms" in fields:
                        window_timing[f"{mode}_non_solve"].append(float(fields["step_ms"]) - float(fields["solve_ms"]))
            elif "[VisualRetry]" in line:
                fields = dict(re.findall(r"(\w+)=([^\s]+)", line))
                if int(fields.get("frame", -1)) < first_frame:
                    continue
                if "preflight" in fields:
                    retry["preflight" if fields["preflight"] == "1" else "after_full"] += 1
                    retry["without_vision"] += int(fields.get("without_vision", 0))
                if "accepted" in fields:
                    retry["accepted" if fields["accepted"] == "1" else "rejected"] += 1
                    retry_ms.append(float(fields["elapsed_ms"]))
                    if fields["accepted"] == "1":
                        recovered_frames.add(int(fields["frame"]))
            elif "[MotionUpdate]" in line:
                accepted = "accepted=1" in line
                motion["accepted" if accepted else "fallback"] += 1
                match = re.search(r"\bframe=(\d+)", line)
                if accepted and match:
                    motion_frames.add(int(match[1]))
                if match and int(match[1]) >= first_frame:
                    fields = dict(re.findall(r"(\w+)=([^\s]+)", line))
                    outcome = "accepted" if accepted else "fallback"
                    for source, suffix in (("elapsed_ms", "step"), ("solve_ms", "solve")):
                        if source in fields:
                            motion_timing[f"{outcome}_{suffix}"].append(float(fields[source]))
            elif "[LiDAR][MapCommit]" in line:
                fields = dict(re.findall(r"(\w+)=([^\s]+)", line))
                if (int(fields.get("anchor", -1)) >= first_frame and fields.get("bootstrap") == "0"
                        and "insert_ms" in fields):
                    insertions.append(float(fields["insert_ms"]))
            elif "[IncrementalMotion]" in line:
                fields = dict(re.findall(r"(\w+)=([^\s]+)", line))
                if int(fields.get("frame", -1)) < first_frame:
                    continue
                if fields.get("accepted") != "1":
                    incremental["fallback"] += 1
                    continue
                incremental["accepted"] += 1
                for key in ("cached_visual", "cached_imu", "cached_lidar", "factorizations", "backsolves"):
                    incremental[key] += int(fields.get(key, 0))
                incremental["reused_solves"] += max(0, int(fields.get("backsolves", 0))
                                                     - int(fields.get("factorizations", 0)))
            elif "[Timing][Backend]" in line:
                fields = dict(re.findall(r"(\w+)=([^\s]+)", line))
                if int(fields.get("frame", -1)) < first_frame or float(fields.get("marginalize_ms", 0)) <= 0:
                    continue
                for key in ("marginalize_ms", "marginalize_linearize_ms", "marginalize_schur_ms", "step_ms"):
                    if key in fields:
                        marginal[key].append(float(fields[key]))
                if "step_ms" in fields and "solve_mode" in fields:
                    step_by_mode[fields["solve_mode"]].append(float(fields["step_ms"]))
                    for key in ("gate_ms", "gate_setup_ms", "window_checkpoint_ms", "input_validation_ms",
                                "build_ms", "ceres_ms", "marginalize_copy_ms", "marginalize_validate_ms",
                                "marginalize_ms", "snapshot_ms", "publish_ms"):
                        if key in fields:
                            stages[fields["solve_mode"]][key].append(float(fields[key]))
                if "marginalize_reused_cols" in fields:
                    columns = int(fields["marginalize_reused_cols"])
                    reuse["instrumented"] += 1
                    reuse["reused_priors"] += int(columns > 0)
                    reuse["reused_columns"] += columns
                    reuse["triangular"] += int(fields.get("marginalize_sqrt_schur", 0))
            elif "[Timing][FrontendCommit]" in line:
                fields = dict(re.findall(r"(\w+)=([^\s]+)", line))
                frame = int(fields.get("frame", -1))
                if frame >= first_frame and frame % 30 == 0 and "copy_ms" in fields:
                    periodic_copy.append(float(fields["copy_ms"]))
            elif "[Timing][Frontend]" in line or "[Timing][Pose]" in line:
                fields = dict(re.findall(r"(\w+)=([^\s]+)", line))
                if int(fields.get("frame", -1)) < first_frame:
                    continue
                if "match_ms" in fields:
                    cost = float(fields["match_ms"])
                    match_samples.append(cost)
                    if int(fields["frame"]) % 30 == 0:
                        periodic_match.append(cost)
                    for key in ("adaptive_rounds", "saved_history_jobs"):
                        if key in fields:
                            association[key] += int(fields[key])
                if "pose_ms" in fields:
                    pose_samples.append(float(fields["pose_ms"]))
                    if pose_samples[-1] > slowest_pose.get("pose_ms", -1):
                        slowest_pose = {"frame": int(fields["frame"])}
                        for key in ("pose_ms", "absolute_ms", "reference_ms", "rotation_ms", "generalized_ms",
                                    "pose_other_ms", "pose_span_ms", "span_thread_cpu_ms", "retry_prepare_ms",
                                    "references", "reference_timeouts", "relative_calls", "pose_fallback"):
                            if key in fields:
                                slowest_pose[key] = float(fields[key])
                    for key in ("gyro_draws", "six_point_draws"):
                        if key in fields:
                            draws[key] += int(fields[key])
                elif fields.get("kind") == "absolute" and "verified_prediction" in fields:
                    absolute_samples.append(int(fields["verified_prediction"]))
            elif "[LiDAR][Directional]" in line:
                fields = dict(re.findall(r"(\w+)=([^\s]+)", line))
                if int(fields.get("anchor", -1)) >= first_frame and "vision_confidence" in fields:
                    directional.append(float(fields["vision_confidence"]))
            elif "[VisualGate]" in line or "[OnlineSchur]" in line:
                fields = dict(re.findall(r"(\w+)=([^\s]+)", line))
                if int(fields.get("frame", -1)) < first_frame:
                    continue
                if "[VisualGate]" in line:
                    gate_reuse.append((int(fields["frame"]), int(fields["reused"])))
                    for key in ("fixed_lidar", "fixed_imu"):
                        if key in fields:
                            incremental[key] += int(fields[key])
                elif int(fields.get("pass", 0)) > 0:
                    if fields.get("accepted") == "1":
                        refit_ms.append(float(fields["attempt_ms"]))
                    else:
                        refit_fallback += 1
                elif fields.get("accepted") == "1" and "host_cholesky" in fields:
                    solver_samples += 1
                    if int(fields.get("direct_planes", 0)) and "linearizations" in fields:
                        joint_linearizations.append(int(fields["linearizations"]))
                        if "gpu_step_wait_ms" in fields:
                            joint_wait.append(float(fields["gpu_step_wait_ms"]))
                        for key in ("host_downloads", "factor_builds", "factor_reuse",
                                    "resident", "status_waits", "paired_steps"):
                            if key in fields:
                                joint_totals[key] += int(fields[key])
                        gradient_updates += int(fields.get("gradient_updates", 0))
                        refresh_rejected += int(fields.get("refresh_rejected", 0))
                    host_steps += int(fields["host_cholesky"])
                    if "history_plane_rows" in fields:
                        for key in ("direct_planes", "history_plane_rows", "reused_plane_rows", "rebuilt_plane_rows"):
                            plane_totals[key] += int(fields.get(key, 0))
            elif "[Recovery]" in line:
                raise ValueError("Recovery in log. Analyze each continuous segment separately.")
            else:
                for tag in ("[App] Replay finished", "[VIO] Stopped", "[LiDAR][Summary]"):
                    if tag in line:
                        summaries[tag] = dict(re.findall(r"(\w+)=([^\s]+)", line))
    if len(stamps) < 2:
        raise ValueError("Need at least two timestamped [Window] records")
    if measured and (len(measured) != len(stamps) - 1 or min(measured) <= 0):
        raise ValueError("Incomplete or invalid monotonic interval data")
    if not measured and all(time.is_integer() for _, time in stamps):
        raise ValueError("Whole-second log timestamps cannot measure cadence. Use the original console log.")
    if not measured and stamps[-1][1] == stamps[0][1]:
        raise ValueError("Need distinct timestamps")
    def times(values):
        if not values:
            return {"count": 0}
        samples = sorted(values)
        return {
            "count": len(samples),
            "p50_ms": round(percentile(samples, .5), 2),
            "p95_ms": round(percentile(samples, .95), 2),
            "p99_ms": round(percentile(samples, .99), 2),
            "max_ms": round(samples[-1], 2),
        }

    def count_summary(values):
        samples = sorted(values)
        return {"count": len(samples), "min": samples[0], "p50": percentile(samples, .5),
                "p95": round(percentile(samples, .95), 2), "max": samples[-1]}

    # Attribute the interval to the arriving accepted window. Rejected motion
    # attempts followed by a full solve belong to the full-update distribution.
    by_mode = {"motion": [], "other": []}
    arrivals = []
    for i, (a, b) in enumerate(zip(stamps, stamps[1:])):
        mode = "motion" if b[0] in motion_frames else "other"
        ms = measured[i] if measured else 1000 * (b[1] - a[1])
        by_mode[mode].append(ms)
        arrivals.append((ms, b[0]))
    intervals = sorted(by_mode["motion"] + by_mode["other"])
    hits = [count for frame, count in gate_reuse if frame in motion_frames]
    return {
        "file": str(path),
        "clock": "steady_clock" if measured else "glog",
        "first_frame": stamps[0][0],
        "last_frame": stamps[-1][0],
        "missing_frame_ids": stamps[-1][0] - stamps[0][0] - len(intervals),
        "intervals": len(intervals),
        "Hz": round(1000 / statistics.mean(intervals), 3),
        "p50_ms": round(percentile(intervals, .5), 2),
        "p95_ms": round(percentile(intervals, .95), 2),
        "p99_ms": round(percentile(intervals, .99), 2),
        "max_ms": round(intervals[-1], 2),
        "worst_frame": max(arrivals)[1],
        "stalls": [{"frame": frame, "interval_ms": round(ms, 2)} for ms, frame in arrivals if ms > 1000],
        "target_Hz": target_hz,
        "over_period_percent": round(100 * sum(x > 1000 / target_hz for x in intervals) / len(intervals), 2),
        "over_1s": sum(ms > 1000 for ms in intervals),
        "intervals_by_update": {mode: times(values) for mode, values in by_mode.items()},
        "map_insert": times(insertions),
        "sampled_motion_visual_reuse": {"count": len(hits), "median": statistics.median(hits) if hits else None},
        "validation": dict(validation),
        "window_landmarks": {
            mode: {**{key: count_summary(v) for key, v in counts.items()},
                   "by_peak": {f"{k}-{k+99}": {"step": times([x for x, _ in rows]),
                                               "solve": times([y for _, y in rows])}
                               for k, rows in sorted(by_peak[mode].items())}}
            for mode, counts in landmark_counts.items()},
        "selection_and_load": dict(selection),
        "transactions": {**transactions, **{"median_" + k: statistics.median(v) for k, v in edits.items()}},
        "processing_overruns": overrun if window_timing.get("all_processing") else {},
        "window_marginalization": {
            mode: {policy: {**times([ms for ms, _ in rows]),
                            "median_step_percent": round(statistics.median(100 * ms / step for ms, step in rows), 2)}
                   for policy, rows in policies.items()}
            for mode, policies in evictions.items()},
        "window_timing": {k: {**times(v), "over_period": sum(x > 1000 / target_hz for x in v)}
                          for k, v in window_timing.items()},
        # The retry timer excludes an earlier failed solve. The arriving window
        # includes the whole inter-publication interval, including that failure.
        "visual_retry": {**retry, "step": times(retry_ms),
                         "window": times([ms for ms, frame in arrivals if frame in recovered_frames])},
        "periodic_frontend_copy": times(periodic_copy),
        "sampled_schur": {"accepted": solver_samples, "host_cholesky": host_steps,
                          "joint_step_wait": times(joint_wait), **joint_totals,
                          "joint_samples": len(joint_linearizations),
                          "joint_linearizations_median": statistics.median(joint_linearizations) if joint_linearizations else None,
                          "gradient_updates": gradient_updates, "refresh_rejected": refresh_rejected,
                          "refit": times(refit_ms), "refit_fallback": refit_fallback, **plane_totals},
        # Slow frames are oversampled. Do not infer all-frame percentiles from these rows.
        "sampled_association": {"count": len(match_samples), "max_ms": max(match_samples, default=None),
                                "periodic": times(periodic_match), **association},
        "sampled_marginalization": {"total": times(marginal["marginalize_ms"]),
                                     "linearize": times(marginal["marginalize_linearize_ms"]),
                                     "schur": times(marginal["marginalize_schur_ms"]),
                                     "step": times(marginal["step_ms"]), **reuse},
        "sampled_incremental": dict(incremental),
        "sampled_backend_step": {key: times(values) for key, values in step_by_mode.items()},
        "sampled_backend_stages": {mode: {k: times(v) for k, v in rows.items()}
                                   for mode, rows in stages.items()},
        "sampled_pose": {**draws, "slowest": slowest_pose, "count": len(pose_samples), "max_ms": max(pose_samples, default=None),
                         "over_40ms": sum(ms > 40 for ms in pose_samples),
                         "over_70ms": sum(ms > 70 for ms in pose_samples)},
        "sampled_absolute": {"count": len(absolute_samples), "verified": sum(absolute_samples)},
        "sampled_weak_lidar": {"count": len(directional), "visual_support": sum(x > 0 for x in directional)},
        "motion_updates_whole_log": motion,
        "motion_timing": {key: times(values) for key, values in motion_timing.items()},
        "summaries": summaries,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument("--first-frame", type=int, default=0)
    parser.add_argument("--target-hz", type=float, default=10.)
    parser.add_argument("--stages-only", action="store_true",
                        help="Use explicit stage durations for the whole log, including startup before [Window]")
    args = parser.parse_args()
    if not args.target_hz > 0:
        parser.error("target-hz must be positive")
    if args.stages_only:
        print(json.dumps({str(p): stage_peaks(p) for p in args.logs}, indent=2))
    else:
        print(json.dumps([summarize(p, args.first_frame, args.target_hz) for p in args.logs], indent=2))
