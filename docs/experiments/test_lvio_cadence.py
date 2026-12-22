import tempfile
import unittest
from pathlib import Path

from lvio_cadence import stage_peaks, summarize


class CadenceTest(unittest.TestCase):
    def read(self, lines, first_frame=0):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "slam.log"
            path.write_text("".join(f"I1221 {stamp} [Window] frame={i} {fields}\n"
                                    for i, (stamp, fields) in enumerate(lines)), encoding="utf-8")
            return summarize(path, first_frame, 10)

    def test_monotonic_clock_survives_rounded_glog_seconds_and_crop(self):
        result = self.read([("10:00:00.000000", "interval_ms=0"),
                            ("10:00:00.000000", "interval_ms=2200"),
                            ("10:00:00.000000", "interval_ms=62.5"),
                            ("10:00:01.000000", "interval_ms=1100")], 1)
        self.assertEqual(result["p50_ms"], 581.25)
        self.assertEqual(result["over_1s"], 1)
        self.assertEqual(result["worst_frame"], 3)
        self.assertEqual(result["stalls"], [{"frame": 3, "interval_ms": 1100.0}])

    def test_monotonic_clock_survives_wall_clock_adjustment(self):
        result = self.read([("11:00:01.000000", "interval_ms=0"),
                            ("11:00:00.000000", "interval_ms=56")])
        self.assertEqual(result["clock"], "steady_clock")
        self.assertEqual(result["max_ms"], 56)

    def test_stage_peaks_include_pre_window_stalls(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "old.log"
            log.write_text("[Timing][Input] epoch=57 image_read_ms=2001.5 image_wait_ms=15\n"
                           "[Timing][Pipeline] frame=117 process_call_ms=1510\n"
                           "[Timing][Pipeline] frame=130 process_call_ms=12\n"
                           "[Timing][Solve] frame=116 linear_solver_ms=1.27e+03\n", encoding="utf-8")
            stats = stage_peaks(log)
            self.assertEqual(stats["process_call_ms"], {"max_ms": 1510., "frame": 117, "over_1s": 1})
            self.assertEqual(stats["linear_solver_ms"]["max_ms"], 1270.)
            self.assertEqual(stats["image_read_ms"]["epoch"], 57)
            self.assertEqual(stats["image_wait_ms"]["over_1s"], 0)

    def test_window_costs_are_paired_per_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "window.log"
            log.write_text("I1221 11:00:00.000000 [Window] frame=10 policy=MARGIN_OLD solve_mode=full step_ms=52 solve_ms=29 processing_ms=115 "
                           "marginalize_ms=7 marginalize_validate_ms=2 marginalize_schur_ms=0.3\n"
                           "I1221 11:00:00.060000 [Window] frame=11 solve_mode=motion step_ms=20 solve_ms=4 processing_ms=81\n",
                           encoding="utf-8")
            report = summarize(log, 10, 10)
            timing = report["window_timing"]
            eviction = report["window_marginalization"]["full"]["MARGIN_OLD"]
            self.assertEqual(eviction["p50_ms"], 7)
            self.assertEqual(eviction["median_step_percent"], 13.46)
            self.assertNotIn("motion", report["window_marginalization"])
            self.assertEqual(timing["all_processing"]["count"], 2)
            self.assertEqual(timing["all_processing"]["over_period"], 1)
            self.assertEqual(timing["full_processing"]["p99_ms"], 115)
            self.assertEqual(timing["full_non_solve"]["p50_ms"], 23)
            self.assertEqual(timing["full_marginalize"]["p50_ms"], 7)
            self.assertEqual(timing["full_marginalize_validate"]["max_ms"], 2)
            self.assertEqual(timing["full_marginalize_schur"]["max_ms"], 0.3)
            self.assertNotIn("motion_marginalize", timing)

    def test_predecessor_wait_requires_adjacent_windows(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "adjacent.log"
            log.write_text("I1221 11:00:00.000000 [Window] frame=10 solve_mode=full incremental_validation=1 backend_wait_ms=10\n"
                           "I1221 11:00:00.070000 [Window] frame=11 solve_mode=motion incremental_validation=0 backend_wait_ms=35 processing_ms=110\n"
                           "I1221 11:00:00.140000 [Window] frame=13 solve_mode=full backend_wait_ms=50\n"
                           "I1221 11:00:00.210000 [Window] frame=14 solve_mode=full incremental_validation=1 backend_wait_ms=41 processing_ms=87\n",
                           encoding="utf-8")
            report = summarize(log, 10, 10)
            self.assertEqual(report["validation"], {"incremental": 2, "full": 1})
            timing = report["window_timing"]
            self.assertEqual(timing["after_full_backend_wait"]["count"], 2)
            self.assertEqual(timing["after_full_processing"]["over_period"], 1)
            self.assertEqual(timing["full_to_full_processing"]["max_ms"], 87)
            self.assertNotIn("after_motion_backend_wait", timing)

    def test_free_depth_counts_exclude_tracking_seeds_and_frozen_history(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "depths.log"
            log.write_text("I1221 11:00:00.000000 [Window] frame=10 solve_mode=full landmarks_before=1800 peak_landmarks=310 active_landmarks=284 solve_ms=28 step_ms=45\n"
                           "I1221 11:00:00.060000 [Window] frame=11 solve_mode=motion peak_landmarks=0 active_landmarks=0 solve_ms=3 step_ms=15\n"
                           "I1221 11:00:00.140000 [Window] frame=12 solve_mode=full peak_landmarks=453 active_landmarks=453 solve_ms=33 step_ms=52\n",
                           encoding="utf-8")
            report = summarize(log, 10, 10)["window_landmarks"]
            self.assertEqual(report["motion"]["peak_landmarks"]["max"], 0)
            self.assertEqual(report["full"]["peak_landmarks"]["max"], 453)
            self.assertEqual(report["full"]["active_landmarks"]["p50"], 368.5)
            self.assertEqual(report["full"]["by_peak"]["300-399"]["step"]["p50_ms"], 45)

    def test_transaction_telemetry_distinguishes_full_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "transactions.log"
            log.write_text("I1221 11:00:00.000000 [Window] frame=10 solve_mode=motion journal=1 eviction_delta=1 checked_tracks=30 journal_factors=130 journal_views=40 recycled=1 eviction_audit=1\n"
                           "I1221 11:00:00.060000 [Window] frame=11 solve_mode=full journal=1 eviction_delta=1 checked_tracks=40 journal_factors=200 journal_views=60\n"
                           "I1221 11:00:00.140000 [Window] frame=12 solve_mode=motion journal=0 eviction_delta=0 checked_tracks=0\n",
                           encoding="utf-8")
            report = summarize(log, 10, 10)["transactions"]
            self.assertEqual((report["journal"], report["copy"], report["delta"], report["audit"]), (2, 1, 2, 1))
            self.assertEqual(report["recycled"], 1)
            self.assertEqual(report["median_checked_tracks"], 35)
            self.assertEqual(report["median_journal_factors"], 165)
            self.assertEqual(report["median_journal_views"], 50)

    def test_selection_and_load_count_only_instrumented_windows(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "selection.log"
            log.write_text(
                "I1221 11:00:00.000000 [Window] frame=9 solve_mode=full reanchored=4 reserved_rays=14\n"
                "I1221 11:00:00.050000 [Window] frame=10 solve_mode=motion reanchored=8\n"
                "I1221 11:00:00.110000 [Window] frame=11 solve_mode=full reanchored=2 reserved_rays=7 "
                "pruned_rays=4 prior_landmarks=0 cpu_limit=6 host_match=1\n"
                "I1221 11:00:00.170000 [Window] frame=12 solve_mode=motion reanchored=0 reserved_rays=0 "
                "pruned_rays=0 prior_landmarks=0 cpu_limit=0 host_match=0\n", encoding="utf-8")
            stats = summarize(log, 10, 10)["selection_and_load"]
            self.assertEqual(stats, dict(windows=2, reanchored=2, reserved_rays=7, pruned_rays=4,
                                         reanchor_windows=1, screened_windows=1, prior_depth_windows=0,
                                         pressure_windows=1, host_match_windows=1))

    def test_processing_overruns_split_on_missing_frames_or_data(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "overrun.log"
            rows = [(10, 101), (11, 147), (13, 125), (14, None), (15, 120),
                    (16, 151), (17, 101), (18, 100), (19, 105)]
            lines = [f"I1221 11:00:00.{frame}0000 [Window] frame={frame} solve_mode=motion"
                     + (f" processing_ms={ms}" if ms else "") for frame, ms in rows]
            log.write_text("\n".join(lines), encoding="utf-8")
            self.assertEqual(summarize(log, 10, 10)["processing_overruns"],
                             {"adjacent_pairs": 3, "longest_run": 3, "first_frame": 15, "last_frame": 17})
            self.assertEqual(summarize(log, 10, 5)["processing_overruns"],
                             {"adjacent_pairs": 0, "longest_run": 0})

    def test_retry_window_counts_first_failed_attempt_in_wall_time(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "recover.log"
            log.write_text("I1221 11:00:00.000000 [Window] frame=10 interval_ms=50 solve_mode=full step_ms=105\n"
                           "[VisualRetry] frame=11 preflight=0 without_vision=1\n"
                           "[VisualRetry] frame=11 conditional=1 accepted=1 elapsed_ms=14\n"
                           "I1221 11:00:00.120000 [Window] frame=11 interval_ms=120 solve_mode=motion step_ms=15\n",
                           encoding="utf-8")
            report = summarize(log, 10, 10)
            self.assertEqual(report["window_timing"]["full_step"]["over_period"], 1)
            self.assertEqual(report["window_timing"]["motion_step"]["over_period"], 0)
            self.assertEqual(report["visual_retry"]["step"]["max_ms"], 14)
            self.assertEqual(report["visual_retry"]["window"]["max_ms"], 120)

    def test_mixed_schur_and_input_wait(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "mixed.log"
            log.write_text("I1221 11:00:00.000000 [Window] frame=29 interval_ms=50\n"
                           "[Timing][Input] epoch=30 image_wait_ms=2 imu_wait_ms=3 lidar_wait_ms=4 prefetch_wait_ms=9\n"
                           "[Timing][FrontendCommit] frame=30 copy_ms=0.003 apply_ms=1 validate_ms=2 outer_checkpoint=1\n"
                           "[Timing][FrontendCommit] frame=31 copy_ms=21 apply_ms=3 validate_ms=4 outer_checkpoint=1\n"
                           "[OnlineSchur] frame=30 accepted=1 pass=0 host_cholesky=1 direct_planes=2 linearizations=5 "
                           "host_downloads=9 factor_builds=6 factor_reuse=3 gpu_step_wait_ms=7\n"
                           "[OnlineSchur] frame=30 accepted=1 pass=1 host_cholesky=1 attempt_ms=3 factor_builds=1\n"
                           "I1221 11:00:00.120000 [Window] frame=30 interval_ms=120\n", encoding="utf-8")
            result = summarize(log, 29, 10)
            self.assertEqual(stage_peaks(log)["prefetch_wait_ms"]["max_ms"], 9)
            self.assertEqual(result["periodic_frontend_copy"]["count"], 1)
            self.assertEqual(result["sampled_schur"]["factor_builds"], 6)
            self.assertEqual(result["sampled_schur"]["factor_reuse"], 3)
            self.assertEqual(result["sampled_schur"]["host_downloads"], 9)
            self.assertEqual(result["sampled_schur"]["joint_step_wait"]["p50_ms"], 7)

    def test_pose_attribution_and_chord_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "latency.log"
            log.write_text("I1221 11:00:00.000000 [Window] frame=1 interval_ms=50\n"
                           "[Timing][Frontend] frame=2 pose_ms=89 reference_ms=78 rotation_ms=4 "
                           "generalized_ms=0 absolute_ms=5 pose_other_ms=2 span_thread_cpu_ms=12 pose_span_ms=98\n"
                           "[Timing][Frontend] frame=3 pose_ms=50 reference_ms=3 rotation_ms=3 generalized_ms=40\n"
                           "[OnlineSchur] frame=2 accepted=1 pass=0 host_cholesky=0 direct_planes=40 "
                           "resident=1 status_waits=5 paired_steps=4 "
                           "linearizations=5 gradient_updates=4 refresh_rejected=1\n"
                           "[OnlineSchur] frame=2 accepted=1 pass=1 host_cholesky=1 attempt_ms=3 linearizations=1\n"
                           "I1221 11:00:00.120000 [Window] frame=2 interval_ms=120\n", encoding="utf-8")
            report = summarize(log, 1, 10)
            self.assertEqual(report["sampled_pose"]["slowest"]["frame"], 2)
            self.assertEqual(report["sampled_pose"]["slowest"]["reference_ms"], 78)
            self.assertEqual(report["sampled_pose"]["slowest"]["span_thread_cpu_ms"], 12)
            self.assertEqual(report["sampled_schur"]["joint_linearizations_median"], 5)
            self.assertEqual(report["sampled_schur"]["gradient_updates"], 4)
            self.assertEqual(report["sampled_schur"]["refresh_rejected"], 1)
            self.assertEqual(report["sampled_schur"]["resident"], 1)
            self.assertEqual(report["sampled_schur"]["status_waits"], 5)
            self.assertEqual(report["sampled_schur"]["paired_steps"], 4)

    def test_sampled_motion_and_plane_history(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "online.log"
            log.write_text("I1221 11:00:00.000000 [Window] frame=2 interval_ms=50\n"
                           "[Timing][Frontend] frame=1 pose_ms=100\n"
                           "[Timing][Frontend] frame=2 pose_ms=42 gyro_draws=5 six_point_draws=9\n"
                           "[IncrementalMotion] frame=1 accepted=1 cached_imu=15\n"
                           "[MotionUpdate] frame=1 accepted=1 elapsed_ms=23 solve_ms=3\n"
                           "[MotionUpdate] frame=2 accepted=0 elapsed_ms=15 solve_ms=3\n"
                           "[MotionUpdate] frame=2 accepted=1 elapsed_ms=25 solve_ms=5\n"
                           "[VisualGate] frame=2 reused=9 fixed_lidar=124 fixed_imu=4\n"
                           "[IncrementalMotion] frame=2 accepted=0 cached_imu=15\n"
                           "[IncrementalMotion] frame=2 accepted=1 cached_visual=28 cached_imu=15 "
                           "cached_lidar=16 factorizations=1 backsolves=2\n"
                           "[Timing][Backend] frame=2 solve_mode=motion marginalize_ms=1 step_ms=18 snapshot_ms=0.5\n"
                           "[Timing][Pose] frame=2 kind=absolute verified_prediction=1\n"
                           "[OnlineSchur] frame=2 accepted=0 host_cholesky=1 history_plane_rows=9\n"
                           "[OnlineSchur] frame=2 accepted=1 pass=1 host_cholesky=1 history_plane_rows=11 attempt_ms=4.2\n"
                           "[OnlineSchur] frame=2 accepted=0 pass=2\n"
                           "[VisualRetry] frame=3 preflight=1 without_vision=1\n"
                           "[VisualRetry] frame=3 conditional=1 accepted=1 elapsed_ms=22\n"
                           "[OnlineSchur] frame=2 accepted=1 host_cholesky=1 direct_planes=100 "
                           "history_plane_rows=80 reused_plane_rows=170 rebuilt_plane_rows=30\n"
                           "[LiDAR][Directional] anchor=2 lambda_ratio=.01 vision_confidence=0.64\n"
                           "I1221 11:00:00.050000 [Window] frame=3 interval_ms=50 solve_mode=motion step_ms=23 solve_ms=4\n", encoding="utf-8")
            stats = summarize(log, 2, 10)
            self.assertEqual(stats["sampled_pose"]["over_70ms"], 0)
            self.assertEqual(stats["sampled_pose"]["over_40ms"], 1)
            self.assertEqual(stats["sampled_pose"]["gyro_draws"], 5)
            self.assertEqual(stats["sampled_pose"]["six_point_draws"], 9)
            self.assertEqual(stats["sampled_backend_step"]["motion"]["p50_ms"], 18)
            self.assertEqual(stats["sampled_incremental"]["cached_imu"], 15)
            self.assertEqual(stats["sampled_incremental"]["fixed_lidar"], 124)
            self.assertEqual(stats["sampled_incremental"]["fixed_imu"], 4)
            self.assertEqual(stats["motion_timing"]["accepted_step"]["count"], 1)
            self.assertEqual(stats["motion_timing"]["accepted_solve"]["p50_ms"], 5)
            self.assertEqual(stats["motion_timing"]["fallback_step"]["p50_ms"], 15)
            self.assertEqual(stats["sampled_incremental"]["reused_solves"], 1)
            self.assertEqual(stats["sampled_incremental"]["fallback"], 1)
            self.assertEqual(stats["sampled_absolute"]["verified"], 1)
            self.assertEqual(stats["sampled_schur"]["history_plane_rows"], 80)
            self.assertEqual(stats["sampled_schur"]["accepted"], 1)
            self.assertEqual(stats["sampled_schur"]["refit"]["p50_ms"], 4.2)
            self.assertEqual(stats["sampled_schur"]["refit_fallback"], 1)
            self.assertEqual(stats["visual_retry"]["accepted"], 1)
            self.assertEqual(stats["visual_retry"]["without_vision"], 1)
            self.assertEqual(stats["window_timing"]["motion_step"]["p50_ms"], 23)
            self.assertEqual(stats["sampled_backend_stages"]["motion"]["snapshot_ms"]["p50_ms"], .5)
            self.assertEqual(stats["sampled_schur"]["reused_plane_rows"], 170)
            self.assertEqual(stats["sampled_weak_lidar"]["visual_support"], 1)

    def test_adaptive_and_schur_samples_respect_crop_and_periodic_sampling(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "online.log"
            log.write_text("I1221 11:00:00.000000 [Window] frame=30 interval_ms=50\n"
                           "[Timing][Frontend] frame=29 match_ms=500 saved_history_jobs=9\n"
                           "[Timing][Frontend] frame=30 match_ms=1.5 adaptive_rounds=2 saved_history_jobs=3\n"
                           "[Timing][Frontend] frame=31 match_ms=83 adaptive_rounds=1 saved_history_jobs=1\n"
                           "[Timing][Backend] frame=29 marginalize_ms=70 marginalize_reused_cols=99\n"
                           "[Timing][Backend] frame=31 marginalize_ms=5 marginalize_linearize_ms=0.7 "
                           "marginalize_schur_ms=0.12 marginalize_reused_cols=60 marginalize_sqrt_schur=1\n"
                           "I1221 11:00:00.050000 [Window] frame=31 interval_ms=50\n", encoding="utf-8")
            stats = summarize(log, 30, 10)
            front = stats["sampled_association"]
            self.assertEqual(front["periodic"]["p50_ms"], 1.5)
            self.assertEqual(front["max_ms"], 83)
            self.assertEqual(front["saved_history_jobs"], 4)
            self.assertEqual(front["adaptive_rounds"], 3)
            marg = stats["sampled_marginalization"]
            self.assertEqual(marg["reused_columns"], 60)
            self.assertEqual(marg["triangular"], 1)
            self.assertEqual(marg["linearize"]["p50_ms"], 0.7)

    def test_legacy_console_log_across_midnight(self):
        result = self.read([("23:59:59.980000", ""), ("00:00:00.040000", "")])
        self.assertEqual(result["max_ms"], 60)

    def test_legacy_whole_second_file_cannot_measure_latency(self):
        with self.assertRaises(ValueError):
            self.read([("11:00:00.000000", ""), ("11:00:01.000000", "")])


if __name__ == "__main__":
    unittest.main()
