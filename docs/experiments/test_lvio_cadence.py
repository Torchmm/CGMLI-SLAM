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
