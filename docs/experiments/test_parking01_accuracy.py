import unittest

import numpy as np

from parking01_accuracy import compare, distance_drift


class DistanceDriftTest(unittest.TestCase):
    def test_accumulated_distance_uses_turns_and_skips_duplicate_starts(self):
        # The 100 m trip returns to the start. A 1 m endpoint error remains.
        truth = np.array([[0., 0., 0.], [50., 0., 0.], [50., 0., 0.], [0., 0., 0.]])
        delta = np.zeros_like(truth)
        delta[-1, 0] = 1.
        metrics = distance_drift(truth, delta)
        self.assertEqual(metrics["100"]["count"], 1)
        self.assertEqual(metrics["100"]["rms_m"], 1.)
        self.assertEqual(metrics["50"]["count"], 6)
        self.assertNotIn("200", metrics)

    def test_exact_distances_and_no_segment_realignment(self):
        # Constant 1% scale error gives 0.5 m of drift per 50 m.
        t = np.arange(0., 101., .1)
        ref = np.column_stack([t, t * 3, t * 0, t * 0])
        trajectory = ref.copy()
        trajectory[:, 1] = ref[:, 1] * 1.01 + 8
        metrics = compare(trajectory, ref, 100)["distance_drift_m"]
        self.assertEqual(metrics["50"]["rms_m"], .5)
        self.assertEqual(metrics["100"]["rms_m"], 1.)

    def test_along_track_bias_excludes_turns_and_preserves_direction(self):
        truth = np.array([[100., 0., 0.], [50., 0., 0.], [0., 0., 0.]])
        delta = np.array([[0., 0., 0.], [.5, 0., .25], [1., 0., .5]])
        straight = distance_drift(truth, delta)["50"]["straight"]
        self.assertEqual(straight["along_rms_m"], .5)
        self.assertEqual(straight["along_bias_m"], -.5)
        self.assertEqual(straight["transverse_rms_m"], .25)
        truth[-1] = [50., 50., 0.]
        self.assertEqual(distance_drift(truth, delta)["100"]["straight"], {"count": 0})

    def test_stationary(self):
        zeros = np.zeros((120, 3))
        self.assertEqual(distance_drift(zeros, zeros), {})


if __name__ == "__main__":
    unittest.main()
