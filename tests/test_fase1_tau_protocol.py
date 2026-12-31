import unittest

import numpy as np
import pandas as pd

from src.fase1_tau_protocol import (
    count_fa,
    exposure_hours,
    threshold_at_fa_per_hour,
)


class TestFase1TauProtocol(unittest.TestCase):
    def test_exposure_hours(self):
        df = pd.DataFrame({
            "window_start_ms": [0.0, 3_600_000.0],
            "window_end_ms": [1_800_000.0, 5_400_000.0],
        })
        self.assertAlmostEqual(exposure_hours(df), 1.0, places=9)

    def test_threshold_allows_at_most_floor_target_times_hours(self):
        scores = np.arange(10, dtype=float)
        # 10 ventanas, 10 horas; target 0.25/h -> floor(2.5) = 2 FP permitidas.
        thr = threshold_at_fa_per_hour(scores, 10.0, 0.25)
        self.assertEqual(count_fa(scores, thr), 2)

    def test_threshold_zero_fp_is_above_max(self):
        scores = np.array([1.0, 2.0, 3.0])
        thr = threshold_at_fa_per_hour(scores, 1.0, 0.5)
        self.assertEqual(count_fa(scores, thr), 0)
        self.assertGreater(thr, scores.max())

    def test_threshold_budget_large_returns_all_alarm(self):
        scores = np.array([1.0, 2.0, 3.0])
        thr = threshold_at_fa_per_hour(scores, 1.0, 10.0)
        self.assertEqual(thr, -np.inf)
        self.assertEqual(count_fa(scores, thr), 3)


if __name__ == "__main__":
    unittest.main()
