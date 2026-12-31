import unittest

import numpy as np
import pandas as pd

from src.fase1_tau_protocol import (
    count_fa,
    exposure_hours,
    pool_calibration,
    threshold_at_fa_per_hour,
    threshold_cluster_bootstrap,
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

    def test_cluster_bootstrap_is_deterministic_and_conservative(self):
        rng = np.random.default_rng(7)
        rows = []
        for c in range(12):
            for j in range(10):
                start = j * 180_000.0
                rows.append({
                    "client_id": f"c{c:02d}",
                    "window_start_ms": start,
                    "window_end_ms": start + 180_000.0,
                    "score": float(rng.normal() + (3.0 if c == 0 else 0.0)),
                })
        df = pd.DataFrame(rows)
        scores = df["score"].to_numpy()
        a = threshold_cluster_bootstrap(df, scores, 1.0, alpha=0.95,
                                        n_boot=200, seed=5)
        b = threshold_cluster_bootstrap(df, scores, 1.0, alpha=0.95,
                                        n_boot=200, seed=5)
        self.assertEqual(a, b)
        point = threshold_at_fa_per_hour(scores, exposure_hours(df), 1.0)
        self.assertGreaterEqual(a, point)
        max_fp = int(np.floor(1.0 * exposure_hours(df)))
        self.assertLessEqual(count_fa(scores, a), max_fp)

    def test_pool_calibration_concatena_y_rechaza_ataques(self):
        cal = pd.DataFrame({"client_id": ["a", "b"], "label": [0, 0]})
        extra = pd.DataFrame({"client_id": ["c"], "label": [0]})
        pooled = pool_calibration(cal, extra)
        self.assertEqual(pooled["client_id"].tolist(), ["a", "b", "c"])
        self.assertEqual(list(pooled.index), [0, 1, 2])
        attack = pd.DataFrame({"client_id": ["x"], "label": [1]})
        with self.assertRaises(ValueError):
            pool_calibration(cal, attack)


if __name__ == "__main__":
    unittest.main()
