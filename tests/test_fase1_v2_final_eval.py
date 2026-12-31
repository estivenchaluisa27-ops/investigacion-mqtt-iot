import unittest

import numpy as np

from src.fase1_v2_final_eval import empirical_p, threshold_at_fa_per_hour


class TestFase1V2FinalEval(unittest.TestCase):
    def test_empirical_p_monotonic(self):
        cal = np.arange(200, dtype=float)
        p = empirical_p(cal, np.array([0.0, 100.0, 199.0, 300.0]))
        self.assertGreater(p[0], p[1])
        self.assertGreater(p[1], p[2])
        self.assertGreater(p[2], p[3])
        self.assertTrue(np.all((p > 0) & (p <= 1)))

    def test_threshold_at_fa_per_hour_enforces_budget(self):
        scores = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
        thr = threshold_at_fa_per_hour(scores, hours=1.0, target_hour=1.0)
        self.assertLessEqual(int((scores >= thr).sum()), 1)
        self.assertEqual(int((scores >= thr).sum()), 1)


if __name__ == "__main__":
    unittest.main()
