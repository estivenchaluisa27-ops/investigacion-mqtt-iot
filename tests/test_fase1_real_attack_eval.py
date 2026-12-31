import unittest

import numpy as np

from src.fase1_real_attack_eval import threshold_at_fpr


class TestFase1RealAttackEval(unittest.TestCase):
    def test_threshold_at_fpr_respects_budget(self):
        scores = np.arange(100, dtype=float)
        thr = threshold_at_fpr(scores, 0.01)
        self.assertLessEqual((scores >= thr).mean(), 0.01)
        self.assertGreater((scores >= thr).mean(), 0.0)

    def test_threshold_at_fpr_five_percent(self):
        scores = np.arange(1000, dtype=float)[::-1]
        thr = threshold_at_fpr(scores, 0.05)
        self.assertLessEqual((scores >= thr).mean(), 0.05)
        self.assertGreater((scores >= thr).mean(), 0.04)


if __name__ == "__main__":
    unittest.main()
