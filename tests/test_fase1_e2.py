import unittest

import numpy as np

from src.fase1_e2 import FEATURE_SETS, placebo_aucs
from src.features import FEATURE_NAMES


class TestFase1E2(unittest.TestCase):
    def test_feature_sets(self):
        self.assertEqual(FEATURE_SETS["ae12"], list(FEATURE_NAMES))
        self.assertEqual(len(FEATURE_SETS["ae11_nopayload"]), 11)
        self.assertNotIn("payload_len_mean", FEATURE_SETS["ae11_nopayload"])

    def test_placebo_aucs_around_half_on_random_scores(self):
        rng = np.random.default_rng(0)
        n_clients = 10
        clients = np.repeat([f"c{i:02d}" for i in range(n_clients)], 50)
        scores = rng.normal(size=len(clients))
        aucs = placebo_aucs(scores, clients, seed=42, draws=30)
        self.assertEqual(len(aucs), 30)
        self.assertTrue(all(0.0 <= a <= 1.0 for a in aucs))
        self.assertAlmostEqual(float(np.mean(aucs)), 0.5, delta=0.08)

    def test_placebo_aucs_detects_shifted_client(self):
        clients = np.repeat([f"c{i:02d}" for i in range(5)], 50)
        scores = np.r_[np.zeros(200), np.full(50, 10.0)]
        aucs = placebo_aucs(scores, clients, seed=42, draws=30)
        self.assertTrue(any(a > 0.9 for a in aucs))


if __name__ == "__main__":
    unittest.main()
