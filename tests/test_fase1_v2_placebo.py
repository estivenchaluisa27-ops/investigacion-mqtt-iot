import unittest

import numpy as np

from src.fase1_v2_placebo import placebo_aucs


class TestFase1V2Placebo(unittest.TestCase):
    def test_placebo_auc_near_half_for_uninformative_scores(self):
        rng = np.random.default_rng(0)
        clients = np.repeat([f"c{i:02d}" for i in range(32)], 50)
        scores = rng.normal(size=len(clients))
        aucs = placebo_aucs(scores, clients, seed=1, draws=200)
        self.assertEqual(len(aucs), 200)
        self.assertTrue(all(0.0 <= a <= 1.0 for a in aucs))
        self.assertAlmostEqual(float(np.mean(aucs)), 0.5, delta=0.03)

    def test_placebo_constant_scores_are_exactly_half(self):
        clients = np.repeat([f"c{i:02d}" for i in range(8)], 10)
        scores = np.zeros(len(clients))
        aucs = placebo_aucs(scores, clients, seed=2, draws=10)
        self.assertEqual(len(aucs), 10)
        self.assertTrue(all(a == 0.5 for a in aucs))

    def test_placebo_needs_two_clients(self):
        clients = np.array(["c00"] * 10)
        self.assertEqual(placebo_aucs(np.arange(10), clients, seed=1), [])


if __name__ == "__main__":
    unittest.main()
