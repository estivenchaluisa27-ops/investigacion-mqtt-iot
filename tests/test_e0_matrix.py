import unittest

import numpy as np

from src.e0_matrix import (CLIFF_DELTA_MIN, OUTSIDE_SUPPORT_MIN, cliff_delta,
                           feature_row, outside_support_fraction)


class TestE0Matrix(unittest.TestCase):
    def test_cliff_delta_perfect_separation(self):
        self.assertAlmostEqual(cliff_delta(np.array([10, 11]), np.array([1, 2, 3])), 1.0)
        self.assertAlmostEqual(cliff_delta(np.array([1, 2, 3]), np.array([10, 11])), -1.0)

    def test_cliff_delta_identical_is_zero(self):
        x = np.array([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(cliff_delta(x, x), 0.0)

    def test_outside_support_fraction(self):
        self.assertAlmostEqual(outside_support_fraction(np.array([-1, 0.5, 2, 10]), 0, 5), 0.5)

    def test_feature_row_moves_by_cliff(self):
        benign = np.arange(100, dtype=float)
        attack = benign + 1000
        row = feature_row(benign, attack, "f")
        self.assertAlmostEqual(row["cliff_delta"], 1.0)
        self.assertTrue(row["moves_feature"])

    def test_feature_row_does_not_move_for_noise_inside_support(self):
        benign = np.linspace(0, 100, 1000)
        attack = np.linspace(10, 90, 200)
        row = feature_row(benign, attack, "f")
        self.assertLess(abs(row["cliff_delta"]), CLIFF_DELTA_MIN)
        self.assertLess(row["outside_support_frac"], OUTSIDE_SUPPORT_MIN)
        self.assertFalse(row["moves_feature"])

    def test_feature_row_constant_benign_std_zero(self):
        benign = np.zeros(100)
        attack = np.array([1.0, 2.0])
        row = feature_row(benign, attack, "f")
        self.assertTrue(np.isnan(row["median_shift_std"]))
        self.assertTrue(row["moves_feature"])


if __name__ == "__main__":
    unittest.main()
