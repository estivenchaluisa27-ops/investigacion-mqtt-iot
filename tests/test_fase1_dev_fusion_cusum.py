import unittest

import numpy as np
import pandas as pd

from src.fase1_dev_fusion_cusum import cusum_block, cusum_sequence, empirical_p


class TestDevFusionCusum(unittest.TestCase):
    def test_empirical_p_decreases_with_score(self):
        cal = np.arange(100, dtype=float)
        p = empirical_p(cal, np.array([0.0, 99.0, 200.0]))
        self.assertGreater(p[0], p[1])
        self.assertGreater(p[1], p[2])
        self.assertTrue(np.all((p > 0) & (p <= 1)))

    def test_cusum_accumulates_on_high_evidence(self):
        vals = np.array([0.0, 2.0, 2.0, 2.0])
        s = cusum_sequence(np.arange(4, dtype=float), vals, k=1.0)
        self.assertEqual(s[0], 0.0)
        self.assertAlmostEqual(s[-1], 3.0)

    def test_cusum_sequence_orders_by_time(self):
        times = np.array([3.0, 1.0, 2.0])
        vals = np.array([2.0, 0.0, 2.0])
        s = cusum_sequence(times, vals, k=1.0)
        # alarma al final debe corresponder al tiempo 3
        self.assertEqual(np.argmax(s), 0)

    def test_cusum_block_per_client_independent(self):
        df = pd.DataFrame({
            "client_id": ["a", "a", "b", "b"],
            "window_start_ms": [1, 2, 1, 2],
        })
        vals = np.array([5.0, 5.0, 0.0, 0.0])
        out = cusum_block(df, vals, k=1.0)
        self.assertGreater(out[0], 0.0)
        self.assertEqual(out[2], 0.0)
        self.assertEqual(out[3], 0.0)


if __name__ == "__main__":
    unittest.main()
