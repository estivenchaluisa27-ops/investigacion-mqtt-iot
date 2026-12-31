import unittest

import numpy as np
import pandas as pd

from src.fase1_v32_model_screen import (
    apply_scaler,
    cusum_scores,
    evaluate_scores,
    fit_scaler,
    threshold_for_target,
)


class TestModelScreen(unittest.TestCase):
    def _df(self):
        return pd.DataFrame({
            "client_id": ["a", "a", "a", "b", "b", "b"],
            "window_start_ms": [10, 20, 30, 10, 20, 30],
            "label": [0, 0, 1, 0, 0, 1],
            "final_kind": ["benign", "benign", "compromise_L2",
                           "benign", "benign", "compromise_L1_sub"],
        })

    def test_fit_scaler_protects_constant_columns(self):
        X = np.array([[1.0, 5.0], [3.0, 5.0], [5.0, 5.0]])
        mean, std = fit_scaler(X)
        self.assertTrue(np.allclose(mean, [3.0, 5.0]))
        self.assertTrue(np.allclose(std, [np.std([1.0, 3.0, 5.0]), 1.0]))
        Z = apply_scaler(X, mean, std)
        self.assertTrue(np.all(np.isfinite(Z)))

    def test_threshold_zero_fpr_uses_benign_max(self):
        benign = np.array([1.0, 2.0, 3.0])
        self.assertEqual(threshold_for_target(benign, 0.0), 3.0)
        self.assertLessEqual(threshold_for_target(benign, 0.5), 3.0)

    def test_evaluate_scores_uses_strict_greater_than(self):
        df = self._df()
        scores = np.array([1.0, 2.0, 4.0, 1.0, 2.0, 3.0])
        met = evaluate_scores(df, scores, threshold=3.0)
        self.assertEqual(met["false_alarms"], 0)
        self.assertAlmostEqual(met["recall_global"], 0.5)
        self.assertAlmostEqual(met["recall_L2"], 1.0)
        self.assertAlmostEqual(met["recall_L1_sub"], 0.0)

    def test_cusum_scores_per_client_and_original_order(self):
        df = self._df()
        # score estandarizado = (score - 0) / 1; k=1:
        # cliente a: z=[0.5, 2.0, 2.0] -> CUSUM=[0, 1, 2]
        # cliente b: z=[0.0, 2.0, 0.0] -> CUSUM=[0, 1, 0]
        scores = np.array([0.5, 2.0, 2.0, 0.0, 2.0, 0.0])
        c = cusum_scores(df, scores, ref_median=0.0, ref_iqr=1.0, k=1.0)
        self.assertTrue(np.allclose(c, [0.0, 1.0, 2.0, 0.0, 1.0, 0.0]))

    def test_cusum_resets_when_negative(self):
        df = pd.DataFrame({
            "client_id": ["a", "a", "a"],
            "window_start_ms": [1, 2, 3],
        })
        scores = np.array([0.0, 0.0, 5.0])
        c = cusum_scores(df, scores, ref_median=0.0, ref_iqr=1.0, k=1.0)
        self.assertTrue(np.allclose(c, [0.0, 0.0, 4.0]))


if __name__ == "__main__":
    unittest.main()
