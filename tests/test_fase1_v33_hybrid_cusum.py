import unittest

import numpy as np
import pandas as pd

from src.features import FEATURE_NAMES
from src.fase1_v33_hybrid_cusum import (
    calibrate_threshold,
    evaluate_hybrid,
    evaluate_scores,
    fit_mahalanobis_model,
    hybrid_alarms,
    mahalanobis_scores,
    rule_alarms_from_events,
    score_cusum,
)


def _window_df(n=8, clients=("a", "a", "a", "a", "b", "b", "b", "b")):
    rng = np.random.default_rng(7)
    rows = []
    for i in range(n):
        row = {"client_id": clients[i], "label": 0, "final_kind": "benign",
               "window_start_ms": (i % 4) * 1000,
               "window_end_ms": (i % 4) * 1000 + 900}
        for j, name in enumerate(FEATURE_NAMES):
            row[name] = float(rng.normal(10 + j, 1.0))
        rows.append(row)
    return pd.DataFrame(rows)


class TestHybridCusum(unittest.TestCase):
    def test_fit_and_scores_are_finite(self):
        train = _window_df(12, clients=("a",) * 12)
        model = fit_mahalanobis_model(train)
        self.assertTrue(np.all(np.isfinite(model["mean"])))
        self.assertTrue(np.all(np.isfinite(model["std"])))
        self.assertGreater(model["ref_iqr"], 0.0)
        maha = mahalanobis_scores(train, model)
        cusum = score_cusum(train, model)
        self.assertEqual(len(maha), len(train))
        self.assertEqual(len(cusum), len(train))
        self.assertTrue(np.all(np.isfinite(cusum)))
        self.assertTrue(np.all(cusum >= 0.0))

    def test_evaluate_scores_uses_greater_equal_threshold(self):
        df = pd.DataFrame({
            "label": [0, 0, 1, 1],
            "final_kind": ["benign", "benign", "compromise_L2",
                           "compromise_L1_sub"],
        })
        scores = np.array([1.0, 3.0, 3.0, 2.0])
        met = evaluate_scores(df, scores, threshold=3.0)
        self.assertEqual(met["false_alarms"], 1)
        self.assertAlmostEqual(met["recall_global"], 0.5)
        self.assertAlmostEqual(met["recall_L2"], 1.0)
        self.assertAlmostEqual(met["recall_L1_sub"], 0.0)

    def test_rule_detects_unauthorized_subscribe_only_in_its_window(self):
        windows = pd.DataFrame({
            "client_id": ["a", "a", "b"],
            "window_start_ms": [0, 1000, 0],
            "window_end_ms": [999, 1999, 999],
        })
        events = [
            {"packet_type": "SUBSCRIBE", "direction": "c2b",
             "client_id": "a", "ts_ms": 100,
             "topics": [["lab/a/t0", 0]]},
            {"packet_type": "SUBSCRIBE", "direction": "c2b",
             "client_id": "a", "ts_ms": 1500,
             "topics": [["lab/a/t1", 0]]},
            {"packet_type": "SUBSCRIBE", "direction": "c2b",
             "client_id": "a", "ts_ms": 1600,
             "topics": [["lab/other/t0", 1]]},
            {"packet_type": "PUBLISH", "direction": "c2b",
             "client_id": "b", "ts_ms": 10},
        ]
        rule = rule_alarms_from_events(events, windows)
        self.assertTrue(np.array_equal(rule, [False, True, False]))

    def test_hybrid_or_combines_rule_and_cusum(self):
        cusum = np.array([0.0, 10.0, 0.0])
        rule = np.array([True, False, False])
        self.assertTrue(np.array_equal(
            hybrid_alarms(cusum, threshold=5.0, rule=rule),
            [True, True, False]))

    def test_evaluate_hybrid_reports_components(self):
        df = pd.DataFrame({
            "label": [0, 1, 1],
            "final_kind": ["benign", "compromise_L2",
                           "compromise_L1_sub"],
        })
        cusum = np.array([0.0, 9.0, 0.0])
        rule = np.array([False, False, True])
        out = evaluate_hybrid(df, cusum, threshold=5.0, rule=rule)
        self.assertEqual(set(out), {"cusum", "rule", "hybrid"})
        self.assertAlmostEqual(out["cusum"]["recall_L2"], 1.0)
        self.assertAlmostEqual(out["rule"]["recall_L1_sub"], 1.0)
        self.assertAlmostEqual(out["hybrid"]["recall_global"], 1.0)

    def test_calibrate_threshold_returns_finite(self):
        df = pd.DataFrame({
            "client_id": ["a", "a", "b", "b"],
            "window_start_ms": [0, 1000, 0, 1000],
            "window_end_ms": [999, 1999, 999, 1999],
        })
        cusum = np.array([0.0, 1.0, 0.0, 2.0])
        thr = calibrate_threshold(df, cusum, target_hour=0.5,
                                  alpha=0.9, n_boot=20, seed=42)
        self.assertTrue(np.isfinite(thr))


if __name__ == "__main__":
    unittest.main()
