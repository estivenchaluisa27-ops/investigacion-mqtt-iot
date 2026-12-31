import unittest

import numpy as np

from src.fase1_real_eval import abs_z_feature, fpr_rows, max_abs_z


class TestFase1RealEval(unittest.TestCase):
    def test_max_abs_z(self):
        X = np.array([[0.0, 0.0], [1.0, -2.0], [3.0, 1.0]])
        mu = np.array([0.0, 0.0])
        sd = np.array([1.0, 1.0])
        np.testing.assert_allclose(max_abs_z(X, mu, sd), [0.0, 2.0, 3.0])

    def test_abs_z_feature(self):
        s = abs_z_feature([10.0, 12.0, 8.0], 10.0, 2.0)
        np.testing.assert_allclose(s, [0.0, 1.0, 1.0])

    def test_fpr_rows_and_cal_mix(self):
        rng = np.random.default_rng(0)
        S = {
            "val": rng.normal(size=100),
            "cal_near": rng.normal(size=100),
            "cal_shift": rng.normal(size=100),
            "test": rng.normal(size=200),
            "ood_near": rng.normal(size=200),
            "ood_shift": rng.normal(size=200) + 1.0,
        }
        rows = fpr_rows("ae12", 42, S, S)
        self.assertEqual(len(rows), 6)
        byp = {r["threshold_policy"]: r for r in rows}
        self.assertEqual(byp["val_p99"]["n_test"], 200)
        self.assertGreater(byp["cal_mix_p99"]["fpr_ood_shift"],
                           byp["cal_mix_p99"]["fpr_test"])
        for r in rows:
            self.assertGreaterEqual(r["fpr_test"], 0.0)
            self.assertLessEqual(r["fpr_test"], 1.0)
            self.assertIn("fp_ood_shift", r)

    def test_policy_thresholds_all_present(self):
        S = {k: np.arange(100, dtype=float) for k in
             ["val", "cal_near", "cal_shift", "test", "ood_near", "ood_shift"]}
        rows = fpr_rows("ae12", 1, S, S)
        policies = [r["threshold_policy"] for r in rows]
        self.assertEqual(policies, ["val_p95", "val_p99", "cal_near_p99",
                                    "cal_shift_p99", "cal_mix_p95", "cal_mix_p99"])
        self.assertAlmostEqual(rows[0]["threshold"], np.percentile(np.arange(100), 95))


if __name__ == "__main__":
    unittest.main()
