import unittest

import numpy as np

from src.validity_audit import (per_family_rows, saturation_metrics,
                                threshold_for_fpr, threshold_free_metrics)


class TestValidityAudit(unittest.TestCase):
    def test_threshold_free_perfect(self):
        y = np.array([0, 0, 0, 1, 1])
        s = np.array([0.1, 0.2, 0.15, 0.9, 0.8])
        m = threshold_free_metrics(y, s)
        self.assertAlmostEqual(m["roc_auc"], 1.0)
        self.assertAlmostEqual(m["pr_auc"], 1.0)
        self.assertAlmostEqual(m["best_balanced_acc"], 1.0)
        self.assertAlmostEqual(m["recall_at_fpr_1pct"], 1.0)
        self.assertAlmostEqual(m["recall_at_fpr_5pct"], 1.0)
        self.assertAlmostEqual(m["best_f1_oracle_test"], 1.0)

    def test_threshold_free_monotone_in_fpr_budget(self):
        rng = np.random.default_rng(0)
        y = np.r_[np.zeros(200, int), np.ones(40, int)]
        s = np.r_[rng.normal(0, 1, 200), rng.normal(1.0, 1, 40)]
        m = threshold_free_metrics(y, s)
        self.assertTrue(0.5 < m["roc_auc"] < 1.0)
        self.assertLessEqual(m["recall_at_fpr_1pct"], m["recall_at_fpr_5pct"])

    def test_saturation_perfect_separation(self):
        vb = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        tb = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        ta = np.array([5.0, 6.0, 7.0, 8.0])
        m = saturation_metrics(vb, tb, ta, threshold=1.05)
        self.assertTrue(m["perfect_separation"])
        self.assertAlmostEqual(m["attack_recall"], 1.0)
        self.assertAlmostEqual(m["attack_above_benign_test_max_frac"], 1.0)
        self.assertGreater(m["plateau_fraction"], 0.5)
        self.assertEqual(m["test_benign_exceedance"], 0.0)

    def test_saturation_without_attack(self):
        vb = np.array([0.1, 0.2, 0.3])
        m = saturation_metrics(vb, vb, np.array([]), threshold=0.2)
        self.assertFalse(m["perfect_separation"])
        self.assertTrue(np.isnan(m["attack_recall"]))

    def test_saturation_ties_flag(self):
        vb = np.r_[np.zeros(19), np.ones(1)]
        tb = vb.copy()
        ta = np.ones(5)
        m = saturation_metrics(vb, tb, ta, threshold=0.0)
        self.assertAlmostEqual(m["val_benign_equal_threshold_frac"], 0.95)
        self.assertLess(m["val_benign_unique_frac"], 0.2)
        self.assertTrue(m["activation_saturated"])

    def test_threshold_for_fpr_handles_ties(self):
        # 95 % de benignos con score 0.0 (empate masivo) y 5 % con score 0.5
        b = np.array([0.0] * 950 + [0.5] * 50)
        thr = threshold_for_fpr(b, 0.05)
        # con target 5 %, el umbral 0.5 deja exactamente 50/1000 = 5 %
        self.assertAlmostEqual(thr, 0.5)
        self.assertLessEqual((b >= thr).mean(), 0.05 + 1e-12)
        # target 1 %: ningun valor alcanza; se usa maximo + epsilon -> FPR 0
        thr0 = threshold_for_fpr(b, 0.01)
        self.assertEqual((b >= thr0).mean(), 0.0)
        self.assertGreater(thr0, 0.5)

    def test_per_family_rows(self):
        y = np.array([0, 0, 1, 1, 1, 0])
        s = np.array([0.1, 0.2, 0.9, 0.4, 0.8, 0.3])
        at = np.array(["benign", "benign", "flood", "flood", "malformed", "benign"])
        rows = per_family_rows(y, s, at, threshold=0.5, policy="p95_benign_val")
        by = {r["attack_type"]: r for r in rows}
        self.assertEqual(by["flood"]["n"], 2)
        self.assertAlmostEqual(by["flood"]["recall"], 0.5)
        self.assertEqual(by["malformed"]["n"], 1)
        self.assertAlmostEqual(by["malformed"]["recall"], 1.0)
        self.assertIn("pr_auc_vs_benign", by["flood"])


if __name__ == "__main__":
    unittest.main()
