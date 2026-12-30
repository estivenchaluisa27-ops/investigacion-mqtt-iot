import unittest

import numpy as np
import pandas as pd

from src.features import FEATURE_NAMES
from src.shortcut_audit import (FEATURE_GROUPS, _maha_scores, lag1_autocorrelation,
                                make_random_stratified_split, rule_direction,
                                simple_rule_score, simple_rule_threshold,
                                time_disjoint_fraction, two_sided_rule_score)


def _toy_windows(n=300, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        row = {f: float(rng.normal() + i) for f in FEATURE_NAMES}
        row.update({
            "window_id": f"w{i}", "capture_id": "legit", "scenario_id": "legit",
            "client_id": "c", "n_clients": 1, "timestamp": float(i * 1000),
            "ts_start_ms": float(i * 1000), "ts_end_ms": float(i * 1000 + 500),
            "label": 1 if i % 30 == 29 else 0,
            "attack_type": "flood" if i % 30 == 29 else "benign",
            "n_messages": 50,
        })
        rows.append(row)
    return pd.DataFrame(rows)


class TestShortcutAudit(unittest.TestCase):
    def test_feature_groups_partition(self):
        flat = [f for feats in FEATURE_GROUPS.values() for f in feats]
        self.assertEqual(len(flat), len(set(flat)))
        self.assertEqual(set(flat), set(FEATURE_NAMES))

    def test_rule_direction(self):
        self.assertEqual(rule_direction(np.array([1.0, 2.0]), np.array([5.0, 6.0])), "upper")
        self.assertEqual(rule_direction(np.array([5.0, 6.0]), np.array([1.0, 2.0])), "lower")
        self.assertEqual(rule_direction(np.array([1.0]), np.array([])), "upper")

    def test_simple_rule_transform_and_threshold(self):
        x = np.array([1.0, 2.0, 3.0])
        np.testing.assert_allclose(simple_rule_score(x, "upper"), x)
        np.testing.assert_allclose(simple_rule_score(x, "lower"), -x)
        self.assertAlmostEqual(simple_rule_threshold(x, 95.0), 2.9)

    def test_two_sided_rule_detects_both_tails(self):
        z = two_sided_rule_score(np.array([8.0, 10.0, 12.0, 20.0]), 10.0, 2.0)
        np.testing.assert_allclose(z, [1.0, 0.0, 1.0, 5.0])

    def test_time_disjoint_fraction_detects_overlap(self):
        df = pd.DataFrame({
            "capture_id": ["a", "a", "a"],
            "ts_start_ms": [0.0, 100.0, 200.0],
            "ts_end_ms": [50.0, 150.0, 260.0],
        })
        self.assertAlmostEqual(time_disjoint_fraction(df)["disjoint_fraction"], 1.0)
        df2 = pd.DataFrame({
            "capture_id": ["a", "a"],
            "ts_start_ms": [0.0, 40.0],
            "ts_end_ms": [50.0, 90.0],
        })
        self.assertAlmostEqual(time_disjoint_fraction(df2)["disjoint_fraction"], 0.0)

    def test_lag1_autocorrelation(self):
        df = _toy_windows(60)
        df["topic_len_mean"] = np.arange(len(df), dtype=float)
        df["retain_ratio"] = 0.0
        out = lag1_autocorrelation(df)
        per = out["per_capture"]["legit"]
        self.assertAlmostEqual(per["per_feature_lag1"]["topic_len_mean"], 1.0, places=5)
        self.assertEqual(per["per_feature_lag1"]["retain_ratio"], 0.0)
        self.assertTrue(np.isfinite(out["overall_mean_abs_lag1"]))

    def test_random_split_is_stratified_and_sized(self):
        df = _toy_windows(300)
        out = make_random_stratified_split(df, seed=42)
        counts = out["split"].value_counts().to_dict()
        self.assertEqual(counts["train"], 210)
        self.assertEqual(counts["test"], 90)
        for part in ("train", "test"):
            sub = out[out["split"] == part]
            self.assertGreater((sub["label"] == 1).sum(), 0)
            self.assertGreater((sub["label"] == 0).sum(), 0)

    def test_group_and_rule_rows_have_policy(self):
        from src.shortcut_audit import (group_ablation_rows, simple_rule_rows,
                                       two_sided_rule_rows)
        df = _toy_windows(300)
        rng = np.random.default_rng(1)
        split = np.array(["train"] * 210 + ["val"] * 45 + ["test"] * 45)
        df["split"] = split
        # separar ataques en test/val para que existan en todas las particiones
        df["label"] = 0
        df["attack_type"] = "benign"
        for part, idxs in [("train", df.index[:210]), ("val", df.index[210:255]),
                           ("test", df.index[255:])]:
            att = idxs[:6]
            df.loc[att, "label"] = 1
            df.loc[att, "attack_type"] = "flood"
            for f in FEATURE_NAMES:
                df.loc[att, f] = df.loc[att, f] + 100.0
        ga = group_ablation_rows(df, "toy")
        sr = simple_rule_rows(df, "toy")
        ts = two_sided_rule_rows(df, "toy")
        self.assertTrue(all("threshold_policy" in r for r in ga))
        self.assertTrue(all("threshold_policy" in r for r in sr))
        self.assertTrue(any(r["rule"] == "two_sided_abs_z_train_benign" for r in ts))
        self.assertTrue(all("roc_auc" in r for r in ts))
        self.assertTrue(any(r["experiment"] == "group_only" for r in ga))
        self.assertTrue(all("roc_auc" in r for r in sr))

    def test_maha_scores_detect_shift(self):
        rng = np.random.default_rng(0)
        Xtr = rng.normal(0, 1, (200, 4))
        Xva = rng.normal(0, 1, (50, 4))
        Xte = rng.normal(5, 1, (50, 4))
        s_va, s_te = _maha_scores(Xtr, Xva, Xte)
        self.assertGreater(s_te.mean(), s_va.mean() * 5)


if __name__ == "__main__":
    unittest.main()
