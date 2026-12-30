import unittest

import numpy as np
import pandas as pd

from src.baseline import (_metrics, audit_temporal_purge, make_grouped_split,
                          make_temporal_split)
from src.features import FEATURE_NAMES


def _toy_df(n=300):
    start = pd.Timestamp("2020-05-01", tz="UTC").value // 10**6
    ts = start + np.arange(n) * 3600 * 1000
    rows = []
    for i in range(n):
        row = {f: float(i + j) for j, f in enumerate(FEATURE_NAMES)}
        row.update({
            "window_id": f"w{i}", "capture_id": "legit", "scenario_id": "legit",
            "client_id": "c", "n_clients": 1, "timestamp": float(ts[i]),
            "ts_start_ms": float(ts[i]), "ts_end_ms": float(ts[i] + 1),
            "label": 1 if i % 50 == 0 and i > 0 else 0,
            "attack_type": "flood" if i % 50 == 0 and i > 0 else "benign",
            "n_messages": 50,
        })
        rows.append(row)
    return pd.DataFrame(rows)


class TestBaselineSplits(unittest.TestCase):
    def test_temporal_purge_and_counts(self):
        df = _toy_df(1000)
        out, man = make_temporal_split(df)
        self.assertEqual(set(out["split"]), {"train", "val", "test"})
        self.assertEqual(man["purge_windows"], 50)
        self.assertEqual(out[out["split"] == "train"].shape[0], int(len(df) * 0.70))
        self.assertLess(len(out), len(df))

    def test_grouped_groups_disjoint(self):
        df = _toy_df(600)
        out, man = make_grouped_split(df)
        groups = {s: set(out.loc[out["split"] == s, "group"]) for s in ("train", "val", "test")}
        self.assertFalse(groups["train"] & groups["test"])
        self.assertFalse(groups["train"] & groups["val"])
        self.assertFalse(groups["val"] & groups["test"])
        self.assertIn("groups", man)

    def test_metrics_recall_benign_is_finite(self):
        y = np.array([0, 0, 1, 1])
        s = np.array([0.1, 0.2, 0.8, 0.9])
        at = np.array(["benign", "benign", "flood", "flood"])
        m = _metrics(y, s, 0.5, at)
        self.assertAlmostEqual(m["recall_benign"], 1.0)
        self.assertAlmostEqual(m["recall_attack"], 1.0)
        self.assertAlmostEqual(m["fpr"], 0.0)
        self.assertEqual(m["tn"], 2)
        self.assertEqual(m["tp"], 2)
        self.assertAlmostEqual(m["precision_attack"], 1.0)
        self.assertAlmostEqual(m["f1_attack"], 1.0)

    def test_audit_temporal_reports_100_purged(self):
        df = _toy_df(1000)
        audit = audit_temporal_purge(df)
        self.assertTrue(audit["missing_equals_purge"])
        self.assertEqual(audit["missing_windows"], 100)
        self.assertEqual(audit["total_dropped"], 100)
        self.assertEqual(len(audit["dropped"]), 2)
        self.assertEqual(audit["dropped"][0]["count"], 50)
        self.assertEqual(audit["dropped"][1]["count"], 50)


if __name__ == "__main__":
    unittest.main()
