import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.fase1_v2_attack_val3_eval import (
    METHODS,
    evaluate,
    load_frozen_thresholds,
)


class TestFase1V2AttackVal3Eval(unittest.TestCase):
    def _df(self):
        # 1 h benigna total (2 ventanas x 1800 s) y 4 ventanas de ataque.
        return pd.DataFrame({
            "client_id": ["c1", "c1", "c1", "c1", "c2", "c2"],
            "label": [0, 0, 1, 1, 1, 1],
            "final_kind": ["benign", "benign", "compromise_L2",
                           "compromise_L2", "compromise_L1_sub",
                           "compromise_L1_sub"],
            "window_start_ms": [0.0, 1800000.0, 3600000.0, 5400000.0,
                                0.0, 1800000.0],
            "window_end_ms": [1800000.0, 3600000.0, 5400000.0, 7200000.0,
                              1800000.0, 3600000.0],
        })

    def test_load_frozen_thresholds_and_missing(self):
        rows = [{"cal_source": "cal_near", "target_fa_per_hour": 1.0,
                 "method": m, "seed": s, "threshold": 1.0 + s}
                for m in METHODS for s in (42, 43, 44)]
        rows.append({"cal_source": "cal_near", "target_fa_per_hour": 1.0,
                     "method": "ae12", "seed": 42, "threshold": 999.0})
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "t.csv"
            pd.DataFrame(rows).to_csv(p, index=False)
            th = load_frozen_thresholds(p)
            self.assertEqual(th[("ae12", 42)], 999.0)
            self.assertEqual(len(th), 9)
            with self.assertRaises(ValueError):
                load_frozen_thresholds(p, cal_source="no_existe")

    def test_evaluate_fixed_threshold_metrics_and_criteria(self):
        df = self._df()
        seeds = [42]
        th = {(m, 42): 0.5 for m in METHODS}
        # AE12: benignos 0.0, ataques 1.0 -> recall 1.0 y 0 FA.
        # AE11: benignos 0.0, ataques 0.0 -> recall 0.0.
        # max|z|: benignos 0.0, ataques 0.0 -> recall 0.0.
        scores = {
            ("ae12", 42): np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0]),
            ("ae11_nopayload", 42): np.zeros(6),
            ("max_abs_z_12", 42): np.zeros(6),
        }
        res = evaluate(df, th, scores, seeds=seeds)
        s = res["summary"].set_index("method")
        self.assertAlmostEqual(s.loc["ae12", "recall_global_mean"], 1.0)
        self.assertAlmostEqual(s.loc["ae12", "recall_L2_mean"], 1.0)
        self.assertAlmostEqual(s.loc["ae12", "recall_L1_sub_mean"], 1.0)
        self.assertAlmostEqual(s.loc["ae12", "fa_per_hour_mean"], 0.0)
        self.assertAlmostEqual(s.loc["ae12", "benign_hours"], 1.0)
        self.assertEqual(res["meta"]["n_attack"], 4)
        self.assertEqual(res["meta"]["attack_by_kind"]["compromise_L2"], 2)
        self.assertTrue(res["criteria"]["fa_control_ok_all_methods"])
        self.assertTrue(res["criteria"][
            "superiority_ae_global_5pp_ci_excludes_0"]["ae12_vs_max_abs_z_12"])
        self.assertFalse(res["criteria"][
            "superiority_ae_global_5pp_ci_excludes_0"]["ae11_nopayload_vs_max_abs_z_12"])

    def test_false_alarm_budget_fails_criteria(self):
        df = self._df()
        th = {(m, 42): 0.5 for m in METHODS}
        scores = {("ae12", 42): np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0]),
                  ("ae11_nopayload", 42): np.zeros(6),
                  ("max_abs_z_12", 42): np.zeros(6)}
        res = evaluate(df, th, scores, seeds=[42])
        s = res["summary"].set_index("method")
        self.assertAlmostEqual(s.loc["ae12", "false_alarms_mean"], 2.0)
        self.assertAlmostEqual(s.loc["ae12", "fa_per_hour_mean"], 2.0)
        self.assertFalse(res["criteria"]["fa_control_ok_all_methods"])
        self.assertFalse(res["criteria"][
            "superiority_ae_global_5pp_ci_excludes_0"]["ae12_vs_max_abs_z_12"])


if __name__ == "__main__":
    unittest.main()
