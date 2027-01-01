import unittest
from collections import Counter

import numpy as np
import pandas as pd

from src.fase1_v39_capture import (
    BLOCK_PREFIX,
    BLOCK_SEED,
    BLOCKS,
    profiles_for_block,
)
from src.fase1_v39_eval import (
    DETECTORS,
    add_combined_scores,
    calibrate,
    evaluate_attack,
    evaluate_benign,
)


def _toy(n_clients=6, n_win=20, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_clients):
        for w in range(n_win):
            rows.append({
                "client_id": f"c{c}",
                "window_index": w,
                "window_start_ms": w * 6000,
                "window_end_ms": w * 6000 + 5900,
                "role": "benign_base",
                "ladder_variant": "benign-base",
                "label": 0,
                "post_change": w >= n_win // 2,
                "pre_change": w < n_win // 2,
                "payload_topic_eta2": float(rng.random()),
                "topic_repeat_run_mean_frac": float(rng.random()),
                "drift_delta_score": np.nan,
                "foreign_namespace_share": 0.0,
                "publish_rate": float(rng.random()),
                "payload_len_mean": float(rng.random()),
            })
    return pd.DataFrame(rows)


class TestV39Capture(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(BLOCKS, ("cal10e", "cal10f", "val9", "attack_val10"))
        self.assertEqual(BLOCK_PREFIX, {"cal10e": "zk", "cal10f": "zl",
                                        "val9": "zm", "attack_val10": "ca"})
        self.assertEqual(BLOCK_SEED, {"cal10e": 20270111, "cal10f": 20270112,
                                      "val9": 20270113, "attack_val10": 20270114})

    def test_profiles(self):
        for b in ("cal10e", "cal10f", "val9"):
            p = profiles_for_block(b)
            self.assertEqual(len(p), 64)
            self.assertTrue(all(x["role"] == "benign_base" for x in p))
        p = profiles_for_block("attack_val10")
        roles = Counter(x["role"] for x in p)
        self.assertEqual(roles, {"attack": 48, "benign_matched": 12, "benign_base": 4})
        atk = Counter(x["ladder_variant"] for x in p if x["role"] == "attack")
        self.assertEqual(atk["L2-cond"], 16)
        self.assertEqual(sum(atk.values()), 48)


class TestV39Eval(unittest.TestCase):
    def test_combined_transform_bounds(self):
        cal = _toy(8, 30, 1)
        val = _toy(4, 30, 2)
        meta = add_combined_scores(cal, val)
        self.assertEqual(set(meta), set(DETECTORS))
        for name in ("u_cond", "u_seq", "u_drift"):
            self.assertTrue(((cal[name] >= 0) & (cal[name] <= 1)).all())
            self.assertTrue(((val[name] >= 0) & (val[name] <= 1)).all())
        self.assertTrue(np.allclose(cal["u_comb"],
                                    cal[["u_cond", "u_seq", "u_drift"]].max(axis=1)))
        # primeras 3 ventanas sin roll => u_cond == 0
        first = cal[cal["window_index"] < 3]
        self.assertTrue((first["u_cond"] == 0).all())

    def test_calibrate_and_evaluate(self):
        cal = _toy(20, 40, 3)
        val = _toy(20, 40, 4)
        _ = add_combined_scores(cal, val)
        th = calibrate(cal)
        self.assertGreater(th["tau_comb"], 0.0)
        self.assertLessEqual(th["tau_comb"], 1.0 + 1e-9)
        ev = evaluate_benign(val, th["tau_comb"])
        self.assertIn("alarm_total", ev)
        self.assertGreaterEqual(ev["alarm_total"]["fa"], 0)

    def test_attack_recall_struct(self):
        cal = _toy(20, 40, 5)
        atk = _toy(8, 40, 6)
        atk["role"] = "benign_matched"
        atk.loc[atk["client_id"].isin(["c0", "c1"]), "role"] = "attack"
        atk["ladder_variant"] = "L2-cond"
        atk["post_change"] = atk["role"] == "attack"
        atk["label"] = atk["post_change"].astype(int)
        # cond ataque alto
        atk.loc[atk["role"] == "attack", "payload_topic_eta2"] = 0.99
        atk.loc[atk["role"] == "attack", "topic_repeat_run_mean_frac"] = 0.99
        _ = add_combined_scores(cal, atk)
        th = calibrate(cal)
        ev = evaluate_attack(atk, th["tau_comb"], n_boot=10)
        self.assertIn("L2-cond", ev["per_variant"])
        self.assertEqual(ev["per_variant"]["L2-cond"]["n_attack_windows"], 80)
        self.assertGreaterEqual(ev["global"]["recall_total"], 0.0)


if __name__ == "__main__":
    unittest.main()
