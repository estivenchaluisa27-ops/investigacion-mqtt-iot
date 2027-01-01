import unittest
from collections import Counter

import numpy as np
import pandas as pd

from src.fase1_v40_capture import (
    BLOCK_PREFIX,
    BLOCK_SEED,
    BLOCKS,
    DRIFT_BASELINE_WINDOWS,
    DRIFT_FEATURES,
    DRIFT_ROLL,
    profiles_for_block,
)
from src.fase1_v40_eval import (
    add_scores,
    calibrate,
    drift_floors,
    drift_window_score,
    evaluate_attack,
    evaluate_benign,
)


def _toy(n_clients=10, n_win=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_clients):
        base_rate = 1.0 + c * 0.1
        base_pay = 50.0 + c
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
                "foreign_namespace_share": 0.0,
                "publish_rate": float(base_rate + rng.normal(0, 0.02)),
                "payload_len_mean": float(base_pay + rng.normal(0, 0.2)),
            })
    return pd.DataFrame(rows)


class TestV40Capture(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(BLOCKS, ("cal10g", "cal10h", "val10", "attack_val11"))
        self.assertEqual(BLOCK_PREFIX, {"cal10g": "zn", "cal10h": "zo",
                                        "val10": "zp", "attack_val11": "cb"})
        self.assertEqual(BLOCK_SEED, {"cal10g": 20270115, "cal10h": 20270116,
                                      "val10": 20270117, "attack_val11": 20270118})
        self.assertEqual(DRIFT_BASELINE_WINDOWS, 12)
        self.assertEqual(DRIFT_FEATURES, ("publish_rate", "payload_len_mean"))
        self.assertEqual(DRIFT_ROLL, 4)

    def test_profiles(self):
        for b in ("cal10g", "cal10h", "val10"):
            self.assertEqual(len(profiles_for_block(b)), 64)
            self.assertTrue(all(p["role"] == "benign_base" for p in profiles_for_block(b)))
        p = profiles_for_block("attack_val11")
        roles = Counter(x["role"] for x in p)
        self.assertEqual(roles, {"attack": 48, "benign_matched": 12, "benign_base": 4})
        atk = Counter(x["ladder_variant"] for x in p if x["role"] == "attack")
        self.assertEqual(atk["L2-cond"], 16)
        self.assertEqual(sum(atk.values()), 48)


class TestV40Eval(unittest.TestCase):
    def test_drift_score_starts_after_baseline_plus_roll(self):
        d = _toy(4, 30, 1)
        fl = drift_floors(d)
        s = drift_window_score(d, fl)
        g = d[d["client_id"] == "c0"].sort_values("window_index")
        sc = s.loc[g.index].to_numpy()
        self.assertTrue(np.isnan(sc[:DRIFT_BASELINE_WINDOWS + DRIFT_ROLL - 1]).all())
        self.assertTrue(np.isfinite(sc[DRIFT_BASELINE_WINDOWS + DRIFT_ROLL - 1]))
        self.assertGreaterEqual(np.nanmin(sc), 0.0)

    def test_drift_detects_shift(self):
        d = _toy(6, 40, 2)
        fl = drift_floors(d)
        s = drift_window_score(d, fl)
        # Cliente 0 con deriva fuerte post-baseline
        g = d[d["client_id"] == "c0"].sort_values("window_index")
        post_idx = g.index[g["window_index"] >= 20]
        d.loc[post_idx, "publish_rate"] *= 1.4
        d.loc[post_idx, "payload_len_mean"] *= 1.06
        s2 = drift_window_score(d, fl)
        g2 = d[d["client_id"] == "c0"].sort_values("window_index")
        post_sc = s2.loc[g2.index[g2["window_index"] >= 24]].dropna()
        ben_sc = s2.loc[d[d["client_id"] != "c0"].index].dropna()
        self.assertGreater(post_sc.median(), ben_sc.quantile(0.99))

    def test_add_combined_and_evaluate(self):
        cal = _toy(20, 40, 3)
        val = _toy(20, 40, 4)
        atk = _toy(8, 40, 5)
        atk["role"] = "benign_matched"
        atk.loc[atk["client_id"].isin(["c0", "c1"]), "role"] = "attack"
        atk["ladder_variant"] = "L2-cond"
        atk["post_change"] = atk["role"] == "attack"
        atk["pre_change"] = ~atk["post_change"]
        atk["label"] = atk["post_change"].astype(int)
        meta = add_scores(cal, val, atk)
        self.assertIn("floors_publish_rate", meta)
        for d in (cal, val, atk):
            for c in ("u_cond", "u_seq", "u_drift", "u_comb"):
                self.assertTrue(((d[c] >= 0) & (d[c] <= 1.0 + 1e-12)).all())
        th = calibrate(cal)
        self.assertGreater(th["tau_comb"], 0.0)
        ev_val = evaluate_benign(val, th["tau_comb"])
        self.assertIn("fa", ev_val["alarm_total"])
        ev_atk = evaluate_attack(atk, th["tau_comb"])
        self.assertEqual(ev_atk["per_variant"]["L2-cond"]["n_attack_windows"], 80)
        self.assertIn("recall_total", ev_atk["per_variant"]["L2-cond"])


if __name__ == "__main__":
    unittest.main()
