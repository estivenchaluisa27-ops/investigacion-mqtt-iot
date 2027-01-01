import unittest
from collections import Counter

import numpy as np
import pandas as pd

from src.fase1_v41_capture import (
    ATTACK_BLOCK,
    BLOCK_PREFIX,
    BLOCK_SEED,
    BLOCKS,
    CAL_BLOCKS,
    DRIFT_BASELINE_WINDOWS,
    DRIFT_CLIP,
    DRIFT_ROLL,
    VAL_BLOCK,
    profiles_for_block,
)
from src.fase1_v41_eval import (
    add_scores,
    calibrate,
    drift_scales,
    drift_window_score,
    evaluate_attack,
    evaluate_benign,
)


def _toy(n_clients=12, n_win=50, seed=0):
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
                "publish_rate": float(base_rate + rng.normal(0, 0.01)),
                "payload_len_mean": float(base_pay + rng.normal(0, 0.1)),
            })
    return pd.DataFrame(rows)


class TestV41Capture(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(CAL_BLOCKS, ("cal10i", "cal10j", "cal10k", "cal10l"))
        self.assertEqual(VAL_BLOCK, "val11")
        self.assertEqual(ATTACK_BLOCK, "attack_val12")
        self.assertEqual(len(BLOCKS), 6)
        self.assertEqual(BLOCK_PREFIX["cal10i"], "zq")
        self.assertEqual(BLOCK_PREFIX["attack_val12"], "cc")
        self.assertEqual(BLOCK_SEED["val11"], 20270123)
        self.assertEqual(DRIFT_BASELINE_WINDOWS, 20)
        self.assertEqual(DRIFT_CLIP, 4.0)
        self.assertEqual(DRIFT_ROLL, 4)

    def test_profiles(self):
        for b in (*CAL_BLOCKS, VAL_BLOCK):
            p = profiles_for_block(b)
            self.assertEqual(len(p), 64)
            self.assertTrue(all(x["role"] == "benign_base" for x in p))
        p = profiles_for_block(ATTACK_BLOCK)
        roles = Counter(x["role"] for x in p)
        self.assertEqual(roles, {"attack": 48, "benign_matched": 12, "benign_base": 4})
        atk = Counter(x["ladder_variant"] for x in p if x["role"] == "attack")
        self.assertEqual(atk["L2-cond"], 16)
        self.assertEqual(sum(atk.values()), 48)


class TestV41Eval(unittest.TestCase):
    def test_global_scales(self):
        d = _toy(6, 30, 1)
        sc = drift_scales(d)
        self.assertEqual(set(sc), {"publish_rate", "payload_len_mean"})
        self.assertTrue(all(np.isfinite(v) and v > 0 for v in sc.values()))

    def test_drift_score_starts_and_clips(self):
        d = _toy(6, 40, 2)
        sc = drift_scales(d)
        s = drift_window_score(d, sc)
        g = d[d["client_id"] == "c0"].sort_values("window_index")
        arr = s.loc[g.index].to_numpy()
        start = DRIFT_BASELINE_WINDOWS + DRIFT_ROLL - 1
        self.assertTrue(np.isnan(arr[:start]).all())
        self.assertTrue(np.isfinite(arr[start]))
        self.assertLessEqual(np.nanmax(arr), DRIFT_CLIP)

    def test_drift_detects_sustained_shift(self):
        d = _toy(8, 50, 3)
        sc = drift_scales(d)
        s0 = drift_window_score(d, sc)
        g = d[d["client_id"] == "c0"].sort_values("window_index")
        post_idx = g.index[g["window_index"] >= 20]
        d.loc[post_idx, "publish_rate"] *= 1.5
        d.loc[post_idx, "payload_len_mean"] *= 1.15
        s1 = drift_window_score(d, sc)
        post = s1.loc[g.index[g["window_index"] >= 26]].dropna()
        others = s1.loc[d[d["client_id"] != "c0"].index].dropna()
        self.assertGreater(post.median(), others.quantile(0.99))

    def test_pipeline(self):
        cal = _toy(24, 50, 4)
        val = _toy(24, 50, 5)
        atk = _toy(8, 50, 6)
        atk["role"] = "benign_matched"
        atk.loc[atk["client_id"].isin(["c0", "c1"]), "role"] = "attack"
        atk["ladder_variant"] = "L2-cond"
        atk["post_change"] = atk["role"] == "attack"
        atk["pre_change"] = ~atk["post_change"]
        atk["label"] = atk["post_change"].astype(int)
        meta = add_scores(cal, val, atk)
        self.assertIn("scale_publish_rate", meta)
        for d in (cal, val, atk):
            for c in ("u_cond", "u_seq", "u_drift", "u_comb"):
                self.assertTrue(((d[c] >= 0) & (d[c] <= 1.0 + 1e-12)).all())
        th = calibrate(cal)
        self.assertIn("tau_comb", th)
        ev = evaluate_benign(val, th["tau_comb"])
        self.assertIn("alarm_total", ev)
        ev_a = evaluate_attack(atk, th["tau_comb"])
        self.assertEqual(ev_a["per_variant"]["L2-cond"]["n_attack_windows"], 100)


if __name__ == "__main__":
    unittest.main()
