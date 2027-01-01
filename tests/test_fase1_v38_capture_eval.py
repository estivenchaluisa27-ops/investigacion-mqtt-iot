import unittest
from collections import Counter

import numpy as np
import pandas as pd

from src.fase1_v38_capture import (
    BLOCK_PREFIX,
    BLOCK_SEED,
    BLOCKS,
    MESSAGES_20H,
    ROLL_WINDOW,
    attack_profiles,
    profiles_for_block,
)
from src.fase1_v38_eval import rolling_score


class TestV38Capture(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(MESSAGES_20H, 4800)
        self.assertEqual(ROLL_WINDOW, 4)
        self.assertEqual(BLOCKS, ("cal10c", "cal10d", "attack_val9"))
        self.assertEqual(BLOCK_PREFIX, {"cal10c": "zf", "cal10d": "zg", "attack_val9": "az"})
        self.assertEqual(BLOCK_SEED, {"cal10c": 20270108, "cal10d": 20270109,
                                      "attack_val9": 20270110})

    def test_profile_counts(self):
        for b in ("cal10c", "cal10d"):
            profs = profiles_for_block(b)
            self.assertEqual(len(profs), 64)
            self.assertTrue(all(p["role"] == "benign_base" for p in profs))
        profs = profiles_for_block("attack_val9")
        self.assertEqual(len(profs), 64)
        self.assertEqual(len({p["client_id"] for p in profs}), 64)
        roles = Counter(p["role"] for p in profs)
        self.assertEqual(roles, {"attack": 48, "benign_matched": 12, "benign_base": 4})
        atk = Counter(p["ladder_variant"] for p in profs if p["role"] == "attack")
        self.assertEqual(atk, {"L2-0": 8, "L2-seq": 8, "L2-cond": 16,
                               "L2-drift": 8, "L2-takeover": 8})

    def test_takeover_target(self):
        for p in attack_profiles("az", 20270110):
            if p["role"] == "attack" and p["ladder_variant"] == "L2-takeover":
                self.assertEqual(p["target_client_id"], "az000")
                self.assertNotEqual(p["client_id"], "az000")


class TestV38Rolling(unittest.TestCase):
    def test_rolling_per_client_order_and_gaps(self):
        df = pd.DataFrame({
            "client_id": ["a"] * 8 + ["b"] * 4,
            "window_index": [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3],
            "payload_topic_eta2": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
                                   10.0, 20.0, 30.0, 40.0],
        })
        s = rolling_score(df, "payload_topic_eta2", 4)
        self.assertTrue(np.isnan(s.iloc[0]))
        self.assertAlmostEqual(s.iloc[3], 2.5)
        self.assertAlmostEqual(s.iloc[7], 6.5)
        self.assertTrue(np.isnan(s.iloc[8]))
        self.assertAlmostEqual(s.iloc[11], 25.0)

    def test_rolling_k2(self):
        df = pd.DataFrame({"client_id": ["a"] * 3, "window_index": [0, 1, 2],
                           "x": [1.0, 3.0, 5.0]})
        s = rolling_score(df, "x", 2)
        self.assertTrue(np.isnan(s.iloc[0]))
        self.assertAlmostEqual(s.iloc[1], 2.0)
        self.assertAlmostEqual(s.iloc[2], 4.0)


if __name__ == "__main__":
    unittest.main()
