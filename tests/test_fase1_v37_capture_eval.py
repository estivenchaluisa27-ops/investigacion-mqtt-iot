import unittest

import numpy as np
import pandas as pd

from src.fase1_v35_ladder import POST_VARIANTS
from src.fase1_v37_capture import (
    BLOCK_PREFIX,
    BLOCK_SEED,
    BLOCKS,
    MESSAGES_20H,
    attack_profiles,
    benign_profiles,
    profiles_for_block,
)
from src.fase1_v37_eval import (
    CHANGE_PUBLISH_INDEX,
    TARGET_FA_PER_HOUR,
    _foreign_share,
    drift_delta_scores,
)


class TestV37Capture(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(MESSAGES_20H, 4800)
        self.assertEqual(BLOCKS, ("cal10a", "cal10b", "attack_val8"))
        self.assertEqual(CHANGE_PUBLISH_INDEX, 1200)
        self.assertEqual(TARGET_FA_PER_HOUR, 1.0)
        self.assertEqual(len(set(BLOCK_PREFIX.values())), 3)
        self.assertEqual(len(set(BLOCK_SEED.values())), 3)
        for p in BLOCK_PREFIX.values():
            self.assertEqual(len(p), 2)
        self.assertEqual(BLOCK_PREFIX["cal10a"], "zc")
        self.assertEqual(BLOCK_PREFIX["cal10b"], "zd")
        self.assertEqual(BLOCK_PREFIX["attack_val8"], "ay")

    def test_profiles_counts_and_roles(self):
        for b in ("cal10a", "cal10b"):
            profs = profiles_for_block(b)
            self.assertEqual(len(profs), 64)
            self.assertEqual(len({p["client_id"] for p in profs}), 64)
            self.assertTrue(all(p["role"] == "benign_base" for p in profs))
            self.assertTrue(all(p["client_id"].startswith(BLOCK_PREFIX[b]) for p in profs))
        profs = profiles_for_block("attack_val8")
        self.assertEqual(len(profs), 64)
        roles = pd.Series([p["role"] for p in profs]).value_counts().to_dict()
        self.assertEqual(roles, {"attack": 40, "benign_matched": 20, "benign_base": 4})
        variants = {p["ladder_variant"] for p in profs if p["role"] == "attack"}
        self.assertEqual(variants, set(POST_VARIANTS))
        self.assertTrue(all(p["client_id"].startswith("ay") for p in profs))

    def test_takeover_targets_foreign_namespace(self):
        profs = attack_profiles("ay", 20270107)
        owners = {p["client_id"] for p in profs}
        for p in profs:
            if p["role"] == "attack" and p.get("ladder_variant") == "L2-takeover":
                self.assertIn(p["target_client_id"], owners)
                self.assertNotEqual(p["target_client_id"], p["client_id"])

    def test_benign_profiles_deterministic(self):
        a = benign_profiles("zc", 20270105)
        b = benign_profiles("zc", 20270105)
        self.assertEqual([p["topics"] for p in a], [p["topics"] for p in b])
        self.assertEqual([p["churn_at"] for p in a], [p["churn_at"] for p in b])


class TestV37EvalHelpers(unittest.TestCase):
    def test_foreign_share(self):
        envs = [
            {"session_event": "publish", "topic": "lab/zc000/t0"},
            {"session_event": "publish", "topic": "lab/zc000/t1"},
            {"session_event": "subscribe", "topic": "lab/other/t0"},
        ]
        self.assertEqual(_foreign_share(envs, "zc000"), 0.0)
        envs.append({"session_event": "publish", "topic": "lab/zc001/t0"})
        self.assertAlmostEqual(_foreign_share(envs, "zc000"), 1.0 / 3.0)
        self.assertEqual(_foreign_share([], "zc000"), 0.0)

    def test_drift_delta_scores(self):
        rows = []
        noise = [0.0, 0.2, 0.0, 0.2, 0.2, 0.2, 0.0, 0.2, 0.0, 0.2]
        for cid, shift in (("a", 0.0), ("b", 5.0)):
            for i in range(10):
                pre = i < 5
                rows.append({
                    "client_id": cid,
                    "pre_change": pre,
                    "post_change": not pre,
                    "publish_rate": 10.0 + (shift if not pre else 0.0) + noise[i],
                    "payload_len_mean": 20.0 + (shift if not pre else 0.0) + noise[i],
                })
        df = pd.DataFrame(rows)
        s = drift_delta_scores(df).groupby(df["client_id"]).first()
        self.assertAlmostEqual(float(s["a"]), 0.0, places=6)
        self.assertGreater(float(s["b"]), 0.5)
        self.assertTrue(np.isfinite(s.to_numpy()).all())


if __name__ == "__main__":
    unittest.main()
