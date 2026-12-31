import unittest
from collections import Counter

from src.fase1_v34_capture import (
    _post_profile,
    build_plan_v34,
    profiles_for,
)


class TestV34Capture(unittest.TestCase):
    def test_benign_profiles_have_three_or_more_topics(self):
        for block in ("val7_near", "val7_shift"):
            profiles = profiles_for(block, seed=7)
            self.assertEqual(len(profiles), 64)
            for p in profiles:
                self.assertGreaterEqual(p["n_topics"], 3)
                self.assertEqual(len(p["topics"]), p["n_topics"])
                self.assertEqual(p["final_kind"], "benign")
                self.assertTrue(p["benign_subscribe"])
                self.assertIsNotNone(p["churn_at"])

    def test_attack_block_composition(self):
        profiles = profiles_for("attack_val6", seed=7)
        counts = Counter(p["final_kind"] for p in profiles)
        self.assertEqual(counts["benign"], 32)
        self.assertEqual(counts["compromise_L2"], 16)
        self.assertEqual(counts["compromise_L1_sub"], 16)
        self.assertTrue(all(p["n_topics"] >= 3 for p in profiles))

    def test_l2_is_in_support_same_cardinality_and_profile(self):
        profiles = [p for p in profiles_for("attack_val6", seed=7)
                    if p["final_kind"] == "compromise_L2"]
        for p in profiles:
            post = _post_profile(p)
            self.assertIsNotNone(post)
            self.assertEqual(post["n_topics"], p["n_topics"])
            for key in ("base_ms", "jitter", "pl_mean", "pl_std",
                        "qos_p", "retain_p", "pause_every", "pause_ms"):
                self.assertEqual(post[key], p[key])
            self.assertTrue(all("/c" in t for t in post["topics"]))

    def test_benign_churn_does_not_mark_attack(self):
        p = profiles_for("val7_near", seed=7)[0]
        plan = build_plan_v34(p, messages=1600, seed=7)
        self.assertEqual(sum(1 for e in plan if e["kind"] == "publish"), 1600)
        self.assertFalse(any(e["is_attack"] for e in plan))
        published_topics = {e["topic"] for e in plan if e["kind"] == "publish"}
        self.assertTrue(any("/t" in t for t in published_topics))
        self.assertTrue(any("/d" in t for t in published_topics))

    def test_l1_has_unauthorized_subscribe_and_attack_onset(self):
        profiles = [p for p in profiles_for("attack_val6", seed=7)
                    if p["final_kind"] == "compromise_L1_sub"]
        p = profiles[0]
        plan = build_plan_v34(p, messages=2450, seed=7)
        unauth = [e for e in plan if e["kind"] == "subscribe"
                  and e["topic"] == p["unauth_target"]]
        self.assertGreater(len(unauth), 0)
        self.assertTrue(all(e["is_attack"] for e in unauth))
        attack_subs = [e for e in plan if e["kind"] == "subscribe"
                       and e["is_attack"]]
        self.assertEqual(len(attack_subs), len(unauth))
        # Before onset no event is attack.
        self.assertFalse(any(e["is_attack"] for e in plan[:1200]))
        self.assertTrue(any(e["is_attack"] for e in plan[1200:]))

    def test_l2_subscribes_are_authorized_and_attack_after_onset(self):
        profiles = [p for p in profiles_for("attack_val6", seed=7)
                    if p["final_kind"] == "compromise_L2"]
        p = profiles[0]
        plan = build_plan_v34(p, messages=2450, seed=7)
        self.assertFalse(any(e["kind"] == "subscribe"
                             and e["topic"] == p["unauth_target"]
                             for e in plan))
        self.assertFalse(any(e["is_attack"] for e in plan[:1200]))
        self.assertTrue(any(e["is_attack"] for e in plan[1200:]))


if __name__ == "__main__":
    unittest.main()
