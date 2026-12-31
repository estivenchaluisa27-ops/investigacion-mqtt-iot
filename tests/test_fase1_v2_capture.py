import unittest
from collections import Counter

from src.fase1_v2_capture import (_benign_partition_profile, _final_post_profile,
                                  _final_profile, build_plan)


class TestFase1V2Capture(unittest.TestCase):
    def test_benign_plan_includes_authorized_subscriptions(self):
        p = _benign_partition_profile("train", 0, 42)
        plan = build_plan(p, 100, 42)
        subs = [e for e in plan if e["kind"] == "subscribe"]
        pubs = [e for e in plan if e["kind"] == "publish"]
        self.assertEqual(len(pubs), 100)
        self.assertEqual(len(subs), 3)  # cada 25 publishes, i>0
        self.assertTrue(all(not e["is_attack"] for e in plan))
        self.assertTrue(all(e["topic"].startswith("lab/tr000/") for e in subs))

    def test_final_kind_counts(self):
        counts = Counter(_final_profile(i, 42)["final_kind"] for i in range(64))
        self.assertEqual(counts["benign"], 32)
        self.assertEqual(counts["compromise_L2"], 16)
        self.assertEqual(counts["compromise_L1_sub"], 16)

    def test_l2_post_rotates_to_four_topics(self):
        p = _final_profile(32, 42)
        post = _final_post_profile(p)
        self.assertEqual(len(post["topics"]), 4)
        self.assertTrue(all("/c" in t for t in post["topics"]))
        self.assertEqual(post["base_ms"], p["base_ms"])

    def test_final_plan_attack_starts_after_pre(self):
        p = _final_profile(48, 42)  # compromise_L1_sub
        plan = build_plan(p, 1300, 42)
        pubs = [e for e in plan if e["kind"] == "publish"]
        subs = [e for e in plan if e["kind"] == "subscribe"]
        self.assertFalse(pubs[1199]["is_attack"])
        self.assertTrue(pubs[1200]["is_attack"])
        unauth = [e for e in subs if e["is_attack"]]
        self.assertGreater(len(unauth), 0)
        self.assertTrue(all(e["topic"] == "lab/ft000/t0" for e in unauth))

    def test_benign_final_never_attacks(self):
        p = _final_profile(0, 42)
        plan = build_plan(p, 100, 42)
        self.assertTrue(all(not e["is_attack"] for e in plan))

    def test_l2_topics_tres_y_prefijo_nuevo(self):
        p = _final_profile(32, 42, prefix="ga", l2_topics=3)
        self.assertEqual(p["client_id"], "ga032")
        post = _final_post_profile(p)
        self.assertEqual(len(post["topics"]), 3)
        self.assertEqual(post["topics"][0], "lab/ga032/c0")
        p1 = _final_profile(48, 42, prefix="ga", l2_topics=3)
        plan = build_plan(p1, 1300, 42)
        unauth = [e for e in plan if e["kind"] == "subscribe" and e["is_attack"]]
        self.assertTrue(unauth)
        self.assertTrue(all(e["topic"] == "lab/ga000/t0" for e in unauth))


if __name__ == "__main__":
    unittest.main()
