import unittest
from collections import Counter

from src.fase1_real_attacks import (FAMILIES, PER_FAMILY, VARIANTS,
                                    align_attack_flags, attack_profile,
                                    _publish_plan)


class TestFase1RealAttacks(unittest.TestCase):
    def test_profiles_cover_families_and_variants(self):
        counts = Counter()
        for i in range(len(FAMILIES) * PER_FAMILY):
            p = attack_profile(i, 42)
            counts[(p["family"], p["variant"])] += 1
            self.assertEqual(len(p["client_id"]), 5)
        for f in FAMILIES:
            for v in VARIANTS:
                self.assertEqual(counts[(f, v)], PER_FAMILY // 3)

    def test_flood_l2_burst_plan_has_attack_events(self):
        p = attack_profile(20, 42)  # flood L2
        self.assertEqual((p["family"], p["variant"]), ("flood", "L2"))
        plan = _publish_plan(p, 42)
        self.assertGreater(sum(e["is_attack"] for e in plan), 0)
        self.assertGreater(len(plan), 400)

    def test_subscribe_plan_attack_only_subscribes(self):
        p = attack_profile(60, 42)  # subscribe L0
        self.assertEqual(p["family"], "subscribe")
        plan = _publish_plan(p, 42)
        subs = [e for e in plan if e["kind"] == "subscribe"]
        pubs = [e for e in plan if e["kind"] == "publish"]
        self.assertGreater(len(subs), 0)
        self.assertTrue(all(e["is_attack"] for e in subs))
        self.assertTrue(all(not e["is_attack"] for e in pubs))

    def test_compromised_l2_has_four_topics(self):
        p = attack_profile(50, 42)
        self.assertEqual((p["family"], p["variant"]), ("compromised", "L2"))
        self.assertEqual(p["n_topics"], 4)

    def test_align_attack_flags_by_order(self):
        plan = [
            {"kind": "publish", "topic": "a", "qos": 0, "retain": 0,
             "payload_len": 3, "is_attack": False},
            {"kind": "subscribe", "topic": "b", "qos": 1, "retain": 0,
             "payload_len": 0, "is_attack": True},
        ]
        envs = [
            {"session_event": "publish", "topic": "a", "qos": 0,
             "retain": 0, "payload_len": 3},
            {"session_event": "subscribe", "topic": "b", "qos": 1,
             "retain": 0, "payload_len": 0},
        ]
        flags, mism = align_attack_flags(envs, plan)
        self.assertEqual(flags, [False, True])
        self.assertEqual(mism, 0)


if __name__ == "__main__":
    unittest.main()
