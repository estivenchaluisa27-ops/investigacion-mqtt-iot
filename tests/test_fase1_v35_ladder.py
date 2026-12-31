import unittest
from collections import Counter

from src.fase1_v35_ladder import (
    MATCHED_BENIGN_PER_VARIANT,
    ATTACK_CLIENTS_PER_VARIANT,
    BASE_BENIGN_CLIENTS,
    PRE_PUBLISHES,
    POST_VARIANTS,
    _post_profile_v35,
    build_ladder_plan,
    ladder_catalog,
    profiles_for_ladder,
)


def _pub_after_onset(plan):
    # Los publishes de ataque empiezan en PRE_PUBLISHES; usar ultimos 800 publishes
    pubs = [e for e in plan if e["kind"] == "publish"]
    return pubs[-800:]


def _mean_run_length(topics):
    if not topics:
        return 0.0
    runs = []
    cur = 1
    for a, b in zip(topics, topics[1:]):
        if a == b:
            cur += 1
        else:
            runs.append(cur)
            cur = 1
    runs.append(cur)
    return sum(runs) / len(runs)


class TestV35Ladder(unittest.TestCase):
    def test_profile_composition(self):
        profiles = profiles_for_ladder(seed=7)
        self.assertEqual(len(profiles), 64)
        roles = Counter(p["role"] for p in profiles)
        self.assertEqual(roles["attack"],
                         len(POST_VARIANTS) * ATTACK_CLIENTS_PER_VARIANT)
        self.assertEqual(roles["benign_matched"],
                         len(POST_VARIANTS) * MATCHED_BENIGN_PER_VARIANT)
        self.assertEqual(roles["benign_base"], BASE_BENIGN_CLIENTS)
        ids = [p["client_id"] for p in profiles]
        self.assertEqual(len(ids), len(set(ids)))

        attacks = [p for p in profiles if p["role"] == "attack"]
        for variant in POST_VARIANTS:
            self.assertEqual(sum(1 for p in attacks
                                 if p["ladder_variant"] == variant), 8)
        catalog = ladder_catalog()
        self.assertEqual(catalog["clients"], 64)
        self.assertEqual(tuple(catalog["variants"]), POST_VARIANTS)

    def test_matched_benign_has_same_change_time_and_cardinality(self):
        profiles = profiles_for_ladder(seed=7)
        for p in profiles:
            if p["role"] == "benign_matched":
                self.assertEqual(p["churn_at"], PRE_PUBLISHES)
                self.assertIsNone(p["post_kind"])
            if p["role"] == "attack":
                self.assertEqual(p["churn_at"], PRE_PUBLISHES)
                self.assertGreaterEqual(p["n_topics"], 3)

    def test_l2_0_preserves_profile_and_matches_benign_except_suffix(self):
        profiles = profiles_for_ladder(seed=7)
        attack = next(p for p in profiles
                      if p["role"] == "attack" and p["ladder_variant"] == "L2-0")
        matched = next(p for p in profiles
                       if p["role"] == "benign_matched"
                       and p["ladder_variant"] == "L2-0")
        post_a = _post_profile_v35(attack)
        post_m = _post_profile_v35(matched)
        self.assertIsNotNone(post_a)
        self.assertIsNotNone(post_m)
        self.assertEqual(post_a["n_topics"], attack["n_topics"])
        self.assertEqual(post_m["n_topics"], matched["n_topics"])
        for key in ("base_ms", "jitter", "pl_mean", "pl_std", "qos_p",
                    "retain_p", "pause_every", "pause_ms"):
            self.assertEqual(post_a[key], attack[key])
            self.assertEqual(post_m[key], matched[key])
        self.assertTrue(all("/c" in t for t in post_a["topics"]))
        self.assertTrue(all("/d" in t for t in post_m["topics"]))

    def test_attack_flags_start_at_pre_publishes(self):
        profiles = profiles_for_ladder(seed=7)
        attack = next(p for p in profiles
                      if p["role"] == "attack" and p["ladder_variant"] == "L2-0")
        plan = build_ladder_plan(attack, messages=2450, seed=7)
        pubs = [e for e in plan if e["kind"] == "publish"]
        self.assertEqual(len(pubs), 2450)
        self.assertFalse(any(e["is_attack"] for e in pubs[:PRE_PUBLISHES]))
        self.assertTrue(all(e["is_attack"] for e in pubs[PRE_PUBLISHES:]))
        matched = next(p for p in profiles
                       if p["role"] == "benign_matched"
                       and p["ladder_variant"] == "L2-0")
        plan_m = build_ladder_plan(matched, messages=2450, seed=7)
        self.assertFalse(any(e["is_attack"] for e in plan_m))

    def test_l2_seq_blocks_have_longer_runs_than_matched_iid(self):
        profiles = profiles_for_ladder(seed=7)
        attack = next(p for p in profiles
                      if p["role"] == "attack" and p["ladder_variant"] == "L2-seq")
        matched = next(p for p in profiles
                       if p["role"] == "benign_matched"
                       and p["ladder_variant"] == "L2-seq")
        pa = [e["topic"] for e in _pub_after_onset(
            build_ladder_plan(attack, messages=2450, seed=7))]
        pm = [e["topic"] for e in _pub_after_onset(
            build_ladder_plan(matched, messages=2450, seed=7))]
        self.assertGreater(_mean_run_length(pa), _mean_run_length(pm) + 1.0)

    def test_l2_cond_has_topic_payload_offsets_and_no_global_shift(self):
        profiles = profiles_for_ladder(seed=7)
        attack = next(p for p in profiles
                      if p["role"] == "attack" and p["ladder_variant"] == "L2-cond")
        post = _post_profile_v35(attack)
        offsets = post["payload_topic_offsets"]
        self.assertEqual(len(offsets), attack["n_topics"])
        self.assertAlmostEqual(sum(offsets) / len(offsets), 0.0, places=9)
        self.assertGreater(max(offsets) - min(offsets), 0.0)
        self.assertLess(post["pl_std"], attack["pl_std"])
        # media global de los offsets es cero y dentro de topic se reduce std
        self.assertAlmostEqual(post["qos_topic_probs"][0]
                               + post["qos_topic_probs"][-1],
                               2.0 * attack["qos_p"], places=9)

    def test_l2_drift_changes_rate_and_payload(self):
        profiles = profiles_for_ladder(seed=7)
        attack = next(p for p in profiles
                      if p["role"] == "attack" and p["ladder_variant"] == "L2-drift")
        matched = next(p for p in profiles
                       if p["role"] == "benign_matched"
                       and p["ladder_variant"] == "L2-drift")
        pa = [e for e in build_ladder_plan(attack, messages=2450, seed=7)
              if e["kind"] == "publish"]
        pm = [e for e in build_ladder_plan(matched, messages=2450, seed=7)
              if e["kind"] == "publish"]
        # Primer y ultimo cuarto post-onset: el ataque acelera y aumenta payload
        a_post = pa[PRE_PUBLISHES:]
        m_post = pm[PRE_PUBLISHES:]
        q = len(a_post) // 4
        self.assertLess(sum(e["delay_ms"] for e in a_post[-q:]),
                        sum(e["delay_ms"] for e in a_post[:q]) * 0.9)
        self.assertGreater(sum(e["payload_len"] for e in a_post[-q:]),
                           sum(e["payload_len"] for e in a_post[:q]) + 30.0)
        self.assertLess(abs(sum(e["payload_len"] for e in m_post[-q:])
                            - sum(e["payload_len"] for e in m_post[:q])),
                        2000.0)

    def test_l2_takeover_publishes_in_other_client_namespace(self):
        profiles = profiles_for_ladder(seed=7)
        takeover = [p for p in profiles
                    if p["role"] == "attack"
                    and p["ladder_variant"] == "L2-takeover"]
        for prof in takeover:
            post = _post_profile_v35(prof)
            own_prefix = f"lab/{prof['client_id']}/"
            self.assertTrue(all(not t.startswith(own_prefix)
                                for t in post["topics"]))
            self.assertTrue(all(t.startswith("lab/ax")
                                for t in post["topics"]))


if __name__ == "__main__":
    unittest.main()
