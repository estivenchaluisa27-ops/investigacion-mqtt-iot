import math
import unittest

import numpy as np

from src.fase1_v35_tap_audit import (
    ALL_FEATURE_NAMES,
    ARTIFACT_FEATURE_NAMES,
    EXTENDED_FEATURE_NAMES,
    _pr_auc,
    _rank_auc,
    artifact_features,
    canonicalize_envelopes,
    extended_features,
)


def _env(topic, i, payload=20):
    return {
        "source_client": "c0",
        "topic": topic,
        "qos": i % 2,
        "retain": 1 if i % 5 == 0 else 0,
        "payload_len": payload + (i % 3),
        "ts": 1000.0 + 10.0 * i,
        "session_event": "publish",
    }


class TestV35TapAudit(unittest.TestCase):
    def test_feature_contract_counts(self):
        self.assertEqual(len(EXTENDED_FEATURE_NAMES), 31)
        self.assertEqual(len(ARTIFACT_FEATURE_NAMES), 3)
        self.assertEqual(len(ALL_FEATURE_NAMES), 12 + 31 + 3)

    def test_extended_is_invariant_to_topic_names(self):
        raw = [_env("lab/c0/t0" if i % 3 else "lab/c0/t1", i) for i in range(24)]
        canon = canonicalize_envelopes(raw)
        self.assertEqual({e["topic"] for e in canon}, {"T0", "T1"})
        a = extended_features(raw)
        b = extended_features(canon)
        self.assertEqual(set(a), set(EXTENDED_FEATURE_NAMES))
        for name in EXTENDED_FEATURE_NAMES:
            self.assertTrue(math.isfinite(float(a[name])), name)
            self.assertAlmostEqual(float(a[name]), float(b[name]), places=12,
                                   msg=name)

    def test_constant_topic_has_zero_transitions(self):
        raw = [_env("lab/c0/t0", i) for i in range(20)]
        f = extended_features(raw)
        self.assertEqual(f["distinct_topics_fraction"], 0.05)
        self.assertEqual(f["topic_transition_rate"], 0.0)
        self.assertEqual(f["topic_transition_entropy_norm"], 0.0)
        self.assertEqual(f["topic_repeat_run_max_frac"], 1.0)

    def test_artifact_suffix_shares(self):
        raw = [_env("lab/c0/c0" if i < 10 else "lab/c0/t1", i) for i in range(20)]
        art = artifact_features(raw, window_index=7)
        self.assertAlmostEqual(art["artifact_topic_suffix_c_share"], 0.5)
        self.assertAlmostEqual(art["artifact_topic_suffix_d_share"], 0.0)
        self.assertEqual(art["artifact_window_index"], 7.0)

    def test_rank_auc_and_pr_auc(self):
        y = np.array([0, 0, 1, 1])
        s = np.array([0.1, 0.2, 0.3, 0.4])
        self.assertAlmostEqual(_rank_auc(y, s), 1.0)
        self.assertAlmostEqual(_pr_auc(y, s), 1.0)
        self.assertAlmostEqual(_rank_auc(y, -s), 0.0)


if __name__ == "__main__":
    unittest.main()
