import unittest

import numpy as np

from src.fase1_v32_features_v2 import V2_FEATURES, window_v2_features


class TestFeaturesV2(unittest.TestCase):
    def _win(self):
        return [
            {"topic": "a", "qos": 0, "retain": 0, "payload_len": 10,
             "ts": 0, "session_event": "publish"},
            {"topic": "b", "qos": 0, "retain": 0, "payload_len": 30,
             "ts": 250, "session_event": "publish"},
            {"topic": "a", "qos": 1, "retain": 0, "payload_len": 20,
             "ts": 500, "session_event": "publish"},
            {"topic": "c", "qos": 1, "retain": 0, "payload_len": 40,
             "ts": 750, "session_event": "publish"},
            {"topic": "z", "qos": 0, "retain": 0, "payload_len": 0,
             "ts": 1000, "session_event": "subscribe"},
        ]

    def test_names_and_values(self):
        vec = window_v2_features(self._win(), {"a", "b"})
        self.assertEqual(len(vec), len(V2_FEATURES))
        vals = dict(zip(V2_FEATURES, vec))
        self.assertAlmostEqual(vals["dominant_topic_share"], 0.5)
        self.assertAlmostEqual(vals["topic_switch_rate"], 1.0)
        self.assertAlmostEqual(vals["topic_run_mean"], 1.0)
        self.assertAlmostEqual(vals["payload_std_within_topics"], 5.0)
        self.assertAlmostEqual(vals["qos_std_within_topics"], 0.5)
        self.assertAlmostEqual(vals["per_topic_rate_max"], 2.0)
        self.assertAlmostEqual(vals["per_topic_rate_std"],
                               float(np.std([2.0, 1.0, 1.0])))
        self.assertAlmostEqual(vals["novel_topic_share"], 0.25)
        self.assertAlmostEqual(vals["subscribe_novel_share"], 1.0)

    def test_empty_publishes(self):
        vec = window_v2_features([
            {"topic": "z", "qos": 0, "retain": 0, "payload_len": 0,
             "ts": 0, "session_event": "subscribe"},
        ], set())
        self.assertTrue(np.allclose(vec, 0.0))

    def test_single_publish_has_zero_switch(self):
        vec = window_v2_features([
            {"topic": "a", "qos": 0, "retain": 0, "payload_len": 10,
             "ts": 0, "session_event": "publish"},
        ], {"a"})
        vals = dict(zip(V2_FEATURES, vec))
        self.assertEqual(vals["topic_switch_rate"], 0.0)
        self.assertEqual(vals["topic_run_mean"], 1.0)
        self.assertEqual(vals["novel_topic_share"], 0.0)


if __name__ == "__main__":
    unittest.main()
