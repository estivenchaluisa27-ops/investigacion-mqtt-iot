import unittest

from src.fase1_v36_ladder_eval import (
    CAL_SCORES,
    CHANGE_PUBLISH_INDEX,
    HGB_FEATURE_SETS,
    TARGET_FA_PER_HOUR,
    VARIANTS,
    _change_ts,
)


class TestV36LadderEval(unittest.TestCase):
    def test_frozen_constants(self):
        self.assertEqual(CHANGE_PUBLISH_INDEX, 1200)
        self.assertEqual(TARGET_FA_PER_HOUR, 1.0)
        self.assertEqual(VARIANTS, ("L2-0", "L2-seq", "L2-cond",
                                    "L2-drift", "L2-takeover"))
        self.assertIn("artifact_3", HGB_FEATURE_SETS)
        self.assertIn("cusum_12", CAL_SCORES)

    def test_change_ts_is_1200th_publish(self):
        envs = []
        for i in range(1300):
            envs.append({"session_event": "publish", "ts": 1000.0 + i})
            if i % 10 == 0:
                envs.append({"session_event": "subscribe", "ts": 1000.0 + i + 0.5})
        self.assertEqual(_change_ts(envs), 1000.0 + 1200)
        self.assertIsNone(_change_ts(envs[:1100]))


if __name__ == "__main__":
    unittest.main()
