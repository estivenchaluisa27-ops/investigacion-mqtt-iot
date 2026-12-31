import unittest

import pandas as pd

from src.fase1_v34_eval import topic_rule_alarms


class TestV34Eval(unittest.TestCase):
    def test_topic_rule_flags_four_or_more_topics(self):
        df = pd.DataFrame({"distinct_topics": [1, 3, 4, 6]})
        alarm = topic_rule_alarms(df).tolist()
        self.assertEqual(alarm, [False, False, True, True])

    def test_topic_rule_respects_threshold(self):
        df = pd.DataFrame({"distinct_topics": [2, 3]})
        self.assertEqual(topic_rule_alarms(df, threshold=3).tolist(),
                         [False, True])


if __name__ == "__main__":
    unittest.main()
