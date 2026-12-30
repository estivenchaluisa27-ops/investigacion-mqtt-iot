import unittest

from src.sim_envelopes import build_envelopes


class TestSimEnvelopes(unittest.TestCase):
    def test_normal_count_and_fields(self):
        envs = build_envelopes("normal", 50, 1000, start_ts_ms=1000)
        self.assertEqual(len(envs), 50)
        self.assertEqual({e["session_event"] for e in envs}, {"publish"})
        self.assertEqual({e["topic"] for e in envs}, {"lab/temp"})
        self.assertEqual(envs[0]["ts"], 1000)
        self.assertEqual(envs[-1]["ts"], 1000 + 49 * 1000)

    def test_flood_has_expected_diversity(self):
        envs = build_envelopes("flood", 50, 20, start_ts_ms=0)
        self.assertEqual(len(envs), 50)
        self.assertEqual(len({e["topic"] for e in envs}), 7)
        self.assertEqual(len({e["source_client"] for e in envs}), 5)
        self.assertEqual({e["qos"] for e in envs}, {1, 2})
        self.assertEqual({e["retain"] for e in envs}, {0, 1})
        self.assertIn("subscribe", {e["session_event"] for e in envs})

    def test_rejects_bad_args(self):
        with self.assertRaises(ValueError):
            build_envelopes("normal", 0, 100)
        with self.assertRaises(ValueError):
            build_envelopes("normal", 1, 0)
        with self.assertRaises(ValueError):
            build_envelopes("otro", 1, 100)


if __name__ == "__main__":
    unittest.main()
