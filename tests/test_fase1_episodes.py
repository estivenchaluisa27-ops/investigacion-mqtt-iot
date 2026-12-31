import unittest

from src.fase1_episodes import (events_to_windows, generate_benign_windows,
                                simulate_benign_session, simulate_attack_session)
from src.features import FEATURE_NAMES


class TestFase1Episodes(unittest.TestCase):
    def test_benign_session_shape_and_ts(self):
        events = simulate_benign_session("b_00", 120, seed=42)
        self.assertEqual(len(events), 120)
        ts = [e["ts"] for e in events]
        self.assertEqual(ts, sorted(ts))
        self.assertTrue(all(e["session_event"] == "publish" for e in events))

    def test_windows_stride_50(self):
        events = simulate_benign_session("b_00", 120, seed=42)
        rows = events_to_windows(events, "b_00", 0, label=0)
        self.assertEqual(len(rows), 2)
        self.assertEqual(set(rows[0]), {"client_id", "session", "window_start_ms",
                                        "window_end_ms", "label", "attack_family",
                                        *FEATURE_NAMES})

    def test_windows_stride_1(self):
        events = simulate_benign_session("b_00", 60, seed=42)
        rows = events_to_windows(events, "b_00", 0, label=0, stride=1)
        self.assertEqual(len(rows), 11)

    def test_attack_windows_label(self):
        events = simulate_attack_session("c_00", "flood", 60, seed=42)
        rows = events_to_windows(events, "c_00", 0, label=1,
                                 attack_family="flood", stride=50)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["label"], 1)

    def test_benign_generator_dataframe(self):
        df = generate_benign_windows(["b_00", "b_01"], sessions=2,
                                     messages_per_session=100, seed=42)
        self.assertEqual(len(df), 8)
        self.assertTrue((df["label"] == 0).all())
        self.assertTrue(df[list(FEATURE_NAMES)].notna().all().all())

    def test_ood_differs_from_id(self):
        id_events = simulate_benign_session("b_00", 200, seed=42, ood=False)
        ood_events = simulate_benign_session("b_00", 200, seed=42, ood=True)
        self.assertNotEqual([e["payload_len"] for e in id_events],
                            [e["payload_len"] for e in ood_events])


if __name__ == "__main__":
    unittest.main()
