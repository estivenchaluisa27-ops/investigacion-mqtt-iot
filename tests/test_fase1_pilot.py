import unittest

from src.fase1_pilot import stratum_of, tap_to_envelopes, windows_from_envelopes


def make_events(n: int, attack_from: int) -> list[dict]:
    events = []
    for i in range(n):
        cid = "dev_c" if i >= attack_from else "dev_a"
        events.append({
            "seq": i + 1,
            "ts_ns": (1_000_000 + i * 100) * 1_000_000,
            "ts_ms": 1_000_000 + i * 100,
            "client_id": cid,
            "packet_type": "PUBLISH",
            "topic": "lab/dev_a/temp" if cid == "dev_a" else "lab/dev_c/cmd",
            "qos": 0,
            "retain": 0,
            "payload_len": 24,
        })
    return events


class TestFase1Pilot(unittest.TestCase):
    def test_stratum_boundaries(self):
        self.assertEqual(stratum_of(0.0), "0")
        self.assertEqual(stratum_of(1 / 50), "1")
        self.assertEqual(stratum_of(5 / 50), "2-5")
        self.assertEqual(stratum_of(10 / 50), "6-10")
        self.assertEqual(stratum_of(25 / 50), "11-25")
        self.assertEqual(stratum_of(49 / 50), "26-49")
        self.assertEqual(stratum_of(1.0), "50")

    def test_tap_to_envelopes_maps_publish_and_subscribe(self):
        events = [
            {"seq": 1, "ts_ns": 2_000_000_000, "ts_ms": 2000, "client_id": "dev_a",
             "packet_type": "PUBLISH", "topic": "lab/dev_a/temp", "qos": 1,
             "retain": 0, "payload_len": 24},
            {"seq": 2, "ts_ns": 3_000_000_000, "ts_ms": 3000, "client_id": "dev_a",
             "packet_type": "SUBSCRIBE", "topics": [["lab/shared/#", 1]]},
            {"seq": 3, "ts_ns": 3_500_000_000, "ts_ms": 3500, "client_id": "dev_a",
             "packet_type": "CONNECT"},
        ]
        envs = tap_to_envelopes(events)
        self.assertEqual(len(envs), 2)
        self.assertEqual(envs[0]["session_event"], "publish")
        self.assertEqual(envs[1]["session_event"], "subscribe")
        self.assertEqual(envs[1]["topic"], "lab/shared/#")

    def test_windows_stride_one_and_attack_fraction(self):
        events = make_events(60, attack_from=50)
        windows, max_diff = windows_from_envelopes(tap_to_envelopes(events))
        self.assertEqual(len(windows), 11)
        self.assertAlmostEqual(max_diff, 0.0)
        self.assertEqual(int(windows.iloc[0]["attack_frac"] * 50), 0)
        self.assertEqual(int(windows.iloc[-1]["attack_frac"] * 50), 10)
        self.assertEqual(int(windows.iloc[-1]["label"]), 1)
        self.assertEqual(int(windows.iloc[0]["label"]), 0)

    def test_windows_fewer_than_50(self):
        windows, _ = windows_from_envelopes(tap_to_envelopes(make_events(10, 10)))
        self.assertEqual(len(windows), 0)


if __name__ == "__main__":
    unittest.main()
