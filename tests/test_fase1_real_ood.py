import unittest

from src.fase1_real_ood import client_profile, windows_per_client


class TestFase1RealOod(unittest.TestCase):
    def test_profiles_same_client_id_length(self):
        near = client_profile("near", 0)
        shift = client_profile("shift", 0)
        self.assertEqual(len(near["client_id"]), len(shift["client_id"]))
        self.assertEqual(len(near["topics"][0]), len(shift["topics"][0]))
        self.assertTrue(all(t.startswith(f"lab/{near['client_id']}/") for t in near["topics"]))

    def test_windows_per_client_stride_50(self):
        envs = [{"source_client": "n000", "topic": "lab/n000/t0", "qos": 0,
                 "retain": 0, "payload_len": 20, "ts": 1000 + i * 100,
                 "session_event": "publish"} for i in range(120)]
        df, diff = windows_per_client(envs, "near")
        self.assertEqual(len(df), 2)
        self.assertEqual(set(df["group"]), {"near"})
        self.assertTrue((df["label"] == 0).all())
        self.assertGreaterEqual(diff, 0.0)

    def test_windows_stays_per_client(self):
        envs = []
        for cid in ("n000", "n001"):
            envs += [{"source_client": cid, "topic": f"lab/{cid}/t0", "qos": 0,
                      "retain": 0, "payload_len": 20, "ts": 1000 + i * 100,
                      "session_event": "publish"} for i in range(60)]
        df, _ = windows_per_client(envs, "near")
        self.assertEqual(len(df), 2)
        self.assertEqual(set(df["client_id"]), {"n000", "n001"})


if __name__ == "__main__":
    unittest.main()
