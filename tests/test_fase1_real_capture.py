import unittest

from src.fase1_real_capture import PARTITION_GROUP, partition_profile


class TestFase1RealCapture(unittest.TestCase):
    def test_partition_ids_equal_length_and_unique(self):
        ids = [partition_profile(p, i)["client_id"]
               for p in PARTITION_GROUP for i in range(2)]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(len(c) == 5 for c in ids))

    def test_profiles_keep_topics_lengths(self):
        near = partition_profile("train", 0)
        shift = partition_profile("ood_shift", 0)
        self.assertEqual(len(near["topics"][0]), len(shift["topics"][0]))
        self.assertEqual(near["partition"], "train")
        self.assertEqual(shift["partition"], "ood_shift")


if __name__ == "__main__":
    unittest.main()
