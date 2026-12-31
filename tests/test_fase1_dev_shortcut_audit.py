import unittest

import numpy as np

from src.fase1_dev_shortcut_audit import paired_bootstrap


class TestDevShortcutAudit(unittest.TestCase):
    def test_paired_bootstrap_identical_detectors_delta_zero(self):
        clients = np.array(["a", "a", "b", "b", "c"])
        det = np.array([1.0, 0.0, 1.0, 1.0, 0.0])
        res = paired_bootstrap(clients, det, det, n_boot=50)
        self.assertEqual(res["mean_delta"], 0.0)
        self.assertEqual(res["ci95_lo"], 0.0)
        self.assertEqual(res["ci95_hi"], 0.0)

    def test_paired_bootstrap_positive_delta(self):
        clients = np.array(["a", "a", "b", "b"])
        a = np.array([1.0, 1.0, 1.0, 1.0])
        b = np.array([0.0, 0.0, 0.0, 0.0])
        res = paired_bootstrap(clients, a, b, n_boot=50)
        self.assertEqual(res["mean_delta"], 1.0)
        self.assertGreaterEqual(res["ci95_lo"], 0.0)


if __name__ == "__main__":
    unittest.main()
