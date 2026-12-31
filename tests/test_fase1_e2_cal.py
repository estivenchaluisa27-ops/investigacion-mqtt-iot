import unittest

import numpy as np

from src.fase1_e2_cal import FEATURE_SETS, _score
from src.features import FEATURE_NAMES


class _IdentityModel:
    def predict(self, Z, verbose=0):
        return Z


class TestFase1E2Cal(unittest.TestCase):
    def test_feature_sets(self):
        self.assertEqual(FEATURE_SETS["ae12"], list(FEATURE_NAMES))
        self.assertEqual(len(FEATURE_SETS["ae11_nopayload"]), 11)
        self.assertNotIn("payload_len_mean", FEATURE_SETS["ae11_nopayload"])

    def test_score_identity_is_zero(self):
        Z = np.arange(12, dtype=float).reshape(1, 12)
        self.assertEqual(float(_score(_IdentityModel(), Z)[0]), 0.0)


if __name__ == "__main__":
    unittest.main()
