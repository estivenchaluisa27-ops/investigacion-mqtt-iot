import unittest

import numpy as np

from src.calibrate_tflm import parse_score_line, thresholds_from_val


class TestCalibrateTflm(unittest.TestCase):
    def test_parse_score_line_valid(self):
        self.assertEqual(parse_score_line("SCORE 0.00346292 0\n"), (0.00346292, 0))

    def test_parse_score_line_ignores_other_lines(self):
        self.assertIsNone(parse_score_line("CALIB_READY TFLM"))
        self.assertIsNone(parse_score_line("ERR"))
        self.assertIsNone(parse_score_line("SCORE no_es_numero 0"))

    def test_thresholds_from_val_p95_p99_and_counts(self):
        scores = np.arange(1, 101, dtype=float)
        thr = thresholds_from_val(scores)
        self.assertEqual(thr["n_val_benign"], 100)
        self.assertAlmostEqual(thr["p95"], np.percentile(scores, 95))
        self.assertAlmostEqual(thr["p99"], np.percentile(scores, 99))
        self.assertLess(thr["p95"], thr["p99"])
        self.assertEqual(thr["min"], 1.0)
        self.assertEqual(thr["max"], 100.0)


if __name__ == "__main__":
    unittest.main()
