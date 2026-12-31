"""Pruebas de la calibracion de despliegue v3.1 en placa."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.fase1_v31_board_calib import PARITY, _fa_per_hour, _host_int8_scores


class TestBoardCalib(unittest.TestCase):
    def test_fa_per_hour_counts_alarm_and_hours(self):
        df = pd.DataFrame({
            "client_id": ["a", "a", "b", "b"],
            "window_start_ms": [0, 1000, 0, 1000],
            "window_end_ms": [500, 1500, 500, 1500],
        })
        # 4 ventanas de 500 ms => 2000 ms = 0.0005556 h totales
        out = _fa_per_hour(df, np.array([0.1, 2.0, 2.0, 0.1]), 1.0)
        self.assertEqual(out["fa"], 2)
        self.assertAlmostEqual(out["hours"], 2.0 / 3600.0, places=9)
        self.assertAlmostEqual(out["fa_per_hour"], 3600.0, places=6)

    def test_host_int8_matches_golden_score(self):
        meta = json.loads(Path(PARITY).read_text(encoding="utf-8"))
        x = np.asarray(meta["golden"]["input_scaled"], dtype=float).reshape(1, -1)
        score = float(_host_int8_scores(x)[0])
        self.assertAlmostEqual(score, meta["golden"]["score_int8"], places=5)


if __name__ == "__main__":
    unittest.main()
