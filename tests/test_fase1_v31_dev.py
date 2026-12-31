"""Pruebas de desarrollo v3.1 (sin entrenar ni capturar)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.fase1_v31_freeze import run as freeze_run
from src.fase1_v3_external_audit import audit
from src.fase1_v3_score_probe import score_candidates


class TestFase1V31Dev(unittest.TestCase):
    def test_score_candidates_elbo_y_feature_scale(self):
        z = np.zeros((2, 12), dtype=float)
        recon = np.ones((2, 12), dtype=float)
        mu = np.zeros((2, 8), dtype=float)
        logvar = np.zeros((2, 8), dtype=float)
        s = score_candidates(recon, mu, logvar, z)
        self.assertIn("elbo_b03", s)
        self.assertTrue(np.allclose(s["mse"], 1.0))
        self.assertTrue(np.allclose(s["elbo_b03"], 1.0 + 0.3 * s["kl"]))
        scale = np.ones(12)
        scale[0] = 0.5
        s2 = score_candidates(recon, mu, logvar, z, feature_scale=scale)
        self.assertIn("feat_norm_max", s2)
        self.assertGreaterEqual(s2["feat_norm_max"][0], 2.0)

    def test_freeze_genera_dos_perfiles_por_semilla(self):
        probe = pd.DataFrame([
            {"seed": 42, "score": "elbo_b03", "threshold_near": 1.5,
             "threshold_shift": np.nan},
            {"seed": 42, "score": "elbo_b03", "threshold_near": np.nan,
             "threshold_shift": 700.0},
        ])
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "probe.csv"
            probe.to_csv(p, index=False)
            meta = freeze_run(out_dir=Path(td) / "out", probe_csv=p)
            self.assertEqual(len(meta["thresholds"]), 2)
            self.assertEqual({r["calibration_profile"] for r in meta["thresholds"]},
                             {"near", "shift"})

    def test_external_audit_reporta_features_faltantes(self):
        df = pd.DataFrame({
            "timestamp": [1.0, 2.0, 3.0],
            "tcp_time_delta": [1.0, 2.0, 3.0],
            "mqtt_qos": [0, 1, 2],
            "label": ["legitimate", "flood", "dos"],
        })
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "mini.csv"
            df.to_csv(p, index=False)
            meta, mapping = audit(p)
            self.assertEqual(meta["rows"], 3)
            self.assertFalse(meta["zero_shot_valid"])
            self.assertEqual(meta["feature_status_counts"].get("missing"), 9)
            self.assertEqual(len(mapping), 12)
            self.assertAlmostEqual(
                meta["tcp_time_delta_equals_timestamp_frac"], 1.0)


if __name__ == "__main__":
    unittest.main()
