"""Pruebas del diagnostico v3 (sin cargar modelos ni atacar)."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.fase1_v3_diagnose import (
    component_summary,
    feature_error_table,
    latent_kl_table,
    per_client_detection,
    rank_auc,
    vae_components,
)
from src.features import FEATURE_NAMES


class TestFase1V3Diagnose(unittest.TestCase):
    def test_rank_auc_basica_y_empates(self):
        self.assertEqual(rank_auc(np.array([1.0, 2.0, 3.0]),
                                  np.array([False, False, True])), 1.0)
        self.assertEqual(rank_auc(np.array([1.0, 1.0, 1.0]),
                                  np.array([False, False, True])), 0.5)
        self.assertEqual(rank_auc(np.array([3.0, 2.0, 1.0]),
                                  np.array([False, False, True])), 0.0)

    def test_vae_components_coinciden_con_vae_scores(self):
        z = np.array([[0.0, 0.0], [1.0, -1.0]])
        recon = np.array([[0.1, 0.0], [0.8, -0.5]])
        mu = np.array([[0.0, 0.0], [0.5, -0.2]])
        logvar = np.zeros_like(mu)
        comps = vae_components(z, recon, mu, logvar, beta=0.1)
        self.assertEqual(comps["elbo"].shape, (2,))
        self.assertTrue(np.allclose(comps["kl_dims"].sum(axis=1), comps["kl"]))
        self.assertTrue(np.allclose(comps["elbo"], comps["mse"] + 0.1 * comps["kl"]))

    def test_component_summary_y_feature_error(self):
        rng = np.random.default_rng(0)
        benign = {"mse": rng.normal(0, 1, 10), "kl": rng.normal(0, 1, 10),
                  "elbo": rng.normal(0, 1, 10)}
        attack = {"mse": rng.normal(2, 1, 5), "kl": rng.normal(2, 1, 5),
                  "elbo": rng.normal(2, 1, 5)}
        table = component_summary({"benign": benign, "attack_all": attack}, benign)
        self.assertEqual(len(table), 6)
        self.assertIn("auc_vs_benign", table.columns)
        self.assertTrue(table[table["subset"] == "benign"]["auc_vs_benign"].isna().all())

        z = np.zeros((4, len(FEATURE_NAMES)))
        recon = np.ones((4, len(FEATURE_NAMES)))
        masks = {"benign": np.array([True, True, False, False]),
                 "attack_all": np.array([False, False, True, True])}
        ft = feature_error_table(z, recon, masks)
        self.assertEqual(len(ft), 2 * len(FEATURE_NAMES))
        self.assertTrue(np.allclose(ft["mean_sq_error"], 1.0))

    def test_latent_kl_y_deteccion_por_cliente(self):
        lat = latent_kl_table({"benign": np.zeros((3, 2)),
                               "attack_all": np.ones((2, 2))})
        self.assertEqual(len(lat), 4)
        self.assertAlmostEqual(lat[lat["subset"] == "attack_all"]["mean_kl"].iloc[0], 1.0)
        df = pd.DataFrame({
            "client_id": ["a", "a", "b", "b"],
            "final_kind": ["compromise_L2", "compromise_L2", "benign", "benign"],
            "label": [0, 1, 0, 0],
        })
        out = per_client_detection(df, np.array([0.0, 2.0, 0.0, 0.0]),
                                   threshold=1.0, seed=42)
        self.assertEqual(len(out), 2)
        attack = out[out["final_kind"] == "compromise_L2"].iloc[0]
        self.assertEqual(int(attack["detected_attack_windows"]), 1)
        self.assertEqual(float(attack["recall"]), 1.0)


if __name__ == "__main__":
    unittest.main()
