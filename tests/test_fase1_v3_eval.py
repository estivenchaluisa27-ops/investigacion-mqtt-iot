"""Pruebas de evaluacion v3 (Enmienda 20) sin entrenar ni capturar."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.fase1_v3_eval import attack_eval, benign_eval, load_primary_thresholds
from src.fase1_v3_train import METHOD_ORDER


def _threshold_rows(seeds=(42, 43, 44)) -> pd.DataFrame:
    rows = []
    for method in METHOD_ORDER:
        for profile in ("near", "shift"):
            for seed in seeds:
                base = 10.0 if profile == "near" else 100.0
                rows.append({
                    "method": method, "calibration_profile": profile,
                    "seed": seed, "target_fa_per_hour": 1.0,
                    "threshold": base + seed,
                })
    return pd.DataFrame(rows)


class TestFase1V3Eval(unittest.TestCase):
    def test_load_primary_thresholds_ok_y_falta_error(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "tau.csv"
            _threshold_rows().to_csv(path, index=False)
            thr = load_primary_thresholds(path)
            self.assertEqual(thr[("dae", "near", 42)], 52.0)
            self.assertEqual(thr[("conv1d", "shift", 44)], 144.0)
            df = _threshold_rows()
            df = df[~((df["method"] == "gru") & (df["seed"] == 44))]
            df.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                load_primary_thresholds(path)

    def test_benign_eval_cuenta_fa_y_horas(self):
        df = pd.DataFrame({
            "window_start_ms": np.arange(0, 100_000, 1000),
            "window_end_ms": np.arange(1000, 101_000, 1000),
        })
        scores = {str(seed): {"dae": np.array([0.0, 5.0, 9.0, 20.0])}
                  for seed in (42, 43)}
        thresholds = {
            ("dae", "near", 42): 10.0,
            ("dae", "near", 43): 15.0,
        }
        per_seed, summary = benign_eval(
            scores, df, thresholds, profile="near", seeds=(42, 43))
        self.assertEqual(len(per_seed), 2)
        row42 = per_seed[per_seed["seed"] == 42].iloc[0]
        self.assertEqual(int(row42["false_alarms"]), 1)
        self.assertEqual(int(per_seed[per_seed["seed"] == 43].iloc[0]["false_alarms"]), 1)
        self.assertIn("fa_per_hour_mean", summary.columns)
        # 1 FA en 4 s -> >>1 FA/h, el criterio debe fallar
        self.assertEqual(bool(summary.iloc[0]["criterion_ok_all_seeds"]), False)
        # sin alarmas, el criterio debe cumplir
        high = {("dae", "near", 42): 25.0, ("dae", "near", 43): 25.0}
        _, summary_high = benign_eval(
            scores, df, high, profile="near", seeds=(42, 43))
        self.assertEqual(bool(summary_high.iloc[0]["criterion_ok_all_seeds"]), True)

    def test_attack_eval_genera_criterios_y_pareado(self):
        n = 80
        kind = np.array(["compromise_L2"] * 20 + ["compromise_L1_sub"] * 20
                        + ["benign"] * 40)
        df = pd.DataFrame({
            "client_id": [f"c{i % 8:03d}" for i in range(n)],
            "label": [1] * 40 + [0] * 40,
            "final_kind": kind,
            "window_start_ms": np.arange(n) * 1000,
            "window_end_ms": np.arange(n) * 1000 + 1000,
        })
        rng = np.random.default_rng(0)
        score_by_seed = {}
        for seed in (42, 43, 44):
            by_method = {}
            for method in METHOD_ORDER:
                # atacantes con score mayor que benignos, con ruido
                s = np.concatenate([rng.normal(100, 5, 40), rng.normal(0, 1, 40)])
                by_method[method] = s
            score_by_seed[seed] = by_method
        thr_df = _threshold_rows()
        thresholds = {
            (r.method, r.calibration_profile, int(r.seed)): float(r.threshold)
            for r in thr_df.itertuples(index=False)
        }
        res = attack_eval(df, score_by_seed, thresholds, seeds=(42, 43, 44))
        self.assertEqual(len(res["summary"]), len(METHOD_ORDER))
        self.assertIn("superiority_5pp_ci_excludes_0", res["criteria"])
        self.assertEqual(
            set(res["criteria"]["superiority_5pp_ci_excludes_0"]),
            {"dae", "vae_elbo", "vae_mse", "conv1d", "gru"})
        self.assertTrue((res["summary"]["recall_global_mean"] > 0.5).all())
        self.assertTrue(res["meta"]["benign_hours"] > 0)


if __name__ == "__main__":
    unittest.main()
