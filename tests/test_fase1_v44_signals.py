"""Pruebas unitarias de las 9 senales de la Enmienda 44 (unittest)."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.fase1_v44_signals import (
    CLIP,
    DEVIATION_FEATURES,
    FIRST_VALID,
    SIGNAL_NAMES,
    compute_signals,
    fit_scales,
    scorable_mask,
)


def _frame(n_clients=2, n_win=30, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_clients):
        for w in range(n_win):
            rows.append({
                "client_id": f"z{c}",
                "window_index": w,
                "window_start_ms": w * 1000.0,
                "window_end_ms": w * 1000.0 + 500.0,
                "payload_topic_eta2": rng.uniform(0, 0.5),
                "topic_repeat_run_mean_frac": rng.uniform(0, 1),
                "publish_rate": rng.normal(10, 1),
                "payload_len_mean": rng.normal(20, 2),
                "inter_arrival_mean_ms": rng.normal(100, 5),
                "qos_mean": rng.uniform(0, 1),
                "retain_ratio": rng.uniform(0, 0.2),
                "subscribe_rate": rng.uniform(0, 0.5),
                "distinct_topics": rng.integers(1, 5),
                "topic_entropy": rng.uniform(0, 2),
            })
    return pd.DataFrame(rows)


class TestFase1V44Signals(unittest.TestCase):
    def test_scales_and_signals_shape_and_mask(self):
        df = _frame()
        scales = fit_scales(df)
        self.assertEqual(set(scales),
                         set(DEVIATION_FEATURES) | {"distinct_topics", "topic_entropy"})
        self.assertTrue(all(v > 0 for v in scales.values()))
        sig = compute_signals(df, scales)
        self.assertEqual(list(sig.columns), list(SIGNAL_NAMES))
        self.assertEqual(len(sig), len(df))
        g0 = df["client_id"].to_numpy() == "z0"
        bad = sig.loc[g0].iloc[:FIRST_VALID].to_numpy()
        self.assertTrue(np.isnan(bad).all())
        ok = sig.loc[g0].iloc[FIRST_VALID:].to_numpy()
        self.assertTrue(np.isfinite(ok).all())

    def test_deviation_definition(self):
        df = _frame(n_clients=1, n_win=30, seed=1)
        scales = fit_scales(df)
        sig = compute_signals(df, scales)
        x = df["publish_rate"].to_numpy(float)
        base = np.median(x[:20])
        z = np.minimum(np.abs(x - base) / scales["publish_rate"], CLIP)
        z[:20] = np.nan
        exp = np.array(pd.Series(z).rolling(4, min_periods=4).mean().to_numpy(float), copy=True)
        exp[:20] = np.nan
        exp[:FIRST_VALID] = np.nan
        got = sig["s_rate"].to_numpy(float)
        self.assertTrue(np.allclose(got, exp, equal_nan=True))

    def test_cond_and_seq_definitions(self):
        df = _frame(n_clients=1, n_win=30, seed=2)
        scales = fit_scales(df)
        sig = compute_signals(df, scales)
        x = df["payload_topic_eta2"].to_numpy(float)
        exp = np.array(pd.Series(x).rolling(4, min_periods=4).mean().to_numpy(float), copy=True)
        exp[:FIRST_VALID] = np.nan
        self.assertTrue(np.allclose(sig["s_cond"].to_numpy(float), exp, equal_nan=True))
        sq = sig["s_seq"].to_numpy(float)
        self.assertTrue(np.allclose(
            sq[FIRST_VALID:],
            df["topic_repeat_run_mean_frac"].to_numpy(float)[FIRST_VALID:]))
        self.assertTrue(np.isnan(sq[:FIRST_VALID]).all())

    def test_constant_feature_zero_scale_saturates(self):
        df = _frame(n_clients=2, n_win=30, seed=4)
        df["retain_ratio"] = 0.0
        scales = fit_scales(df)
        self.assertEqual(scales["retain_ratio"], 0.0)
        sig = compute_signals(df, scales)
        v = sig["s_retain"].to_numpy(float)
        # por cliente: filas 23..29 (z0) y 53..59 (z1) son puntuables
        self.assertTrue(np.all(v[FIRST_VALID:30] == 0.0))
        self.assertTrue(np.all(v[30 + FIRST_VALID:60] == 0.0))
        self.assertTrue(np.isnan(v[:FIRST_VALID]).all())
        df2 = df.copy()
        df2.loc[df2.index[25], "retain_ratio"] = 0.5
        sig2 = compute_signals(df2, scales)
        self.assertAlmostEqual(float(sig2["s_retain"].iloc[27]), 1.0)  # MA4 de un 4 y tres 0

    def test_scorable_mask_requires_finite_and_index(self):
        df = _frame(n_clients=1, n_win=30, seed=3)
        scales = fit_scales(df)
        out = df.copy()
        sig = compute_signals(df, scales)
        for c in SIGNAL_NAMES:
            out[c] = sig[c].to_numpy()
        m = scorable_mask(out)
        self.assertEqual(int(m.sum()), 30 - FIRST_VALID)
        out.loc[out["window_index"] == 25, "s_qos"] = np.nan
        self.assertEqual(int(scorable_mask(out).sum()), 30 - FIRST_VALID - 1)


if __name__ == "__main__":
    unittest.main()
