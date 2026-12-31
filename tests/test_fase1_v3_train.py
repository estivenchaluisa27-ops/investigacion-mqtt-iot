"""Pruebas de datos/entrenamiento v3 (Enmienda 20), sin entrenar la suite."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import FEATURE_NAMES, compute_features, parse_envelope
from src.fase1_pilot import tap_to_envelopes
from src.fase1_v3_data import build_sequence_matrix
from src.fase1_v3_models import (
    build_candidate,
    build_dae,
    build_dae_training,
    build_flat60_ae,
    build_vae_inference,
    build_vae_training,
    copy_weights_by_name,
)
from src.fase1_v3_train import (
    METHOD_ORDER,
    METHOD_SPECS,
    PRIMARY_TARGET,
    TARGETS_FA_PER_HOUR,
    apply_scaler,
    fit_scaler,
    method_scores,
    vae_packed_loss,
    vae_scores,
)


def _make_events(client_id: str, n: int = 100) -> list[dict]:
    events = []
    for i in range(n):
        ts_ms = 1_000_000 + i * 100
        events.append({
            "ts_ns": ts_ms * 1_000_000 + i,
            "seq": i,
            "client_id": client_id,
            "packet_type": "PUBLISH",
            "topic": f"lab/temp/{i % 3}",
            "qos": i % 2,
            "retain": int(i % 17 == 0),
            "payload_len": 20 + (i % 5),
            "ts_ms": ts_ms,
        })
    return events


class TestFase1V3Data(unittest.TestCase):
    def test_secuencia_5x12_alineada_y_paridad_cero(self):
        events = _make_events("cl000", 100)
        with tempfile.TemporaryDirectory() as td:
            tap = Path(td) / "tap_events.jsonl"
            with tap.open("w", encoding="utf-8") as fh:
                for ev in events:
                    fh.write(json.dumps(ev) + "\n")
            envelopes = tap_to_envelopes(events)
            rows = []
            for start in (0, 50):
                window = [parse_envelope(e) for e in envelopes[start:start + 50]]
                rows.append({
                    "client_id": "cl000",
                    "window_start_ms": envelopes[start]["ts"],
                    "window_end_ms": envelopes[start + 49]["ts"],
                    "label": 0,
                    **dict(zip(FEATURE_NAMES, compute_features(window))),
                })
            windows = pd.DataFrame(rows)
            seq, parity = build_sequence_matrix(tap, windows)
            self.assertEqual(seq.shape, (2, 5, 12))
            self.assertEqual(seq.dtype, np.float32)
            self.assertEqual(parity, 0.0)
            for w_idx, start in enumerate((0, 50)):
                for k in range(5):
                    expected = compute_features([
                        parse_envelope(e)
                        for e in envelopes[start + k * 10:start + (k + 1) * 10]
                    ])
                    np.testing.assert_allclose(seq[w_idx, k], expected, rtol=1e-6)

    def test_secuencia_rechaza_ventana_desalineada(self):
        events = _make_events("cl000", 50)
        with tempfile.TemporaryDirectory() as td:
            tap = Path(td) / "tap_events.jsonl"
            with tap.open("w", encoding="utf-8") as fh:
                for ev in events:
                    fh.write(json.dumps(ev) + "\n")
            envelopes = tap_to_envelopes(events)
            window = [parse_envelope(e) for e in envelopes]
            windows = pd.DataFrame([{
                "client_id": "cl000",
                "window_start_ms": envelopes[0]["ts"] + 1,
                "window_end_ms": envelopes[49]["ts"],
                "label": 0,
                **dict(zip(FEATURE_NAMES, compute_features(window))),
            }])
            with self.assertRaises(ValueError):
                build_sequence_matrix(tap, windows)


class TestFase1V3ModelosEntrenamiento(unittest.TestCase):
    def test_dae_pesos_coinciden_inferencia(self):
        train_model = build_dae_training(noise_sigma=0.05)
        inf = build_dae()
        copy_weights_by_name(train_model, inf)
        X = np.random.default_rng(0).normal(size=(4, 12)).astype(np.float32)
        y_train_det = train_model(X, training=False).numpy()
        y_inf = inf.predict(X, verbose=0)
        np.testing.assert_allclose(y_train_det, y_inf, rtol=1e-6, atol=1e-6)
        self.assertEqual(train_model.count_params(), inf.count_params())

    def test_vae_pesos_coinciden_y_forma_empaquetada(self):
        train_model = build_vae_training()
        inf = build_vae_inference()
        copy_weights_by_name(train_model, inf)
        X = np.random.default_rng(1).normal(size=(4, 12)).astype(np.float32)
        packed = train_model(X, training=False).numpy()
        self.assertEqual(packed.shape, (4, 28))
        recon, mu, logvar = inf.predict(X, verbose=0)
        np.testing.assert_allclose(packed[:, :12], recon, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(packed[:, 12:20], mu, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(packed[:, 20:28], logvar, rtol=1e-6, atol=1e-6)

    def test_vae_loss_coincide_con_vae_scores(self):
        import tensorflow as tf
        rng = np.random.default_rng(2)
        X = rng.normal(size=(5, 12)).astype(np.float32)
        recon = rng.normal(size=(5, 12)).astype(np.float32)
        mu = rng.normal(size=(5, 8)).astype(np.float32)
        logvar = rng.normal(size=(5, 8)).astype(np.float32)
        elbo, mse = vae_scores(X, recon, mu, logvar, beta=0.1)
        packed = np.concatenate([recon, mu, logvar], axis=1)
        y_true = np.concatenate([X, np.zeros((5, 16), dtype=np.float32)], axis=1)
        loss = vae_packed_loss(0.1)(
            tf.constant(y_true), tf.constant(packed))
        self.assertAlmostEqual(float(loss.numpy()), float(np.mean(elbo)), places=5)
        np.testing.assert_allclose(
            mse, np.mean((X - recon) ** 2, axis=1), rtol=1e-6, atol=1e-6)

    def test_method_scores_todos_los_metodos(self):
        rng = np.random.default_rng(3)
        X12 = rng.normal(size=(8, 12)).astype(np.float32)
        Xseq = rng.normal(size=(8, 5, 12)).astype(np.float32)
        scalers = {
            "raw12": {"mean": np.zeros(12), "std": np.ones(12)},
            "ae11_nopayload": {"mean": np.zeros(11), "std": np.ones(11)},
            "seq": {"mean": np.zeros(12), "std": np.ones(12)},
        }
        models = {
            "ae12": build_dae(),
            "ae11_nopayload": build_flat60_ae((11,)),
            "ae_flat60": build_flat60_ae(),
            "dae": build_dae(),
            "vae": build_vae_inference(),
            "conv1d": build_candidate("conv1d"),
            "gru": build_candidate("gru"),
        }
        for method in METHOD_ORDER:
            scores = method_scores(method, models, X12, Xseq, scalers)
            self.assertEqual(scores.shape, (8,), method)
            self.assertTrue(np.all(np.isfinite(scores)), method)
        self.assertIn("max_abs_z_12", METHOD_SPECS)
        self.assertIn("max_abs_z_60", METHOD_SPECS)
        self.assertEqual(TARGETS_FA_PER_HOUR, (0.1, 0.5, 1.0, 2.0))
        self.assertEqual(PRIMARY_TARGET, 1.0)

    def test_scaler_std_cero_se_reemplaza_por_uno(self):
        X = np.ones((4, 3), dtype=float)
        mean, std = fit_scaler(X)
        np.testing.assert_allclose(mean, np.ones(3))
        np.testing.assert_allclose(std, np.ones(3))
        np.testing.assert_allclose(apply_scaler(X, mean, std), np.zeros((4, 3)))


if __name__ == "__main__":
    unittest.main()
