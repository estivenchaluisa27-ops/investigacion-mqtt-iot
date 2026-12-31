"""Pruebas del preregistro v3 y del spike de conversion TFLM (Enmienda 20)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.fase1_v3_models import (
    CANDIDATE_SPECS,
    SEEDS,
    build_candidate,
)
from src.fase1_v3_tflm_spike import (
    missing_tflm_ops,
    parse_tflm_ops_header,
    representative_vectors,
)


class TestFase1V3Models(unittest.TestCase):
    def test_specs_congeladas_enmienda_20(self):
        self.assertEqual(tuple(CANDIDATE_SPECS), ("dae", "vae", "conv1d", "gru"))
        self.assertEqual(SEEDS, (42, 43, 44))
        self.assertEqual(CANDIDATE_SPECS["dae"]["input_shape"], (12,))
        self.assertEqual(CANDIDATE_SPECS["vae"]["input_shape"], (12,))
        self.assertEqual(CANDIDATE_SPECS["conv1d"]["input_shape"], (5, 12))
        self.assertEqual(CANDIDATE_SPECS["gru"]["input_shape"], (5, 12))
        self.assertEqual(CANDIDATE_SPECS["dae"]["output_shapes"], ((12,),))
        self.assertEqual(CANDIDATE_SPECS["vae"]["output_shapes"],
                         ((12,), (8,), (8,)))
        self.assertEqual(CANDIDATE_SPECS["conv1d"]["output_shapes"], ((5, 12),))
        self.assertEqual(CANDIDATE_SPECS["gru"]["output_shapes"], ((5, 12),))

    def test_dae_conserva_arquitectura_y_forma(self):
        model = build_candidate("dae")
        self.assertEqual(tuple(model.input_shape[1:]), (12,))
        self.assertEqual(tuple(model.output_shape[1:]), (12,))
        self.assertGreater(model.count_params(), 0)

    def test_vae_devuelve_recon_mu_logvar(self):
        model = build_candidate("vae")
        self.assertEqual(len(model.outputs), 3)
        self.assertEqual([tuple(o.shape[1:]) for o in model.outputs],
                         [(12,), (8,), (8,)])
        self.assertEqual([o.shape[1:] for o in model.outputs],
                         [(12,), (8,), (8,)])
        self.assertEqual(
            {layer.name for layer in model.layers if layer.name in ("recon", "mu", "logvar")},
            {"recon", "mu", "logvar"},
        )

    def test_conv1d_conserva_secuencia(self):
        model = build_candidate("conv1d")
        self.assertEqual(tuple(model.input_shape[1:]), (5, 12))
        self.assertEqual(tuple(model.output_shape[1:]), (5, 12))

    def test_conv1d_batch_estatico_para_conversion_tflm(self):
        model = build_candidate("conv1d", batch_size=1)
        self.assertEqual(tuple(model.input_shape), (1, 5, 12))
        self.assertEqual(tuple(model.output_shape), (1, 5, 12))
        self.assertEqual(model.count_params(), build_candidate("conv1d").count_params())

    def test_gru_conserva_secuencia(self):
        model = build_candidate("gru")
        self.assertEqual(tuple(model.input_shape[1:]), (5, 12))
        self.assertEqual(tuple(model.output_shape[1:]), (5, 12))


class TestFase1V3TflmSpikeHelpers(unittest.TestCase):
    def test_parse_tflm_ops_header(self):
        text = (
            "TFLMRegistration Register_CONV_2D();\n"
            "TFLMRegistration Register_FULLY_CONNECTED();\n"
            "using micro::Register_RESHAPE;\n"
        )
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "micro_ops.h"
            path.write_text(text, encoding="utf-8")
            ops = parse_tflm_ops_header(path)
        self.assertEqual(ops, {"CONV_2D", "FULLY_CONNECTED", "RESHAPE"})

    def test_missing_tflm_ops(self):
        self.assertEqual(
            missing_tflm_ops(["FULLY_CONNECTED", "CONV_2D", "RESHAPE"],
                             {"FULLY_CONNECTED", "CONV_2D", "RESHAPE"}),
            [],
        )
        self.assertEqual(
            missing_tflm_ops(["FULLY_CONNECTED", "UNIDIRECTIONAL_SEQUENCE_GRU"],
                             {"FULLY_CONNECTED"}),
            ["UNIDIRECTIONAL_SEQUENCE_GRU"],
        )

    def test_representative_vectors_por_forma(self):
        X = np.arange(12 * 20, dtype=np.float32).reshape(20, 12)
        flat = representative_vectors(X, (12,), n=5, seed=42)
        seq = representative_vectors(X, (5, 12), n=5, seed=42)
        self.assertEqual(flat.shape, (5, 12))
        self.assertEqual(seq.shape, (5, 5, 12))
        self.assertEqual(flat.dtype, np.float32)
        self.assertEqual(seq.dtype, np.float32)
        np.testing.assert_array_equal(seq[:, 0, :], seq[:, 4, :])


if __name__ == "__main__":
    unittest.main()
