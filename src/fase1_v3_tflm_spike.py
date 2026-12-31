"""Spike de conversion TFLM INT8 de los candidatos v3 (antes de entrenar).

No entrena ni evalua rendimiento. Solo verifica:
- que cada arquitectura de la Enmienda 20 se construye y tiene la forma fijada;
- que convierte a TFLite FP32 e INT8 con entrada/salida int8;
- que las ops del grafo estan disponibles en el esp-tflite-micro del firmware;
- tamano del artefacto INT8.

Los modelos se guardan SIN ENTRENAR en out/fase1_v3_tflm_spike/models/ y el
resumen en out/fase1_v3_tflm_spike/spike_summary.json.
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd

from .features import FEATURE_NAMES
from .fase1_v3_models import (
    CANDIDATE_SPECS,
    build_candidate,
    tile_sequence,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN = ROOT / "out" / "fase1_v2_capture" / "train" / "windows_stride50.csv"
DEFAULT_OUT = ROOT / "out" / "fase1_v3_tflm_spike"
DEFAULT_TFLM_OPS_HEADER = (
    ROOT / "firmware" / "managed_components" / "espressif__esp-tflite-micro"
    / "tensorflow" / "lite" / "micro" / "kernels" / "micro_ops.h"
)
SPIKE_NAMES = ("ae12_control", "dae", "vae", "conv1d", "gru")
REP_N = 512


def parse_tflm_ops_header(path: Path) -> set[str]:
    """Lee las ops registrables en micro_ops.h (p. ej. CONV_2D, RESHAPE)."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    return set(re.findall(r"Register_([A-Z0-9_]+)\b", text))


def missing_tflm_ops(model_ops: Iterable[str], available: set[str]) -> list[str]:
    return sorted({op for op in model_ops if op not in available})


def representative_vectors(X: np.ndarray, input_shape: tuple[int, ...],
                           n: int = REP_N, seed: int = 42) -> np.ndarray:
    """Devuelve vectores float32 para el representative_dataset del spike."""
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 12:
        raise ValueError(f"se esperaba (N, 12), llego {arr.shape}")
    if len(input_shape) == 2:
        arr = tile_sequence(arr, int(input_shape[0]))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(arr), size=min(n, len(arr)), replace=False)
    return arr[idx].astype(np.float32)


def _rep_dataset(vectors: np.ndarray):
    for row in vectors:
        yield [row[None, ...].astype(np.float32)]


def _tflite_inspect(model_bytes: bytes) -> dict:
    import tensorflow as tf

    interp = tf.lite.Interpreter(model_content=model_bytes)
    interp.allocate_tensors()
    in_details = interp.get_input_details()
    out_details = interp.get_output_details()
    ops: list[str] = []
    try:
        ops = sorted({
            str(d["op_name"]) for d in interp._get_ops_details()  # type: ignore[attr-defined]
            if str(d["op_name"]) != "DELEGATE"
        })
    except Exception:
        try:
            ops = sorted({
                str(d.op_name) for d in interp._get_ops_details()  # type: ignore[attr-defined]
                if str(d.op_name) != "DELEGATE"
            })
        except Exception:
            ops = []
    def _detail(d: dict) -> dict:
        scale, zp = d.get("quantization", (0.0, 0))
        return {
            "name": str(d.get("name", "")),
            "shape": [int(x) for x in d.get("shape", [])],
            "dtype": str(d.get("dtype")),
            "quantization": [float(scale), int(zp)],
        }
    return {
        "inputs": [_detail(d) for d in in_details],
        "outputs": [_detail(d) for d in out_details],
        "ops": ops,
    }


def _convert_fp32(model) -> bytes:
    import tensorflow as tf

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    return converter.convert()


def _convert_int8(model, vectors: np.ndarray) -> bytes:
    import tensorflow as tf

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: _rep_dataset(vectors)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return converter.convert()


def _shape_or_none(model, attr: str) -> list[list[int]]:
    value = getattr(model, attr, None)
    if value is None:
        return []
    if isinstance(value, list):
        return [[int(x) if x is not None else None for x in v[1:]] for v in value]
    return [[int(x) if x is not None else None for x in value[1:]]]


def run_spike(train_csv: Path = DEFAULT_TRAIN, out_dir: Path = DEFAULT_OUT,
              tflm_ops_header: Path = DEFAULT_TFLM_OPS_HEADER,
              rep_n: int = REP_N) -> dict:
    import tensorflow as tf
    import keras

    out_dir = Path(out_dir)
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(train_csv)
    if "label" in df.columns and int((df["label"] != 0).any()) > 0:
        raise ValueError("train debe ser benigno (label=0)")
    X = df[list(FEATURE_NAMES)].to_numpy(dtype=np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std).astype(np.float32)
    Xs = ((X - mean) / std).astype(np.float32)

    available = parse_tflm_ops_header(tflm_ops_header)
    results: dict[str, dict] = {}
    for name in SPIKE_NAMES:
        if name == "ae12_control":
            spec = CANDIDATE_SPECS["dae"]
            model = build_candidate("dae")
            conversion_batch = None
        else:
            spec = CANDIDATE_SPECS[name]
            conversion_batch = 1 if name == "conv1d" else None
            model = build_candidate(name, batch_size=conversion_batch)
        input_shape = tuple(spec["input_shape"])
        vectors = representative_vectors(Xs, input_shape, n=rep_n, seed=42)

        entry: dict = {
            "name": name,
            "input_shape": list(input_shape),
            "output_shapes": [list(s) for s in spec["output_shapes"]],
            "conversion_batch": conversion_batch,
            "keras_output_shapes": _shape_or_none(model, "output_shape"),
            "params": int(model.count_params()),
            "representative_vectors": int(len(vectors)),
            "representative_shape": list(vectors.shape[1:]),
            "fp32_ok": False,
            "int8_ok": False,
            "fp32_bytes": None,
            "int8_bytes": None,
            "ops": [],
            "missing_tflm_ops": [],
            "tflm_ops_supported": False,
            "tflm_deployable": False,
            "error_fp32": None,
            "error_int8": None,
            "input": None,
            "outputs": [],
        }
        try:
            fp32 = _convert_fp32(model)
            entry["fp32_ok"] = True
            entry["fp32_bytes"] = int(len(fp32))
        except Exception as exc:  # noqa: BLE001
            entry["error_fp32"] = f"{type(exc).__name__}: {exc}"[:1000]
        try:
            int8 = _convert_int8(model, vectors)
            entry["int8_ok"] = True
            entry["int8_bytes"] = int(len(int8))
            (models_dir / f"{name}_int8.tflite").write_bytes(int8)
            info = _tflite_inspect(int8)
            entry["ops"] = info["ops"]
            entry["input"] = info["inputs"][0] if info["inputs"] else None
            entry["outputs"] = info["outputs"]
            missing = missing_tflm_ops(info["ops"], available)
            entry["missing_tflm_ops"] = missing
            entry["tflm_ops_supported"] = len(missing) == 0
            entry["tflm_deployable"] = bool(entry["tflm_ops_supported"])
        except Exception as exc:  # noqa: BLE001
            entry["error_int8"] = f"{type(exc).__name__}: {exc}"[:1000]
        results[name] = entry

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "train_csv": str(Path(train_csv)),
        "train_windows": int(len(df)),
        "representative_n": int(rep_n),
        "tflm_ops_header": str(Path(tflm_ops_header)),
        "tflm_ops_available": sorted(available),
        "models": results,
        "notes": [
            "Modelos SIN ENTRENAR: el spike solo valida construccion, conversion y ops.",
            "No mide accuracy, recall ni FA/h.",
            "Las entradas secuenciales 5x12 se generan replicando el vector 12 a 5 pasos solo para fijar rangos de cuantizacion; no es una evaluacion temporal.",
            "Conv1D se convierte con lote fijo=1 (forma de despliegue) para evitar ops dinamicas de TFLite que TFLM no soporta; el modelo de entrenamiento conserva lote dinamico.",
            "tflm_deployable significa conversion INT8 OK y todas las ops presentes en micro_ops.h; no mide arena ni latencia en placa.",
            "Las ops disponibles no garantizan el resolver del firmware: el firmware debe registrar exactamente las ops del modelo final.",
        ],
    }
    (out_dir / "spike_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> int:
    summary = run_spike()
    rows = []
    for name, e in summary["models"].items():
        rows.append({
            "model": name,
            "fp32_ok": e["fp32_ok"],
            "fp32_bytes": e["fp32_bytes"],
            "int8_ok": e["int8_ok"],
            "int8_bytes": e["int8_bytes"],
            "ops": ",".join(e["ops"]),
            "missing_ops": ",".join(e["missing_tflm_ops"]),
            "tflm_deployable": e["tflm_deployable"],
            "error": e["error_int8"] or e["error_fp32"] or "",
        })
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"summary: {DEFAULT_OUT / 'spike_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
