"""M4: cuantizacion INT8 de AE-MQTT y comparacion FP32 vs INT8 en host.

Genera:
- models/AE_MQTT_int8.tflite
- out/int8_metrics.csv
- out/int8_compare.json
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import tensorflow as tf
import keras

from .baseline import _metrics, make_grouped_split
from .features import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "mqttset_windows.csv"
MODELS = ROOT / "models"
OUT = ROOT / "out"


def _rep_dataset(X: np.ndarray, n: int = 1000):
    rng = np.random.default_rng(42)
    idx = rng.choice(len(X), size=min(n, len(X)), replace=False)
    for i in idx:
        yield [X[i:i + 1].astype(np.float32)]


def _tflite_scores(interp, X: np.ndarray) -> np.ndarray:
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    in_scale, in_zp = inp["quantization"]
    out_scale, out_zp = out["quantization"]
    scores = []
    for row in X:
        x = row.astype(np.float32)
        if inp["dtype"] == np.int8:
            q = np.round(x / in_scale) + in_zp
            q = np.clip(q, -128, 127).astype(np.int8).reshape(1, -1)
            interp.set_tensor(inp["index"], q)
        elif inp["dtype"] == np.uint8:
            q = np.round(x / in_scale) + in_zp
            q = np.clip(q, 0, 255).astype(np.uint8).reshape(1, -1)
            interp.set_tensor(inp["index"], q)
        else:
            interp.set_tensor(inp["index"], x.reshape(1, -1).astype(np.float32))
        interp.invoke()
        y = interp.get_tensor(out["index"]).reshape(-1)
        if out["dtype"] == np.int8:
            y = (y.astype(np.float32) - out_zp) * out_scale
        elif out["dtype"] == np.uint8:
            y = (y.astype(np.float32) - out_zp) * out_scale
        scores.append(float(np.mean((x - y) ** 2)))
    return np.asarray(scores, dtype=float)


def main() -> int:
    OUT.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    df = pd.read_csv(DATA)
    grouped, _ = make_grouped_split(df)
    train = grouped[grouped["split"] == "train"]
    val = grouped[grouped["split"] == "val"]
    test = grouped[grouped["split"] == "test"]

    scaler = json.loads((MODELS / "AE_MQTT_scaler.json").read_text(encoding="utf-8"))
    mean = np.asarray(scaler["mean"], dtype=float)
    std = np.asarray(scaler["std"], dtype=float)
    Xtr = (train[train["label"] == 0][list(FEATURE_NAMES)].to_numpy(dtype=float) - mean) / std
    Xva = (val[val["label"] == 0][list(FEATURE_NAMES)].to_numpy(dtype=float) - mean) / std
    Xte = (test[list(FEATURE_NAMES)].to_numpy(dtype=float) - mean) / std
    yte = test["label"].to_numpy(dtype=int)
    at = test["attack_type"].to_numpy()

    model = keras.models.load_model(MODELS / "AE_MQTT_fp32.keras")
    s_va_fp32 = np.mean((Xva - model(Xva, training=False).numpy()) ** 2, axis=1)
    s_te_fp32 = np.mean((Xte - model(Xte, training=False).numpy()) ** 2, axis=1)
    thr = {p: float(np.percentile(s_va_fp32, p)) for p in (95, 99)}

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: _rep_dataset(Xtr, 1000)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    tflite_model = converter.convert()
    tflite_path = MODELS / "AE_MQTT_int8.tflite"
    tflite_path.write_bytes(tflite_model)

    interp = tf.lite.Interpreter(model_content=tflite_model)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    s_va_int8 = _tflite_scores(interp, Xva)
    thr_int8 = {p: float(np.percentile(s_va_int8, p)) for p in (95, 99)}
    s_te_int8 = _tflite_scores(interp, Xte)

    # Vector dorado para validar la misma cuantizacion en TFLM
    x0 = Xte[0].astype(np.float32)
    in_scale, in_zp = inp["quantization"]
    out_scale, out_zp = out["quantization"]
    q0 = np.clip(np.round(x0 / in_scale) + in_zp, -128, 127).astype(np.int8)
    interp.set_tensor(inp["index"], q0.reshape(1, -1))
    interp.invoke()
    y0q = interp.get_tensor(out["index"]).reshape(-1).astype(np.int8)
    y0 = (y0q.astype(np.float32) - out_zp) * out_scale
    golden = {
        "input_scaled": [float(v) for v in x0],
        "input_q": [int(v) for v in q0],
        "output_q": [int(v) for v in y0q],
        "output_scaled": [float(v) for v in y0],
        "score": float(np.mean((x0 - y0) ** 2)),
    }

    rows = []
    for name, scores, thresholds in [
        ("AE_MQTT_fp32", s_te_fp32, thr),
        ("AE_MQTT_int8", s_te_int8, thr_int8),
    ]:
        for p in (95, 99):
            m = _metrics(yte, scores, thresholds[p], at, f"p{p}_benign_val")
            m.update({"model": name, "threshold_p95": thresholds[95],
                      "threshold_p99": thresholds[99]})
            rows.append(m)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / "int8_metrics.csv", index=False)

    compare = {
        "model_fp32": str(MODELS / "AE_MQTT_fp32.keras"),
        "model_int8": str(tflite_path),
        "size_fp32_bytes": int((MODELS / "AE_MQTT_fp32.keras").stat().st_size),
        "size_int8_bytes": int(len(tflite_model)),
        "n_params": int(sum(int(np.prod(w.shape)) for w in model.get_weights())),
        "input_dtype": str(inp["dtype"]),
        "input_shape": [int(x) for x in inp["shape"]],
        "input_quantization": [float(inp["quantization"][0]), int(inp["quantization"][1])],
        "output_dtype": str(out["dtype"]),
        "output_shape": [int(x) for x in out["shape"]],
        "output_quantization": [float(out["quantization"][0]), int(out["quantization"][1])],
        "thresholds_fp32": {str(k): v for k, v in thr.items()},
        "thresholds_int8": {str(k): v for k, v in thr_int8.items()},
        "max_abs_score_diff": float(np.max(np.abs(s_te_fp32 - s_te_int8))),
        "mean_abs_score_diff": float(np.mean(np.abs(s_te_fp32 - s_te_int8))),
        "median_abs_score_diff": float(np.median(np.abs(s_te_fp32 - s_te_int8))),
        "golden": golden,
        "note": ("La comparacion INT8 usa un umbral p95/p99 recalculado sobre "
                 "validacion benigna cuantizada; el modelo FP32 usa su umbral original."),
    }
    (OUT / "int8_compare.json").write_text(json.dumps(compare, indent=2), encoding="utf-8")
    print(metrics[["model", "threshold_policy", "balanced_accuracy", "macro_f1",
                   "pr_auc", "fpr", "recall_attack", "precision_attack"]].round(4).to_string(index=False))
    print(json.dumps({k: compare[k] for k in ("size_fp32_bytes", "size_int8_bytes",
                                              "n_params", "input_dtype", "input_quantization",
                                              "output_dtype", "output_quantization",
                                              "max_abs_score_diff", "mean_abs_score_diff")},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
