"""Conversion INT8 del VAE v3.1 (seed 42) para TFLM y paridad FP32/INT8.

Modelo congelado: `out/fase1_v3_train/models/vae_seed42.keras`, scaler raw12
de `out/fase1_v3_train/scalers.json`, score `MSE + 0.3*KL` con z=mu.
No cambia hiperparametros; solo convierte, verifica orden de salidas y mide
paridad numerica. La seleccion de arquitectura ya esta congelada.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
import numpy as np
import pandas as pd
import tensorflow as tf

from .fase1_v3_train import apply_scaler

ROOT = Path(__file__).resolve().parents[1]
TRAIN_OUT = ROOT / "out" / "fase1_v3_train"
DATA_OUT = ROOT / "out" / "fase1_v2_capture"
OUT = ROOT / "out" / "fase1_v31_int8"
MODEL_OUT = ROOT / "models" / "VAE_v3_int8.tflite"
FEATURES = ["publish_rate", "subscribe_rate", "inter_arrival_mean_ms",
            "inter_arrival_std_ms", "topic_len_mean", "topic_depth_mean",
            "distinct_topics", "topic_entropy", "qos_mean", "retain_ratio",
            "payload_len_mean", "payload_len_std"]


def _rep_dataset(X: np.ndarray, n: int = 512):
    idx = np.linspace(0, len(X) - 1, min(n, len(X))).astype(int)
    for i in idx:
        yield [X[i:i + 1].astype(np.float32)]


def _score_from_outputs(x: np.ndarray, recon: np.ndarray,
                        mu: np.ndarray, logvar: np.ndarray) -> float:
    mse = float(np.mean((x - recon) ** 2))
    kl = float(-0.5 * np.sum(1.0 + logvar - mu ** 2 - np.exp(logvar)))
    return mse + 0.3 * kl


def _dequant(out_details: list[dict], interp, names_by_shape: dict[int, int]) -> dict[str, np.ndarray]:
    res = {}
    for det in out_details:
        n = int(det["shape"][-1])
        y = interp.get_tensor(det["index"]).reshape(-1).astype(np.float32)
        scale, zp = det["quantization"]
        res[names_by_shape[n]] = (y - zp) * scale
    return res


def run(out_dir: Path = OUT, model_out: Path = MODEL_OUT) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_dir_model = Path(model_out)
    out_dir_model.parent.mkdir(parents=True, exist_ok=True)
    scaler_payload = json.loads((TRAIN_OUT / "scalers.json").read_text(encoding="utf-8"))
    raw = scaler_payload["raw12"]
    mean = np.asarray(raw["mean"], dtype=float)
    std = np.asarray(raw["std"], dtype=float)
    train_df = pd.read_csv(DATA_OUT / "train" / "windows_stride50.csv")
    X_train = apply_scaler(train_df[FEATURES].to_numpy(float), mean, std)
    model = keras.models.load_model(TRAIN_OUT / "models" / "vae_seed42.keras", compile=False)

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: _rep_dataset(X_train, 512)
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    tflite_bytes = conv.convert()
    out_dir_model.write_bytes(tflite_bytes)

    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    outs = interp.get_output_details()
    shapes = sorted(int(d["shape"][-1]) for d in outs)
    if shapes != [8, 8, 12]:
        raise RuntimeError(f"salidas inesperadas: {[(d['shape'], d['name']) for d in outs]}")
    # Semantica: la salida 12 es reconstruccion; las dos de 8 se distinguen
    # comparando contra mu/logvar de Keras sobre un vector de validacion.
    val_df = pd.read_csv(DATA_OUT / "val" / "windows_stride50.csv")
    Xv = apply_scaler(val_df[FEATURES].to_numpy(float), mean, std)
    x0 = Xv[0].astype(np.float32)
    kr, kmu, klv = model.predict(x0.reshape(1, -1), verbose=0)
    in_scale, in_zp = inp["quantization"]
    q0 = np.clip(np.round(x0 / in_scale) + in_zp, -128, 127).astype(np.int8)
    interp.set_tensor(inp["index"], q0.reshape(1, -1))
    interp.invoke()
    raw_outs = {}
    for d in outs:
        y = interp.get_tensor(d["index"]).reshape(-1).astype(np.float32)
        scale, zp = d["quantization"]
        raw_outs[int(d["shape"][-1])] = (y - zp) * scale
    # Ordenar las dos salidas de 8 por correlacion con mu/logvar de Keras.
    eights = [d for d in outs if int(d["shape"][-1]) == 8]
    e0 = _dequant([eights[0]], interp, {}) if False else None
    cand = []
    for d in eights:
        y = interp.get_tensor(d["index"]).reshape(-1).astype(np.float32)
        scale, zp = d["quantization"]
        cand.append((float(np.mean((y - zp) * scale - kmu.reshape(-1)) ** 2),
                     float(d["index"])))
    cand.sort()
    mu_det = next(d for d in eights if int(d["index"]) == cand[0][1])
    lv_det = next(d for d in eights if int(d["index"]) != cand[0][1])
    recon_det = next(d for d in outs if int(d["shape"][-1]) == 12)
    recon = (interp.get_tensor(recon_det["index"]).reshape(-1).astype(np.float32)
             - recon_det["quantization"][1]) * recon_det["quantization"][0]
    mu = (interp.get_tensor(mu_det["index"]).reshape(-1).astype(np.float32)
          - mu_det["quantization"][1]) * mu_det["quantization"][0]
    logvar = (interp.get_tensor(lv_det["index"]).reshape(-1).astype(np.float32)
              - lv_det["quantization"][1]) * lv_det["quantization"][0]
    score_fp32 = _score_from_outputs(x0, np.asarray(kr).reshape(-1),
                                     np.asarray(kmu).reshape(-1),
                                     np.asarray(klv).reshape(-1))
    score_int8 = _score_from_outputs(x0, recon, mu, logvar)
    golden = {
        "input_scaled": [float(v) for v in x0],
        "input_q": [int(v) for v in q0],
        "output_mu_q": [int(v) for v in (mu_det and interp.get_tensor(mu_det["index"]).reshape(-1))],
        "output_recon_q": [int(v) for v in interp.get_tensor(recon_det["index"]).reshape(-1)],
        "output_logvar_q": [int(v) for v in interp.get_tensor(lv_det["index"]).reshape(-1)],
        "score_fp32": score_fp32,
        "score_int8": score_int8,
        "names": {"mu": mu_det["name"], "recon": recon_det["name"],
                  "logvar": lv_det["name"]},
    }
    meta = {
        "plan": "fase1_v31_int8",
        "enmienda": 26,
        "model_fp32": str(TRAIN_OUT / "models" / "vae_seed42.keras"),
        "model_int8": str(out_dir_model),
        "int8_bytes": len(tflite_bytes),
        "n_outputs": len(outs),
        "outputs": [{"name": d["name"], "shape": [int(x) for x in d["shape"]],
                     "dtype": str(d["dtype"]), "quantization": [float(d["quantization"][0]),
                                                                 int(d["quantization"][1])]}
                    for d in outs],
        "semantic_order": {"mu_index": int(mu_det["index"]),
                           "recon_index": int(recon_det["index"]),
                           "logvar_index": int(lv_det["index"])},
        "input_quantization": [float(in_scale), int(in_zp)],
        "golden": golden,
        "score_diff_golden": float(abs(score_fp32 - score_int8)),
        "note": "verifica orden/semantica de salidas y paridad de un vector; falta TFLM en placa",
    }
    (out_dir / "v31_int8_parity.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[v31-int8] {len(tflite_bytes)} B -> {out_dir_model}; "
          f"score fp32={score_fp32:.6f} int8={score_int8:.6f}", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--model-out", type=Path, default=MODEL_OUT)
    args = ap.parse_args()
    run(out_dir=args.out_dir, model_out=args.model_out)


if __name__ == "__main__":
    main()
