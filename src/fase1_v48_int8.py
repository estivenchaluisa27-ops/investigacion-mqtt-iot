"""Enmienda 48: INT8 de los 2 modelos reconstruidos + tau benigno + paridad.

Criterios fijados antes en Enmienda 48:
- INT8 full-integer post-entrenamiento con 512 ventanas benignas de conf42_ben_a
  (muestra equiespaciada determinista, solo benigno).
- tau FP32 y tau INT8 tie-aware 0.8 FA/h SOLO con conf42_ben_c (76.61 h).
- Paridad FP32/INT8 en conf42_ben_b (51 072 benignas): coincidencia >= 99.9 %,
  alarmas FP32 cubiertas por INT8 >= 95 %, Pearson >= 0.999.
Si falla cualquiera, devuelve codigo != 0 (PARAR).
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

from .fase1_tau_protocol import exposure_hours, threshold_at_fa_per_hour
from .fase1_v47_fl import F, load_data, score_model, standardize

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "out" / "fase1_v48_deploy"
OUT = ROOT / "out" / "fase1_v48_int8"
MODELS = [("fedavg_s45", "fedavg_s45"), ("local_s42_n0", "local_s42_n0")]
TARGET = 0.8
N_REP = 512
N_SAMPLE = 4096


def load_scaler(name: str):
    sc = json.loads((DEPLOY / "scalers" / f"{name}_scaler.json").read_text(encoding="utf-8"))
    return np.asarray(sc["mean_array"], float), np.asarray(sc["scale_array"], float)


def rep_dataset(X: np.ndarray, n: int = N_REP):
    idx = np.linspace(0, len(X) - 1, min(n, len(X))).astype(int)
    for i in idx:
        yield [X[i:i + 1].astype(np.float32)]


def convert_int8(model, X_train_scaled: np.ndarray) -> bytes:
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: rep_dataset(X_train_scaled, N_REP)
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


def int8_scores(tflite_bytes: bytes, X: np.ndarray) -> tuple[np.ndarray, dict]:
    det = tf.lite.Interpreter(model_content=tflite_bytes)
    det.allocate_tensors()
    inp = det.get_input_details()[0]
    outs = det.get_output_details()
    if len(outs) != 1:
        raise RuntimeError(f"se esperaba 1 salida, hay {len(outs)}")
    out = outs[0]
    if tuple(inp["shape"]) != (1, len(F)) or tuple(out["shape"]) != (1, len(F)):
        raise RuntimeError(f"shapes inesperados: in={inp['shape']} out={out['shape']}")
    in_scale, in_zp = inp["quantization"]
    out_scale, out_zp = out["quantization"]
    meta = {
        "input_shape": [int(v) for v in inp["shape"]],
        "input_dtype": str(inp["dtype"]),
        "input_quantization": [float(in_scale), int(in_zp)],
        "output_shape": [int(v) for v in out["shape"]],
        "output_dtype": str(out["dtype"]),
        "output_quantization": [float(out_scale), int(out_zp)],
        "n_outputs": len(outs),
    }
    scores = np.empty(len(X), dtype=float)
    recon_q = None
    for i in range(len(X)):
        x = X[i].astype(np.float32)
        q = np.clip(np.round(x / in_scale) + in_zp, -128, 127).astype(np.int8)
        det.set_tensor(inp["index"], q.reshape(1, -1))
        det.invoke()
        raw = det.get_tensor(out["index"]).reshape(-1)
        if i == 0:
            recon_q = raw.astype(np.int8).copy()
        recon = (raw.astype(np.float32) - out_zp) * out_scale
        scores[i] = float(np.mean((x - recon) ** 2))
    meta["golden_recon_q"] = [int(v) for v in recon_q]
    return scores, meta


def fmt_float(v: float) -> str:
    return f"{float(v):.9g}"


def run_model(name: str) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_data()
    cal, test, train = data["cal"], data["test"], data["train"]
    mean, scale = load_scaler(name)
    model = keras.models.load_model(DEPLOY / "models" / f"{name}.keras", compile=False)
    X_train = standardize(train[F].to_numpy(float), mean, scale)
    X_cal = standardize(cal[F].to_numpy(float), mean, scale)
    X_test = standardize(test[F].to_numpy(float), mean, scale)
    tflite_bytes = convert_int8(model, X_train)
    tflite_path = OUT / f"{name}.tflite"
    tflite_path.write_bytes(tflite_bytes)

    s_fp_cal = score_model(model, X_cal)
    s_i8_cal, meta = int8_scores(tflite_bytes, X_cal)
    hours_cal = float(exposure_hours(cal))
    tau_fp = float(threshold_at_fa_per_hour(s_fp_cal, hours_cal, TARGET))
    tau_i8 = float(threshold_at_fa_per_hour(s_i8_cal, hours_cal, TARGET))
    p95_fp = float(np.percentile(s_fp_cal, 95))
    p95_i8 = float(np.percentile(s_i8_cal, 95))

    s_fp_b = score_model(model, X_test)
    s_i8_b, _ = int8_scores(tflite_bytes, X_test)
    a_fp = s_fp_b >= tau_fp
    a_i8 = s_i8_b >= tau_i8
    coinc = float(np.mean(a_fp == a_i8))
    n_fp_alarm = int(a_fp.sum())
    cover = float(np.mean(a_i8[a_fp])) if n_fp_alarm else 1.0
    pear = float(np.corrcoef(s_fp_b, s_i8_b)[0, 1])
    p99 = float(np.percentile(np.abs(s_fp_b - s_i8_b), 99))
    mae = float(np.mean(np.abs(s_fp_b - s_i8_b)))
    crit = {"coincidence_ge_99_9": bool(coinc >= 0.999),
            "float_alarm_covered_ge_95": bool(cover >= 0.95),
            "pearson_ge_0_999": bool(pear >= 0.999)}
    parity_pass = bool(all(crit.values()))

    # vector dorado (primera ventana benigna de conf42_ben_b)
    x0 = X_test[0].astype(np.float32)
    in_scale, in_zp = meta["input_quantization"]
    out_scale, out_zp = meta["output_quantization"]
    q0 = np.clip(np.round(x0 / in_scale) + in_zp, -128, 127).astype(np.int8)
    det = tf.lite.Interpreter(model_content=tflite_bytes)
    det.allocate_tensors()
    inp = det.get_input_details()[0]
    det.set_tensor(inp["index"], q0.reshape(1, -1))
    det.invoke()
    out = det.get_output_details()[0]
    recall = (det.get_tensor(out["index"]).reshape(-1).astype(np.float32) - out_zp) * out_scale
    golden = {
        "input_scaled": [float(v) for v in x0],
        "input_q": [int(v) for v in q0],
        "output_recon_q": [int(v) for v in det.get_tensor(out["index"]).reshape(-1)],
        "score_fp32": float(s_fp_b[0]),
        "score_int8": float(s_i8_b[0]),
        "score_int8_recomputed": float(np.mean((x0 - recall) ** 2)),
    }

    # muestra benigna para paridad PC/placa (4096 de cal + 4096 de test)
    def sample(df, X, scores_i8, scores_fp, block):
        idx = np.linspace(0, len(X) - 1, N_SAMPLE).astype(int)
        out = pd.DataFrame(X[idx], columns=[f"x_{f}" for f in F])
        out.insert(0, "block", block)
        out.insert(1, "row_index", idx)
        out.insert(2, "client_id", df["client_id"].astype(str).to_numpy()[idx])
        out["host_int8_score"] = scores_i8[idx]
        out["host_fp32_score"] = scores_fp[idx]
        return out
    sc = pd.concat([sample(cal, X_cal, s_i8_cal, s_fp_cal, "conf42_ben_c"),
                    sample(test, X_test, s_i8_b, s_fp_b, "conf42_ben_b")],
                   ignore_index=True)
    sc.to_csv(OUT / f"{name}_board_sample.csv", index=False)

    # verificacion extra en cal (descriptiva)
    a_fp_c = s_fp_cal >= tau_fp
    a_i8_c = s_i8_cal >= tau_i8
    payload = {
        "model": name,
        "tflite": str(tflite_path),
        "tflite_bytes": len(tflite_bytes),
        "representative": {"block": "conf42_ben_a", "n": N_REP, "benign_only": True,
                           "sampling": "indices linspace(0, n_train-1, 512) equiespaciados"},
        "tflite_io": meta,
        "golden": golden,
        "tau": {
            "target_fa_per_hour": TARGET, "cal_block": "conf42_ben_c",
            "cal_windows": int(len(cal)), "cal_hours": hours_cal,
            "tau_fp32_tie_0p8": tau_fp, "tau_int8_tie_0p8": tau_i8,
            "p95_fp32": p95_fp, "p95_int8": p95_i8,
            "cal_fa_fp32": int(a_fp_c.sum()), "cal_fa_int8": int(a_i8_c.sum()),
            "cal_coincidence": float(np.mean(a_fp_c == a_i8_c)),
        },
        "parity_b": {
            "block": "conf42_ben_b", "n": int(len(test)),
            "coincidence": coinc, "n_fp32_alarm": n_fp_alarm,
            "n_int8_alarm": int(a_i8.sum()),
            "float_alarm_covered_by_int8": cover,
            "pearson": pear, "p99_abs_diff": p99, "mean_abs_diff": mae,
            "criteria": crit, "pass": parity_pass,
        },
    }
    (OUT / f"{name}_parity.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{name}] tflite={len(tflite_bytes)} B tau_fp={tau_fp:.9g} tau_i8={tau_i8:.9g} "
          f"coinc={coinc:.6f} cover={cover:.6f} pearson={pear:.6f} pass={parity_pass}", flush=True)
    return payload


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=[m[0] for m in MODELS])
    args = ap.parse_args()
    all_pass = True
    for name in args.models:
        r = run_model(name)
        all_pass = all_pass and r["parity_b"]["pass"]
    print("PARITY_PASS" if all_pass else "PARITY_FAIL", flush=True)
    return 0 if all_pass else 4


if __name__ == "__main__":
    raise SystemExit(main())
