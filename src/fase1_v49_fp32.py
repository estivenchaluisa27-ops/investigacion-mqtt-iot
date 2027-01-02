"""Enmienda 49 paso 1: TFLite FP32 de los 2 modelos guardados + paridad.

No entrena ni cuantiza: convierte los .keras guardados a TFLite FP32 y aplica
los criterios fijados en Enmienda 48/49 en conf42_ben_b:
coincidencia >= 99.9 %, alarmas Keras cubiertas por TFLite >= 95 %,
Pearson >= 0.999; tau Keras y tau TFLite solo con conf42_ben_c (0.8 FA/h).
Si falla, devuelve codigo != 0 (PARAR).
"""
from __future__ import annotations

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
OUT = ROOT / "out" / "fase1_v49_fp32"
TARGET = 0.8
N_SAMPLE = 4096


def load_scaler(name: str):
    sc = json.loads((DEPLOY / "scalers" / f"{name}_scaler.json").read_text(encoding="utf-8"))
    return np.asarray(sc["mean_array"], float), np.asarray(sc["scale_array"], float)


def tflite_fp32_scores(tflite_bytes: bytes, X: np.ndarray) -> tuple[np.ndarray, dict]:
    det = tf.lite.Interpreter(model_content=tflite_bytes)
    det.allocate_tensors()
    inp = det.get_input_details()[0]
    outs = det.get_output_details()
    if len(outs) != 1:
        raise RuntimeError(f"se esperaba 1 salida, hay {len(outs)}")
    out = outs[0]
    if np.dtype(inp["dtype"]) != np.float32 or np.dtype(out["dtype"]) != np.float32:
        raise RuntimeError(f"dtypes inesperados: {inp['dtype']} -> {out['dtype']}")
    meta = {
        "input_shape": [int(v) for v in inp["shape"]],
        "input_dtype": str(inp["dtype"]),
        "output_shape": [int(v) for v in out["shape"]],
        "output_dtype": str(out["dtype"]),
        "n_outputs": len(outs),
        "quantization": [list(map(float, inp["quantization"])), list(map(float, out["quantization"]))],
    }
    scores = np.empty(len(X), dtype=float)
    for i in range(len(X)):
        x = X[i:i + 1].astype(np.float32)
        det.set_tensor(inp["index"], x)
        det.invoke()
        rec = det.get_tensor(out["index"]).reshape(-1).astype(np.float64)
        scores[i] = float(np.mean((x.reshape(-1).astype(np.float64) - rec) ** 2))
    meta["golden_recon"] = [float(v) for v in det.get_tensor(out["index"]).reshape(-1)] if len(X) else []
    return scores, meta


def run_model(name: str) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_data()
    cal, test = data["cal"], data["test"]
    mean, scale = load_scaler(name)
    model = keras.models.load_model(DEPLOY / "models" / f"{name}.keras", compile=False)
    X_cal = standardize(cal[F].to_numpy(float), mean, scale)
    X_test = standardize(test[F].to_numpy(float), mean, scale)

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_bytes = conv.convert()
    tflite_path = OUT / f"{name}_fp32.tflite"
    tflite_path.write_bytes(tflite_bytes)

    s_k_cal = score_model(model, X_cal)
    s_t_cal, meta = tflite_fp32_scores(tflite_bytes, X_cal)
    hours_cal = float(exposure_hours(cal))
    tau_k = float(threshold_at_fa_per_hour(s_k_cal, hours_cal, TARGET))
    tau_t = float(threshold_at_fa_per_hour(s_t_cal, hours_cal, TARGET))
    p95_k = float(np.percentile(s_k_cal, 95))
    p95_t = float(np.percentile(s_t_cal, 95))

    s_k_b = score_model(model, X_test)
    s_t_b, _ = tflite_fp32_scores(tflite_bytes, X_test)
    a_k = s_k_b >= tau_k
    a_t = s_t_b >= tau_t
    coinc = float(np.mean(a_k == a_t))
    n_alarm = int(a_k.sum())
    cover = float(np.mean(a_t[a_k])) if n_alarm else 1.0
    pear = float(np.corrcoef(s_k_b, s_t_b)[0, 1])
    p99 = float(np.percentile(np.abs(s_k_b - s_t_b), 99))
    mae = float(np.mean(np.abs(s_k_b - s_t_b)))
    maxabs = float(np.max(np.abs(s_k_b - s_t_b)))
    crit = {"coincidence_ge_99_9": bool(coinc >= 0.999),
            "keras_alarm_covered_ge_95": bool(cover >= 0.95),
            "pearson_ge_0_999": bool(pear >= 0.999)}
    ok = bool(all(crit.values()))
    a_k_c = s_k_cal >= tau_k
    a_t_c = s_t_cal >= tau_t
    payload = {
        "model": name,
        "tflite_fp32": str(tflite_path),
        "tflite_bytes": len(tflite_bytes),
        "conversion": "TFLiteConverter.from_keras_model sin optimizaciones (FP32)",
        "tflite_io": meta,
        "golden_first_test": {
            "input_scaled": [float(v) for v in X_test[0]],
            "score_keras": float(s_k_b[0]),
            "score_tflite_fp32": float(s_t_b[0]),
        },
        "tau": {
            "target_fa_per_hour": TARGET, "cal_block": "conf42_ben_c",
            "cal_windows": int(len(cal)), "cal_hours": hours_cal,
            "tau_keras_tie_0p8": tau_k, "tau_tflite_tie_0p8": tau_t,
            "p95_keras": p95_k, "p95_tflite": p95_t,
            "cal_fa_keras": int(a_k_c.sum()), "cal_fa_tflite": int(a_t_c.sum()),
            "cal_coincidence": float(np.mean(a_k_c == a_t_c)),
        },
        "parity_b": {
            "block": "conf42_ben_b", "n": int(len(test)),
            "coincidence": coinc, "n_keras_alarm": n_alarm,
            "n_tflite_alarm": int(a_t.sum()),
            "keras_alarm_covered_by_tflite": cover,
            "pearson": pear, "p99_abs_diff": p99, "mean_abs_diff": mae,
            "max_abs_diff": maxabs, "criteria": crit, "pass": ok,
        },
        "note": "FP32 TFLite; sin cuantizacion; criterios Enmienda 48/49",
    }
    (OUT / f"{name}_fp32_parity.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def sample(df, X, s_t, s_k, block):
        idx = np.linspace(0, len(X) - 1, N_SAMPLE).astype(int)
        out = pd.DataFrame(X[idx], columns=[f"x_{f}" for f in F])
        out.insert(0, "block", block)
        out.insert(1, "row_index", idx)
        out.insert(2, "client_id", df["client_id"].astype(str).to_numpy()[idx])
        out["host_tflite_fp32_score"] = s_t[idx]
        out["host_keras_score"] = s_k[idx]
        return out
    sc = pd.concat([sample(cal, X_cal, s_t_cal, s_k_cal, "conf42_ben_c"),
                    sample(test, X_test, s_t_b, s_k_b, "conf42_ben_b")], ignore_index=True)
    sc.to_csv(OUT / f"{name}_board_sample_fp32.csv", index=False)
    print(f"[{name}] fp32_tflite={len(tflite_bytes)} B tau_k={tau_k:.9g} tau_t={tau_t:.9g} "
          f"coinc={coinc:.6f} cover={cover:.6f} pearson={pear:.8f} maxabs={maxabs:.3g} pass={ok}",
          flush=True)
    return payload


def main() -> int:
    all_ok = True
    for name in ("fedavg_s45", "local_s42_n0"):
        r = run_model(name)
        all_ok = all_ok and r["parity_b"]["pass"]
    print("PARITY_FP32_PASS" if all_ok else "PARITY_FP32_FAIL", flush=True)
    return 0 if all_ok else 5


if __name__ == "__main__":
    raise SystemExit(main())
