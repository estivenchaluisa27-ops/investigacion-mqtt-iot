"""Recalibra el umbral p95 del AE-MQTT con scores TFLM reales en la placa.

El firmware se compila con `MQTTSTF_CALIB=1` (modo calibracion por consola:
lee 12 features escaladas por linea, llama a `infer_score_scaled` y responde
`SCORE <valor> <rc>`). Este script envia todas las ventanas benignas de
validacion del split agrupado (N=8749), guarda sus scores TFLM, recalcula
p95/p99 y evalua el umbral p95 en las 4677 ventanas de test (3554 benignas +
1123 de ataque) en la misma placa.

Uso:
  .venv\\Scripts\\python.exe -m src.calibrate_tflm --port COM3
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .baseline import _metrics, make_grouped_split
from .features import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "mqttset_windows.csv"
MODELS = ROOT / "models"
OUT = ROOT / "out"
PREV_THRESHOLD = 0.004542516078799963


def parse_score_line(line: str):
    """Devuelve (score, rc) si la linea es una respuesta SCORE valida."""
    parts = line.strip().split()
    if len(parts) != 3 or parts[0] != "SCORE":
        return None
    try:
        return float(parts[1]), int(parts[2])
    except ValueError:
        return None


def prepare_matrices():
    df = pd.read_csv(DATA)
    grouped, _ = make_grouped_split(df)
    val = grouped[(grouped["split"] == "val") & (grouped["label"] == 0)].reset_index(drop=True)
    test = grouped[grouped["split"] == "test"].reset_index(drop=True)
    scaler = json.loads((MODELS / "AE_MQTT_scaler.json").read_text(encoding="utf-8"))
    mean = np.asarray(scaler["mean"], dtype=float)
    std = np.asarray(scaler["std"], dtype=float)
    Xva = (val[list(FEATURE_NAMES)].to_numpy(dtype=float) - mean) / std
    Xte = (test[list(FEATURE_NAMES)].to_numpy(dtype=float) - mean) / std
    return val, Xva, test, Xte


def _encode_row(row) -> bytes:
    return (",".join(f"{float(v):.8g}" for v in row) + "\n").encode("ascii")


def _reset_board(ser) -> None:
    ser.setDTR(False)
    ser.setRTS(True)
    time.sleep(0.1)
    ser.setRTS(False)
    time.sleep(0.05)


def stream_scores(port: str, rows: np.ndarray, baud: int = 115200,
                  timeout: float = 5.0, progress_every: int = 1000) -> np.ndarray:
    """Reinicia la placa en modo calibracion y envia cada fila por UART."""
    import serial

    ser = serial.Serial(port, baud, timeout=0.2)
    try:
        ser.reset_input_buffer()
        _reset_board(ser)
        deadline = time.time() + 12.0
        ready = False
        while time.time() < deadline:
            raw = ser.readline()
            if raw and b"CALIB_READY" in raw:
                ready = True
                break
        if not ready:
            raise TimeoutError("La placa no anuncio CALIB_READY; verificar build MQTTSTF_CALIB=1 y COM")
        time.sleep(0.05)
        ser.reset_input_buffer()

        scores = np.empty(len(rows), dtype=float)
        for i, row in enumerate(rows):
            ser.write(_encode_row(row))
            done = False
            end = time.time() + timeout
            while time.time() < end:
                raw = ser.readline()
                if not raw:
                    continue
                line = raw.decode("ascii", errors="replace").strip()
                if line == "ERR":
                    raise ValueError(f"Placa respondio ERR en fila {i}")
                parsed = parse_score_line(line)
                if parsed is not None:
                    score, rc = parsed
                    if rc != 0:
                        raise RuntimeError(f"infer_score_scaled rc={rc} en fila {i}")
                    scores[i] = score
                    done = True
                    break
            if not done:
                raise TimeoutError(f"Sin respuesta SCORE en fila {i} tras {timeout}s")
            if progress_every and (i + 1) % progress_every == 0:
                print(f"  enviadas {i + 1}/{len(rows)}", flush=True)

        ser.write(b"END\n")
        deadline = time.time() + 5.0
        finished = False
        while time.time() < deadline:
            raw = ser.readline()
            if raw and b"CALIB_DONE" in raw:
                finished = True
                break
        if not finished:
            raise TimeoutError("La placa no anuncio CALIB_DONE")
        return scores
    finally:
        ser.close()


def thresholds_from_val(val_scores: np.ndarray) -> dict:
    return {
        "p95": float(np.percentile(val_scores, 95)),
        "p99": float(np.percentile(val_scores, 99)),
        "n_val_benign": int(len(val_scores)),
        "min": float(np.min(val_scores)),
        "median": float(np.median(val_scores)),
        "max": float(np.max(val_scores)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM3")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--out-json", default=str(OUT / "tflm_calibration.json"))
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    val, Xva, test, Xte = prepare_matrices()
    print(f"Validacion benigna: {len(Xva)} ventanas; test: {len(Xte)} ventanas", flush=True)

    print("Enviando validacion benigna a la placa...", flush=True)
    val_scores = stream_scores(args.port, Xva, args.baud)
    print("Enviando test a la placa...", flush=True)
    test_scores = stream_scores(args.port, Xte, args.baud)

    pd.DataFrame({"window_id": val["window_id"], "score_tflm": val_scores}).to_csv(
        OUT / "tflm_calibration_scores_val.csv", index=False)
    pd.DataFrame({
        "window_id": test["window_id"],
        "label": test["label"].astype(int),
        "attack_type": test["attack_type"],
        "score_tflm": test_scores,
    }).to_csv(OUT / "tflm_calibration_scores_test.csv", index=False)

    thr = thresholds_from_val(val_scores)
    yte = test["label"].to_numpy(dtype=int)
    at = test["attack_type"].to_numpy()
    rows = []
    for p in (95, 99):
        m = _metrics(yte, test_scores, thr[f"p{p}"], at, f"p{p}_tflm_placa")
        m["threshold_policy"] = f"p{p}_tflm_placa"
        rows.append(m)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / "tflm_metrics.csv", index=False)

    payload = {
        "device": "ESP32-S3 N16R8 COM3",
        "mode": "MQTTSTF_CALIB=1; scores TFLM reales via infer_score_scaled",
        "thresholds_tflm_placa": {str(k): v for k, v in thr.items() if k.startswith("p")},
        "val_distribution": thr,
        "previous_threshold_tflite_int8": PREV_THRESHOLD,
        "threshold_delta_vs_tflite": thr["p95"] - PREV_THRESHOLD,
        "n_val": int(len(val_scores)),
        "n_test": int(len(test_scores)),
        "n_test_benign": int((yte == 0).sum()),
        "n_test_attack": int((yte == 1).sum()),
        "metrics_p95": rows[0],
        "metrics_p99": rows[1],
        "note": ("Umbral p95/p99 de validacion benigna calculado con scores TFLM "
                 "del firmware en placa; las metricas de test se calculan sobre "
                 "los 4677 scores TFLM medidos en la misma placa."),
    }
    Path(args.out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({
        "thresholds_tflm_placa": payload["thresholds_tflm_placa"],
        "val_distribution": thr,
        "previous_threshold": PREV_THRESHOLD,
        "metrics_p95": {k: rows[0][k] for k in ("balanced_accuracy", "macro_f1",
                                                "fpr", "recall_attack",
                                                "precision_attack", "tp", "fp", "fn", "tn")},
        "metrics_p99": {k: rows[1][k] for k in ("balanced_accuracy", "macro_f1",
                                                "fpr", "recall_attack",
                                                "precision_attack", "tp", "fp", "fn", "tn")},
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
