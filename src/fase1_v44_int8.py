"""Enmienda 44: INT8 de la arquitectura AE seleccionada + paridad float/INT8.

Convierte los 3 modelos de la arquitectura elegida (semillas 42, 43, 44) a
INT8 full-integer con 512 vectores representativos benignos de entrenamiento;
mide tamano, parametros y paridad de score/alarma frente a float sobre una
muestra determinista de benignos de calibracion. No toca V1.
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
from scipy.stats import spearmanr

from .fase1_v44_signals import SIGNAL_NAMES, scorable_mask

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "fase1_v44_ae"
SIG = OUT / "signals"
INT8_DIR = OUT / "int8"
MODELS = OUT / "models"
SEEDS = (42, 43, 44)
N_REP = 512
N_PARITY = 5000


def rep_dataset(X: np.ndarray, n: int = N_REP):
    idx = np.linspace(0, len(X) - 1, min(n, len(X))).astype(int)
    for i in idx:
        yield [X[i:i + 1].astype(np.float32)]


def main() -> None:
    INT8_DIR.mkdir(parents=True, exist_ok=True)
    ts = json.loads((OUT / "train_summary.json").read_text(encoding="utf-8"))
    arch = ts["selection"]["selected"]
    scal = json.loads((OUT / "scaler_ae9.json").read_text(encoding="utf-8"))
    mean = np.asarray(scal["mean"], float)
    std = np.asarray(scal["std"], float)

    train = pd.read_csv(SIG / "conf42_ben_a.csv")
    train = train[scorable_mask(train)].reset_index(drop=True)
    clients = sorted(train["client_id"].astype(str).unique())
    val_clients = set(clients[::5])
    fit = train[~train["client_id"].astype(str).isin(val_clients)].reset_index(drop=True)
    X_fit = (fit[list(SIGNAL_NAMES)].to_numpy(float) - mean) / std

    cal = pd.concat([pd.read_csv(SIG / f"{b}.csv")
                     for b in ("conf42_ben_c", "conf42_ben_d")], ignore_index=True)
    cal = cal[scorable_mask(cal)].reset_index(drop=True)
    rng = np.random.default_rng(44)
    sample_idx = np.sort(rng.choice(len(cal), size=min(N_PARITY, len(cal)),
                                    replace=False))
    cal_s = cal.iloc[sample_idx].reset_index(drop=True)
    Z = (cal_s[list(SIGNAL_NAMES)].to_numpy(float) - mean) / std

    summary = {"plan": "fase1_v44_ae_int8", "enmienda": 44, "arch": arch,
               "seeds": list(SEEDS), "n_rep": N_REP, "parity_n": len(Z),
               "per_seed": {}}
    for seed in SEEDS:
        model_path = MODELS / f"{arch}_seed{seed}.keras"
        model = keras.models.load_model(model_path, compile=False)
        conv = tf.lite.TFLiteConverter.from_keras_model(model)
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = lambda: rep_dataset(X_fit, N_REP)
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
        tfl_bytes = conv.convert()
        out_path = INT8_DIR / f"{arch}_seed{seed}_int8.tflite"
        out_path.write_bytes(tfl_bytes)

        interp = tf.lite.Interpreter(model_content=tfl_bytes)
        interp.allocate_tensors()
        inp = interp.get_input_details()[0]
        outd = interp.get_output_details()[0]
        in_scale, in_zp = inp["quantization"]
        out_scale, out_zp = outd["quantization"]

        # score float
        rec_f = model.predict(Z, batch_size=1024, verbose=0)
        score_f = np.mean((Z - rec_f) ** 2, axis=1)
        # score int8
        score_q = np.empty(len(Z), dtype=float)
        for i in range(len(Z)):
            q = np.clip(np.round(Z[i] / in_scale) + in_zp, -128, 127).astype(np.int8)
            interp.set_tensor(inp["index"], q.reshape(1, -1))
            interp.invoke()
            y = interp.get_tensor(outd["index"]).reshape(-1).astype(np.float32)
            rec = (y - out_zp) * out_scale
            score_q[i] = float(np.mean((Z[i] - rec) ** 2))
        diff = score_q - score_f
        tau = ts["architectures"][arch][str(seed)]["thresholds"]["tau_iguala"]
        al_f = score_f >= tau
        al_q = score_q >= tau
        thr = ts["architectures"][arch][str(seed)]["thresholds"]
        summary["per_seed"][str(seed)] = {
            "model_fp32": str(model_path.relative_to(ROOT)),
            "model_int8": str(out_path.relative_to(ROOT)),
            "fp32_keras_bytes": int(model_path.stat().st_size),
            "int8_tflite_bytes": int(len(tfl_bytes)),
            "n_params": int(model.count_params()),
            "estimated_fp32_weights_bytes": int(model.count_params() * 4),
            "input_quantization": [float(in_scale), int(in_zp)],
            "output_quantization": [float(out_scale), int(out_zp)],
            "parity": {
                "pearson": float(np.corrcoef(score_f, score_q)[0, 1]),
                "spearman": float(spearmanr(score_f, score_q).statistic),
                "max_abs_score_diff": float(np.max(np.abs(diff))),
                "median_abs_score_diff": float(np.median(np.abs(diff))),
                "mean_abs_score_diff": float(np.mean(np.abs(diff))),
                "alarm_agreement_at_tau_iguala": float(np.mean(al_f == al_q)),
                "alarm_float_fa": int(al_f.sum()), "alarm_int8_fa": int(al_q.sum()),
                "tau_iguala": float(tau),
            },
        }
        print(f"[int8] {arch} seed{seed}: {len(tfl_bytes)} B; "
              f"Pearson={summary['per_seed'][str(seed)]['parity']['pearson']:.6f} "
              f"agree={summary['per_seed'][str(seed)]['parity']['alarm_agreement_at_tau_iguala']:.4f}",
              flush=True)
        del model, interp

    # memoria: medida vs estimada (no se mide arena TFLM en placa en esta prueba)
    summary["memory"] = {
        "measured_file_bytes": {str(s): summary["per_seed"][str(s)]["int8_tflite_bytes"]
                                for s in SEEDS},
        "measured_fp32_keras_bytes": {str(s): summary["per_seed"][str(s)]["fp32_keras_bytes"]
                                      for s in SEEDS},
        "estimated_tflm_arena_bytes": None,
        "estimated_tflm_arena_note": "no medida: requiere compilar TFLM en la placa; fuera de esta prueba",
        "estimated_per_client_state_bytes": {
            "baseline_medians_first20": "8 features con linea base (publish_rate, payload_len_mean, inter_arrival_mean_ms, qos_mean, retain_ratio, subscribe_rate, distinct_topics, topic_entropy) x 4 B = 32 B; mediana de las primeras 20 ventanas",
            "ma4_buffers": "8 senales con MA4 (cond, rate, payload, interval, qos, retain, subscribe, topics) x 4 valores x 4 B = 128 B",
            "window_counters": "~8 B",
            "total_estimated_per_client": "~168 B por cliente (estimacion teorica, no medida)",
        },
    }
    summary["board_signals"] = {
        "reuse_12_firmware_features": ["publish_rate", "subscribe_rate",
                                       "inter_arrival_mean_ms", "distinct_topics",
                                       "topic_entropy", "qos_mean", "retain_ratio",
                                       "payload_len_mean"],
        "new_on_board": {
            "s_cond": "payload_topic_eta2 + MA4: requiere asociar payload_len al topico dentro de la ventana (agrupacion por topico, suma/cuenta); no existe en el firmware actual de 12 features",
            "s_seq": "topic_repeat_run_mean_frac: rachas de topicos consecutivos; requiere secuencia de topicos en ventana (no en 12 features)",
            "s_rate,s_payload,s_interval,s_qos,s_retain,s_subscribe,s_topics": "desviacion |x - mediana(primeras 20 ventanas)| / sigma global con clip 4 y MA4; requiere guardar primeras 20 ventanas por cliente (o mediana online) y las constantes sigma congeladas",
            "sigma_constants": "9 escalas globales float32 = 36 B (fijas, de calibracion)",
            "namespace_rule": "foreign_namespace_share requiere conocer client_id y topic (ya disponible en el tap/gateway)",
        },
    }
    (INT8_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
