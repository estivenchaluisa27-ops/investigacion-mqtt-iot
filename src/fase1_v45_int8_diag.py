"""Enmienda 45: diagnostico de la mala paridad INT8 de ae9_l (sin cambiar modelo).

Lee los .tflite INT8 ya generados (esquema 0 = full-int8 actual) y describe:
rangos de entrada/salida, saturacion de entrada, rango y paso de salida,
pesos cuantizados (por tensor o por canal), y como se reparte la discrepancia
float/INT8 (saturacion, ruido de salida simulado, acuerdo por tramos de score).
No convierte modelos nuevos ni reentrena nada.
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

from .fase1_v44_signals import SIGNAL_NAMES, scorable_mask

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "fase1_v44_ae"
SIG = OUT / "signals"
INT8 = OUT / "int8"
DIAG = ROOT / "out" / "fase1_v45_ae9_int8"
SEEDS = (42, 43, 44)
N = 5000


def main() -> None:
    DIAG.mkdir(parents=True, exist_ok=True)
    ts = json.loads((OUT / "train_summary.json").read_text(encoding="utf-8"))
    arch = "ae9_l"
    scal = json.loads((OUT / "scaler_ae9.json").read_text(encoding="utf-8"))
    mean = np.asarray(scal["mean"], float)
    std = np.asarray(scal["std"], float)

    cal = pd.concat([pd.read_csv(SIG / f"{b}.csv")
                     for b in ("conf42_ben_c", "conf42_ben_d")], ignore_index=True)
    cal = cal[scorable_mask(cal)].reset_index(drop=True)
    rng = np.random.default_rng(45)
    idx = np.sort(rng.choice(len(cal), size=N, replace=False))
    Q = cal.iloc[idx].reset_index(drop=True)
    Z = (Q[list(SIGNAL_NAMES)].to_numpy(float) - mean) / std

    train = pd.read_csv(SIG / "conf42_ben_a.csv")
    train = train[scorable_mask(train)].reset_index(drop=True)
    clients = sorted(train["client_id"].astype(str).unique())
    val_clients = set(clients[::5])
    fit = train[~train["client_id"].astype(str).isin(val_clients)].reset_index(drop=True)
    X_fit = (fit[list(SIGNAL_NAMES)].to_numpy(float) - mean) / std

    report: dict = {"arch": arch, "n_cal_sample": N,
                    "input_distribution_Z_cal": {}, "per_seed": {}}
    for j, c in enumerate(SIGNAL_NAMES):
        v = Z[:, j]
        report["input_distribution_Z_cal"][c] = {
            "min": float(np.min(v)), "p0.1": float(np.quantile(v, 0.001)),
            "p1": float(np.quantile(v, 0.01)), "p50": float(np.median(v)),
            "p99": float(np.quantile(v, 0.99)), "p99.9": float(np.quantile(v, 0.999)),
            "max": float(np.max(v)), "std": float(np.std(v)),
            "abs_gt_2": float(np.mean(np.abs(v) > 2.0)),
            "abs_gt_3": float(np.mean(np.abs(v) > 3.0)),
        }
    # distribucion del representativo usado (512 linspace de X_fit)
    rep_idx = np.linspace(0, len(X_fit) - 1, 512).astype(int)
    R = X_fit[rep_idx]
    report["rep512"] = {"min": float(R.min()), "max": float(R.max()),
                        "p1": float(np.quantile(R, 0.01)),
                        "p99": float(np.quantile(R, 0.99)),
                        "n_unique_clients": int(fit.iloc[rep_idx]["client_id"].nunique())}
    report["fit_distribution"] = {"min": float(X_fit.min()), "max": float(X_fit.max()),
                                  "p0.1": float(np.quantile(X_fit, 0.001)),
                                  "p99.9": float(np.quantile(X_fit, 0.999)),
                                  "abs_gt_2": float(np.mean(np.abs(X_fit) > 2.0)),
                                  "abs_gt_3": float(np.mean(np.abs(X_fit) > 3.0))}

    for seed in SEEDS:
        model_path = OUT / "models" / f"{arch}_seed{seed}.keras"
        tfl_path = INT8 / f"{arch}_seed{seed}_int8.tflite"
        model = keras.models.load_model(model_path, compile=False)
        recon_f = model.predict(Z, batch_size=1024, verbose=0)
        score_f = np.mean((Z - recon_f) ** 2, axis=1)
        tau_f = ts["architectures"][arch][str(seed)]["thresholds"]["tau_iguala"]

        tfl = tf.lite.Interpreter(model_content=tfl_path.read_bytes())
        tfl.allocate_tensors()
        inp = tfl.get_input_details()[0]
        outd = tfl.get_output_details()[0]
        in_s, in_z = inp["quantization"]
        out_s, out_z = outd["quantization"]
        in_lo = (-128 - in_z) * in_s
        in_hi = (127 - in_z) * in_s
        out_lo = (-128 - out_z) * out_s
        out_hi = (127 - out_z) * out_s

        # pesos: cuantizacion por tensor o por canal
        tfl2 = tf.lite.Interpreter(model_content=tfl_path.read_bytes())
        tfl2.allocate_tensors()
        details = tfl2.get_tensor_details()

        # puntajes int8 reales (ya calculados antes, se recalculan aqui)
        score_q = np.empty(N, dtype=float)
        for i in range(N):
            q = np.clip(np.round(Z[i] / in_s) + in_z, -128, 127).astype(np.int8)
            tfl.set_tensor(inp["index"], q.reshape(1, -1))
            tfl.invoke()
            y = tfl.get_tensor(outd["index"]).reshape(-1).astype(np.float32)
            rec = (y - out_z) * out_s
            score_q[i] = float(np.mean((Z[i] - rec) ** 2))

        # ruido de salida simulado: redondear la reconstruccion float a la rejilla int8
        rec_round = np.round(recon_f / out_s) * out_s
        score_outround = np.mean((Z - rec_round) ** 2, axis=1)

        # ruido de entrada simulado: cuantizar Z a la rejilla y usar modelo float
        Zq = np.clip(np.round(Z / in_s) + in_z, -128, 127)
        Zqd = (Zq - in_z) * in_s
        rec_in = model.predict(Zqd, batch_size=1024, verbose=0)
        score_inround = np.mean((Zqd - rec_in) ** 2, axis=1)

        al_f = score_f >= tau_f
        al_q = score_q >= tau_f
        miss = int((al_f & ~al_q).sum())
        extra = int((~al_f & al_q).sum())
        # acuerdo por tramos de score
        qs = np.quantile(score_f, [0, 0.5, 0.9, 0.99, 1.0])
        bands = []
        for a, b in zip(qs[:-1], qs[1:]):
            m = (score_f > a) & (score_f <= b)
            if m.sum() == 0:
                continue
            bands.append({"lo": float(a), "hi": float(b), "n": int(m.sum()),
                          "pearson": float(np.corrcoef(score_f[m], score_q[m])[0, 1])
                          if score_f[m].std() > 0 and score_q[m].std() > 0 else None,
                          "frac_int8_gt_tau_f": float((score_q[m] >= tau_f).mean())})

        report["per_seed"][str(seed)] = {
            "tau_float_iguala": float(tau_f),
            "input_quant": {"scale": float(in_s), "zp": int(in_z),
                            "range": [float(in_lo), float(in_hi)],
                            "frac_Z_saturated": float(np.mean((Z < in_lo) | (Z > in_hi))),
                            "frac_Z_saturated_gt_hi": float(np.mean(Z > in_hi)),
                            "frac_Z_saturated_lt_lo": float(np.mean(Z < in_lo))},
            "output_quant": {"scale": float(out_s), "zp": int(out_z),
                             "range": [float(out_lo), float(out_hi)],
                             "recon_float_min": float(recon_f.min()),
                             "recon_float_max": float(recon_f.max()),
                             "recon_float_p0.1": float(np.quantile(recon_f, 0.001)),
                             "recon_float_p99.9": float(np.quantile(recon_f, 0.999)),
                             "frac_recon_saturated": float(np.mean((recon_f < out_lo) | (recon_f > out_hi)))},
            "scores": {
                "float_p50": float(np.median(score_f)),
                "float_p90": float(np.quantile(score_f, 0.9)),
                "float_p99": float(np.quantile(score_f, 0.99)),
                "float_max": float(score_f.max()),
                "int8_p50": float(np.median(score_q)),
                "int8_p90": float(np.quantile(score_q, 0.9)),
                "int8_p99": float(np.quantile(score_q, 0.99)),
                "int8_max": float(score_q.max()),
                "ratio_int8_over_float_median": float(np.median(score_q) / max(np.median(score_f), 1e-12)),
                "alarm_float": int(al_f.sum()), "alarm_int8_at_tau_f": int(al_q.sum()),
                "miss_float_alarm_int8_no": miss, "extra_int8_alarm_float_no": extra,
                "agreement": float(np.mean(al_f == al_q)),
                "recall_of_float_alarms_by_int8": float((al_f & al_q).sum() / max(al_f.sum(), 1)),
            },
            "decomposition": {
                "pearson_raw": float(np.corrcoef(score_f, score_q)[0, 1]),
                "pearson_outround_only": float(np.corrcoef(score_f, score_outround)[0, 1]),
                "pearson_inround_only": float(np.corrcoef(score_f, score_inround)[0, 1]),
                "median_ratio_outround": float(np.median(score_outround) / max(np.median(score_f), 1e-12)),
                "median_ratio_inround": float(np.median(score_inround) / max(np.median(score_f), 1e-12)),
                "median_ratio_full_int8": float(np.median(score_q) / max(np.median(score_f), 1e-12)),
            },
            "agreement_by_score_band": bands,
            "weight_tensors": [
                {"name": d["name"], "shape": [int(x) for x in d["shape"]],
                 "dtype": str(d["dtype"]).split(".")[-1],
                 "quantization": [float(x) for x in d["quantization"]]}
                for d in details if len(d["shape"]) == 2 and d["dtype"] == np.int8
            ][:8],
        }
        print(f"[diag] seed{seed} in=[{in_lo:.2f},{in_hi:.2f}] satZ={np.mean((Z<in_lo)|(Z>in_hi)):.4%} "
              f"out=[{out_lo:.2f},{out_hi:.2f}] step={out_s:.4f} tau={tau_f:.4g} "
              f"miss={miss} extra={extra} agree={np.mean(al_f == al_q):.4f}", flush=True)
        del model

    (DIAG / "diagnostico.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
