"""Enmienda 45: evalua los dos esquemas registrados para la paridad INT8 de ae9_l.

S1 = INT8 completo (TFLITE_BUILTINS_INT8, I/O int8), representativo benigno
     estratificado de 4096 ventanas de conf42_ben_a fit (2048 uniformes +
     2048 del 10 % mas extremo por max|z|).
S2 = 16x8 (pesos INT8 por canal + activaciones INT16, I/O int16), mismo
     representativo.
Cada esquema calibra su propio umbral solo con benignos de conf42_ben_c+d
(tie-aware, 0.8 FA/h realizada) y se compara con float (tau_iguala congelado
de Enmienda 44) sobre las 89 472 ventanas puntuables de evaluacion:
  (a) coincidencia de decisiones >= 99.9 % en cada semilla
  (b) >= 95 % de las ventanas que alarma float tambien alarmadas por el esquema
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
import numpy as np
import pandas as pd
import tensorflow as tf

from .fase1_tau_protocol import exposure_hours, threshold_at_fa_per_hour
from .fase1_v44_signals import SIGNAL_NAMES, scorable_mask

ROOT = Path(__file__).resolve().parents[1]
V44 = ROOT / "out" / "fase1_v44_ae"
SIG = V44 / "signals"
OUT = ROOT / "out" / "fase1_v45_ae9_int8"
SCHEMES = ("S1_int8_full_rep4096", "S2_16x8_rep4096")
SEEDS = (42, 43, 44)
TARGET = 0.8
N_REP = 4096
EVAL_BENIGN = ("conf42_ben_b", "val11")
EVAL_ATTACK = ("attack_val8", "attack_val9", "attack_val10",
               "attack_val11", "attack_val12", "conf42_attack")


def load(name: str) -> pd.DataFrame:
    d = pd.read_csv(SIG / f"{name}.csv")
    return d[scorable_mask(d)].reset_index(drop=True)


def rep_indices(X_fit: np.ndarray, n: int = N_REP, seed: int = 45) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_each = n // 2
    uniform = rng.choice(len(X_fit), size=n_each, replace=False)
    mx = np.max(np.abs(X_fit), axis=1)
    top = np.flatnonzero(mx >= np.quantile(mx, 0.90))
    extreme = rng.choice(top, size=min(n_each, len(top)), replace=False)
    return np.concatenate([uniform, extreme])


def convert(model: keras.Model, Xrep: np.ndarray, scheme: str) -> bytes:
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]

    def gen():
        for i in range(len(Xrep)):
            yield [Xrep[i:i + 1].astype(np.float32)]

    conv.representative_dataset = gen
    if scheme.startswith("S1"):
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
    else:
        conv.target_spec.supported_ops = [
            tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8]
        conv.inference_input_type = tf.int16
        conv.inference_output_type = tf.int16
    return conv.convert()


def scores_tflite(tfl_bytes: bytes, Z: np.ndarray, batch: int = 4096) -> np.ndarray:
    interp = tf.lite.Interpreter(model_content=tfl_bytes)
    inp = interp.get_input_details()[0]
    outd = interp.get_output_details()[0]
    in_s, in_z = inp["quantization"]
    out_s, out_z = outd["quantization"]
    in_dtype = inp["dtype"]
    iinfo = np.iinfo(in_dtype)
    try:
        interp.resize_tensor_input(inp["index"], [batch, Z.shape[1]], strict=False)
        interp.allocate_tensors()
        batched = True
    except Exception:
        batched = False
        interp.allocate_tensors()
    out = np.empty(len(Z), dtype=float)
    if batched:
        for start in range(0, len(Z), batch):
            chunk = Z[start:start + batch]
            n = len(chunk)
            q = np.clip(np.round(chunk / in_s) + in_z, iinfo.min, iinfo.max).astype(in_dtype)
            if n < batch:
                pad = np.zeros((batch - n, Z.shape[1]), dtype=in_dtype)
                q = np.vstack([q, pad])
            interp.set_tensor(inp["index"], q)
            interp.invoke()
            y = interp.get_tensor(outd["index"])[:n].astype(np.float64)
            rec = (y - out_z) * out_s
            out[start:start + n] = np.mean((chunk - rec) ** 2, axis=1)
    else:
        for i in range(len(Z)):
            q = np.clip(np.round(Z[i] / in_s) + in_z, iinfo.min, iinfo.max).astype(in_dtype)
            interp.set_tensor(inp["index"], q.reshape(1, -1))
            interp.invoke()
            y = interp.get_tensor(outd["index"]).reshape(-1).astype(np.float64)
            rec = (y - out_z) * out_s
            out[i] = float(np.mean((Z[i] - rec) ** 2))
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ts = json.loads((V44 / "train_summary.json").read_text(encoding="utf-8"))
    scal = json.loads((V44 / "scaler_ae9.json").read_text(encoding="utf-8"))
    mean = np.asarray(scal["mean"], float)
    std = np.asarray(scal["std"], float)

    fit = load("conf42_ben_a")
    clients = sorted(fit["client_id"].astype(str).unique())
    val_clients = set(clients[::5])
    fit = fit[~fit["client_id"].astype(str).isin(val_clients)].reset_index(drop=True)
    X_fit = (fit[list(SIGNAL_NAMES)].to_numpy(float) - mean) / std
    ridx = rep_indices(X_fit)
    Xrep = X_fit[ridx]
    # representativo: solo benigno, sin calibracion ni ataque
    rep_meta = {"n": int(len(Xrep)),
                "n_uniform": int(N_REP // 2),
                "n_extreme": int(N_REP - N_REP // 2),
                "source": "conf42_ben_a fit (80% clientes)",
                "n_clients": int(fit.iloc[ridx]["client_id"].nunique()),
                "Xrep_min": float(Xrep.min()), "Xrep_max": float(Xrep.max()),
                "Xrep_p1": float(np.quantile(Xrep, 0.01)),
                "Xrep_p99": float(np.quantile(Xrep, 0.99))}

    cal = pd.concat([load("conf42_ben_c"), load("conf42_ben_d")], ignore_index=True)
    Zcal = (cal[list(SIGNAL_NAMES)].to_numpy(float) - mean) / std
    hours_cal = exposure_hours(cal)

    ben = pd.concat([load(b) for b in EVAL_BENIGN], ignore_index=True)
    atk = pd.concat([load(b) for b in EVAL_ATTACK], ignore_index=True)
    Zben = (ben[list(SIGNAL_NAMES)].to_numpy(float) - mean) / std
    Zatk = (atk[list(SIGNAL_NAMES)].to_numpy(float) - mean) / std
    rule_ben = ben["foreign_namespace_share"].astype(float).to_numpy() > 0
    rule_atk = atk["foreign_namespace_share"].astype(float).to_numpy() > 0
    n_ben, n_atk = len(ben), len(atk)

    summary = {"enmienda": 45, "arch": "ae9_l", "started_utc": datetime.now(timezone.utc).isoformat(),
               "rep": rep_meta, "cal_hours": hours_cal,
               "eval": {"benign_windows": int(n_ben), "attack_windows": int(n_atk),
                        "total_windows": int(n_ben + n_atk),
                        "benign_blocks": list(EVAL_BENIGN), "attack_blocks": list(EVAL_ATTACK)},
               "schemes": {}}
    for scheme in SCHEMES:
        summary["schemes"][scheme] = {}
        d = OUT / scheme
        d.mkdir(parents=True, exist_ok=True)

    for seed in SEEDS:
        model_path = V44 / "models" / f"ae9_l_seed{seed}.keras"
        model = keras.models.load_model(model_path, compile=False)
        # scores float (mismo modelo cargado, batched)
        rec_cal = model.predict(Zcal, batch_size=4096, verbose=0)
        sc_f_cal = np.mean((Zcal - rec_cal) ** 2, axis=1)
        rec_ben = model.predict(Zben, batch_size=4096, verbose=0)
        sc_f_ben = np.mean((Zben - rec_ben) ** 2, axis=1)
        rec_atk = model.predict(Zatk, batch_size=4096, verbose=0)
        sc_f_atk = np.mean((Zatk - rec_atk) ** 2, axis=1)
        tau_f = ts["architectures"]["ae9_l"][str(seed)]["thresholds"]["tau_iguala"]
        al_f_ben = (sc_f_ben >= tau_f) | rule_ben
        al_f_atk = (sc_f_atk >= tau_f) | rule_atk
        al_f = np.concatenate([al_f_ben, al_f_atk])

        for scheme in SCHEMES:
            tfl = convert(model, Xrep, scheme)
            (OUT / scheme / f"ae9_l_seed{seed}.tflite").write_bytes(tfl)
            interp = tf.lite.Interpreter(model_content=tfl)
            interp.allocate_tensors()
            inq = interp.get_input_details()[0]["quantization"]
            outq = interp.get_output_details()[0]["quantization"]
            del interp
            sc_cal = scores_tflite(tfl, Zcal)
            sc_ben = scores_tflite(tfl, Zben)
            sc_atk = scores_tflite(tfl, Zatk)
            tau_q = float(threshold_at_fa_per_hour(sc_cal[np.isfinite(sc_cal)],
                                                   hours_cal, TARGET))
            fa_cal = int(np.sum(sc_cal >= tau_q))
            al_q_ben = (sc_ben >= tau_q) | rule_ben
            al_q_atk = (sc_atk >= tau_q) | rule_atk
            al_q = np.concatenate([al_q_ben, al_q_atk])
            agree = float(np.mean(al_f == al_q))
            float_alarms = int(al_f.sum())
            both = int((al_f & al_q).sum())
            recall_of_float = float(both / max(float_alarms, 1))
            dis_ben = int((al_f_ben != al_q_ben).sum())
            dis_atk = int((al_f_atk != al_q_atk).sum())
            ben_fa_q = int(al_q_ben.sum())
            hours_ben = exposure_hours(ben)
            res = {
                "tflite_bytes": int(len(tfl)),
                "input_quant": [float(inq[0]), int(inq[1])],
                "output_quant": [float(outq[0]), int(outq[1])],
                "tau_float": float(tau_f), "tau_int8": tau_q,
                "fa_cal": fa_cal, "fa_per_hour_cal": float(fa_cal / hours_cal),
                "agreement": agree,
                "disagreements": int((al_f != al_q).sum()),
                "disagreements_benign": dis_ben, "disagreements_attack": dis_atk,
                "float_alarms": float_alarms,
                "float_alarm_recall_by_int8": recall_of_float,
                "int8_fa_benign_eval": ben_fa_q,
                "int8_fa_per_hour_benign_eval": float(ben_fa_q / hours_ben),
                "float_fa_per_hour_benign_eval": float(al_f_ben.sum() / hours_ben),
                "criterion_a_agreement_ge_999": bool(agree >= 0.999),
                "criterion_b_recall_ge_95": bool(recall_of_float >= 0.95),
                "seed_pass": bool(agree >= 0.999 and recall_of_float >= 0.95),
                "score_pearson_cal": float(np.corrcoef(sc_f_cal, sc_cal)[0, 1]),
            }
            summary["schemes"][scheme][str(seed)] = res
            print(f"[{scheme}] seed{seed} bytes={len(tfl)} tau_int8={tau_q:.5g} "
                  f"agree={agree:.5f} ({int((al_f != al_q).sum())} dis) "
                  f"recall_float_alarms={recall_of_float:.4f} pass={res['seed_pass']}",
                  flush=True)
        del model

    for scheme in SCHEMES:
        per = summary["schemes"][scheme]
        summary["schemes"][scheme]["all_seeds_pass"] = bool(
            all(per[str(s)]["seed_pass"] for s in SEEDS))
        summary["schemes"][scheme]["all_seeds_agreement_ge_999"] = bool(
            all(per[str(s)]["criterion_a_agreement_ge_999"] for s in SEEDS))
        summary["schemes"][scheme]["all_seeds_recall_ge_95"] = bool(
            all(per[str(s)]["criterion_b_recall_ge_95"] for s in SEEDS))
    summary["elapsed_sec"] = float(time.time() - t0)
    summary["finished_utc"] = datetime.now(timezone.utc).isoformat()
    (OUT / "summary_schemes.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("elapsed_sec", round(summary["elapsed_sec"], 1))


if __name__ == "__main__":
    main()
