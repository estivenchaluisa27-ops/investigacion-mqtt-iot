"""Enmienda 47, tarea 1: reproducir la incompatibilidad de val11 y attack_test.

AE12 centralizado en Keras (12 features, 20 epocas, batch 1024, Adam 1e-3, MSE),
semillas 42/43/44; escalador ajustado en conf42_ben_a (sigma=0 -> escala 1);
tau tie-aware a 0.8 FA/h en conf42_ben_c (procedimiento Enmienda 44).
Puntua SOLO ventanas benignas de conf42_ben_b, val11 y attack_test (label==0).
No toca FL ni local-only; no puntua ventanas de ataque.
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
from .fase1_v44_features import BLOCKS
from .features import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "fase1_v47_repro"
SEEDS = (42, 43, 44)
F = list(FEATURE_NAMES)


def load_block(name: str) -> pd.DataFrame:
    cap, sub, _ = BLOCKS[name]
    return pd.read_csv(ROOT / "out" / cap / sub / "windows_stride50.csv")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tr = load_block("conf42_ben_a")
    cal = load_block("conf42_ben_c")
    blocks = {
        "conf42_ben_b": load_block("conf42_ben_b"),
        "val11": load_block("val11"),
        "attack_test_benign": pd.read_csv(
            ROOT / "out" / "fase1_real_attacks" / "attack_test" / "windows_stride50.csv"),
    }
    blocks["attack_test_benign"] = blocks["attack_test_benign"][
        blocks["attack_test_benign"]["label"] == 0].reset_index(drop=True)

    Xtr = tr[F].to_numpy(float)
    mean = Xtr.mean(axis=0)
    std = Xtr.std(axis=0)
    const = std < 1e-12
    scale = np.where(const, 1.0, std)
    Ztr = (Xtr - mean) / scale
    Zcal = (cal[F].to_numpy(float) - mean) / scale
    hours_cal = exposure_hours(cal)

    summary = {
        "enmienda": 47, "task": 1, "model": "AE12 keras 12-32-16-8-16-32-12",
        "train_block": "conf42_ben_a", "epochs": 20, "batch": 1024,
        "lr": 1e-3, "seeds": list(SEEDS),
        "constant_features": [F[i] for i in range(len(F)) if const[i]],
        "scaler": {"mean": {F[i]: float(mean[i]) for i in range(len(F))},
                   "std": {F[i]: float(std[i]) for i in range(len(F))},
                   "scale_used": {F[i]: float(scale[i]) for i in range(len(F))}},
        "cal_hours": float(hours_cal),
        "blocks": {}, "per_seed": {},
    }
    for name, d in blocks.items():
        summary["blocks"][name] = {
            "rows": int(len(d)), "clients": int(d["client_id"].nunique()),
            "hours": float(exposure_hours(d)),
        }
    summary["blocks"]["conf42_ben_b"]["note"] = "benigno completo"
    summary["blocks"]["val11"]["note"] = "benigno completo"
    summary["blocks"]["attack_test_benign"]["note"] = "solo label==0 de attack_test"

    for seed in SEEDS:
        keras.utils.set_random_seed(seed)
        inp = keras.Input(shape=(len(F),))
        x = keras.layers.Dense(32, activation="relu")(inp)
        x = keras.layers.Dense(16, activation="relu")(x)
        x = keras.layers.Dense(8, activation="relu")(x)
        x = keras.layers.Dense(16, activation="relu")(x)
        x = keras.layers.Dense(32, activation="relu")(x)
        out = keras.layers.Dense(len(F), activation="linear")(x)
        model = keras.Model(inp, out)
        model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="mse")
        model.fit(Ztr, Ztr, epochs=20, batch_size=1024, verbose=0, shuffle=True)

        def score(Z: np.ndarray) -> np.ndarray:
            rec = model.predict(Z, batch_size=4096, verbose=0)
            return np.mean((Z - rec) ** 2, axis=1)

        s_cal = score(Zcal)
        tau = float(threshold_at_fa_per_hour(s_cal, hours_cal, 0.8))
        fa_cal = int(np.sum(s_cal >= tau))
        res = {
            "tau": tau, "fa_cal": fa_cal,
            "fa_per_hour_cal": float(fa_cal / hours_cal),
            "cal_frac_over_tau": float(np.mean(s_cal >= tau)),
            "n_params": int(model.count_params()),
            "blocks": {},
        }
        for name, d in blocks.items():
            Z = (d[F].to_numpy(float) - mean) / scale
            s = score(Z)
            over = s >= tau
            res["blocks"][name] = {
                "n_windows": int(len(d)),
                "n_clients": int(d["client_id"].nunique()),
                "hours": float(exposure_hours(d)),
                "over_tau": int(over.sum()),
                "frac_over_tau": float(over.mean()),
                "fa_per_hour": float(over.sum() / exposure_hours(d)),
                "score_median": float(np.median(s)),
                "score_max": float(np.max(s)),
            }
        summary["per_seed"][str(seed)] = res
        print(f"[seed {seed}] tau={tau:.6g} fa_cal={fa_cal} ({fa_cal/hours_cal:.3f}/h) | " +
              " | ".join(f"{k}: {v['frac_over_tau']:.4%} ({v['over_tau']}/{v['n_windows']})"
                         for k, v in res["blocks"].items()), flush=True)
        del model

    # agregado entre semillas
    agg = {}
    for name in blocks:
        vals = [summary["per_seed"][str(s)]["blocks"][name]["frac_over_tau"] for s in SEEDS]
        agg[name] = {"frac_over_tau_per_seed": vals,
                     "min": float(min(vals)), "max": float(max(vals))}
    summary["aggregate"] = agg
    # criterio de compatibilidad <=1 % en cada semilla
    crit = {}
    for name in blocks:
        per = [summary["per_seed"][str(s)]["blocks"][name]["frac_over_tau"] <= 0.01
               for s in SEEDS]
        crit[name] = {"le_1pct_each_seed": bool(all(per)), "per_seed": per}
    summary["criterion_le_1pct"] = crit
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    print("criterion:", {k: v["le_1pct_each_seed"] for k, v in crit.items()})
    print("constants:", summary["constant_features"])


if __name__ == "__main__":
    main()
