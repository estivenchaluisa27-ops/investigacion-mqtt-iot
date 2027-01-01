"""Enmienda 44: entrena AE de 9 senales (3 arquitecturas x 3 semillas).

Solo benignos. Entrena con conf42_ben_a (split interno por cliente 80/20 para
early stopping); calibra umbral solo con conf42_ben_c+d (mismo procedimiento
y objetivo 0.8 FA/h que HSD) y elige arquitectura solo con val9+val10
(benignos), sin mirar bloques de ataque. Datos quemados; exploratorio.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd

from .fase1_tau_protocol import (
    count_fa,
    exposure_hours,
    threshold_at_fa_per_hour,
    threshold_cluster_bootstrap,
)
from .fase1_v44_signals import SIGNAL_NAMES, scorable_mask

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "fase1_v44_ae"
SIG = OUT / "signals"
MODELS = OUT / "models"
V3 = ROOT / "out" / "fase1_v3_train"

SEEDS = (42, 43, 44)
ARCHS: dict[str, tuple[int, int, int]] = {
    "ae9_s": (16, 8, 4),
    "ae9_m": (32, 16, 8),
    "ae9_l": (64, 32, 8),
}
TARGET = 0.8
ALPHA = 0.95
N_BOOT = 400
BOOT_SEED = 0
EPOCHS = 100
BATCH = 256
PATIENCE = 10
VAL_FRAC_CLIENTS = 0.2

TRAIN_BLOCK = "conf42_ben_a"
CAL_BLOCKS = ("conf42_ben_c", "conf42_ben_d")
SELECT_BLOCKS = ("val9", "val10")
BASE12 = [
    "publish_rate", "subscribe_rate", "inter_arrival_mean_ms",
    "inter_arrival_std_ms", "topic_len_mean", "topic_depth_mean",
    "distinct_topics", "topic_entropy", "qos_mean", "retain_ratio",
    "payload_len_mean", "payload_len_std",
]


def load_blocks(names: tuple[str, ...]) -> pd.DataFrame:
    return pd.concat([pd.read_csv(SIG / f"{n}.csv") for n in names],
                     ignore_index=True)


def build_ae9(arch: str, seed: int):
    import tensorflow as tf
    import keras
    tf.keras.utils.set_random_seed(seed)
    keras.utils.set_random_seed(seed)
    np.random.seed(seed)
    h1, h2, bn = ARCHS[arch]
    inp = keras.Input(shape=(len(SIGNAL_NAMES),), name="input")
    x = keras.layers.Dense(h1, activation="relu", name="enc1")(inp)
    x = keras.layers.Dense(h2, activation="relu", name="enc2")(x)
    x = keras.layers.Dense(bn, activation="relu", name="bottleneck")(x)
    x = keras.layers.Dense(h2, activation="relu", name="dec1")(x)
    x = keras.layers.Dense(h1, activation="relu", name="dec2")(x)
    out = keras.layers.Dense(len(SIGNAL_NAMES), activation="linear", name="recon")(x)
    m = keras.Model(inp, out, name=f"ae9_{arch}_seed{seed}")
    m.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="mse")
    return m


def score_ae(model, X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    Z = (X.astype(float) - mean) / std
    rec = model.predict(Z, batch_size=1024, verbose=0)
    return np.mean((Z - rec) ** 2, axis=1)


def calibrate(df_scorable: pd.DataFrame, score: np.ndarray) -> dict[str, Any]:
    hours = exposure_hours(df_scorable)
    tau_b = threshold_cluster_bootstrap(
        df_scorable[["client_id", "window_start_ms", "window_end_ms"]].copy(),
        score, TARGET, alpha=ALPHA, n_boot=N_BOOT, seed=BOOT_SEED)
    fa_b = count_fa(score, tau_b)
    ok = np.isfinite(score)
    tau_eq = float(threshold_at_fa_per_hour(score[ok], hours, TARGET))
    fa_eq = count_fa(score, tau_eq)
    return {
        "hours_cal": float(hours),
        "tau_bootstrap": float(tau_b),
        "fa_cal_bootstrap": int(fa_b),
        "fa_per_hour_cal_bootstrap": float(fa_b / hours),
        "tau_iguala": float(tau_eq),
        "fa_cal_iguala": int(fa_eq),
        "fa_per_hour_cal_iguala": float(fa_eq / hours),
    }


def benign_fa(df: pd.DataFrame, score: np.ndarray, tau: float,
              rule: np.ndarray) -> dict[str, Any]:
    hours = exposure_hours(df)
    alarm = (score >= tau) | rule
    fa = int(alarm.sum())
    return {"hours": float(hours), "fa": fa,
            "fa_per_hour": float(fa / hours) if hours else float("nan")}


def main() -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    train = load_blocks((TRAIN_BLOCK,))
    train = train[scorable_mask(train)].reset_index(drop=True)
    cal = load_blocks(CAL_BLOCKS)
    cal = cal[scorable_mask(cal)].reset_index(drop=True)
    sel = load_blocks(SELECT_BLOCKS)
    sel = sel[scorable_mask(sel)].reset_index(drop=True)

    # split interno por cliente 80/20
    clients = sorted(train["client_id"].astype(str).unique())
    val_clients = set(clients[::5])
    is_val = train["client_id"].astype(str).isin(val_clients).to_numpy()
    fit = train[~is_val].reset_index(drop=True)
    vald = train[is_val].reset_index(drop=True)
    X_fit = fit[list(SIGNAL_NAMES)].to_numpy(float)
    X_val = vald[list(SIGNAL_NAMES)].to_numpy(float)
    mean = X_fit.mean(axis=0)
    std = X_fit.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    Z_fit = (X_fit - mean) / std
    Z_val = (X_val - mean) / std

    scaler = {"features": list(SIGNAL_NAMES), "mean": mean.tolist(),
              "std": std.tolist()}
    (OUT / "scaler_ae9.json").write_text(json.dumps(scaler, indent=2), encoding="utf-8")

    results: dict[str, Any] = {"architectures": {}, "old_ae12": {},
                               "hsd_altz4_copy": {}}
    import keras
    es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE,
                                       restore_best_weights=True)

    for arch in ARCHS:
        results["architectures"][arch] = {}
        for seed in SEEDS:
            model = build_ae9(arch, seed)
            hist = model.fit(Z_fit, Z_fit, validation_data=(Z_val, Z_val),
                             epochs=EPOCHS, batch_size=BATCH, verbose=0,
                             callbacks=[es])
            path = MODELS / f"{arch}_seed{seed}.keras"
            model.save(path)
            n_params = int(model.count_params())
            cal_score = score_ae(model, cal[list(SIGNAL_NAMES)].to_numpy(float),
                                 mean, std)
            thr = calibrate(cal, cal_score)
            sel_score = score_ae(model, sel[list(SIGNAL_NAMES)].to_numpy(float),
                                 mean, std)
            sel_rule = sel["foreign_namespace_share"].astype(float).to_numpy() > 0
            sel_b = benign_fa(sel, sel_score, thr["tau_bootstrap"], sel_rule)
            sel_eq = benign_fa(sel, sel_score, thr["tau_iguala"], sel_rule)
            results["architectures"][arch][str(seed)] = {
                "model": str(path.relative_to(ROOT)),
                "n_params": n_params,
                "epochs_ran": int(len(hist.history["loss"])),
                "best_val_loss": float(np.min(hist.history["val_loss"])),
                "thresholds": thr,
                "selection_fa_bootstrap": sel_b,
                "selection_fa_iguala": sel_eq,
            }
            print(f"[train] {arch} seed{seed}: params={n_params} "
                  f"epochs={len(hist.history['loss'])} "
                  f"tau_b={thr['tau_bootstrap']:.6g} "
                  f"sel_fa/h_b={sel_b['fa_per_hour']:.3f}", flush=True)
            del model

    # --- AE antiguo (12 features): modelos v3 congelados + escalador raw12 ---
    sc = json.loads((V3 / "scalers.json").read_text(encoding="utf-8"))["raw12"]
    m12 = np.asarray(sc["mean"], float)
    s12 = np.asarray(sc["std"], float)
    s12 = np.where(s12 < 1e-8, 1.0, s12)
    for seed in SEEDS:
        model = keras.models.load_model(V3 / "models" / f"ae12_seed{seed}.keras")
        cal_score = score_ae(model, cal[BASE12].to_numpy(float), m12, s12)
        thr = calibrate(cal, cal_score)
        sel_score = score_ae(model, sel[BASE12].to_numpy(float), m12, s12)
        sel_rule = sel["foreign_namespace_share"].astype(float).to_numpy() > 0
        sel_b = benign_fa(sel, sel_score, thr["tau_bootstrap"], sel_rule)
        results["old_ae12"][str(seed)] = {
            "model": str((V3 / "models" / f"ae12_seed{seed}.keras").relative_to(ROOT)),
            "n_params": int(model.count_params()),
            "thresholds": thr,
            "selection_fa_bootstrap": sel_b,
        }
        print(f"[old] ae12 seed{seed}: tau_b={thr['tau_bootstrap']:.6g} "
              f"sel_fa/h_b={sel_b['fa_per_hour']:.3f}", flush=True)
        del model

    # --- HSD y Alt-Z4: copias recalibradas sobre conf42_ben_c+d ---
    for name, col in (("hsd", "u_comb"), ("altz4", "alt4")):
        score = pd.to_numeric(cal[col], errors="coerce").to_numpy(float)
        ok = np.isfinite(score)
        thr = calibrate(cal[ok], score[ok])
        sel_score = pd.to_numeric(sel[col], errors="coerce").to_numpy(float)
        sel_mask = np.isfinite(sel_score)
        sel_rule = sel["foreign_namespace_share"].astype(float).to_numpy() > 0
        sel_b = benign_fa(sel[sel_mask], sel_score[sel_mask],
                          thr["tau_bootstrap"], sel_rule[sel_mask])
        results["hsd_altz4_copy"][name] = {"thresholds": thr,
                                           "selection_fa_bootstrap": sel_b}
        print(f"[copy] {name}: tau_b={thr['tau_bootstrap']:.6g} "
              f"fa/h_cal={thr['fa_per_hour_cal_bootstrap']:.3f}", flush=True)

    # --- seleccion de arquitectura (solo benignos val9+val10) ---
    sel_table = {}
    for arch in ARCHS:
        vals = [results["architectures"][arch][str(s)]["selection_fa_bootstrap"]["fa_per_hour"]
                for s in SEEDS]
        params = results["architectures"][arch][str(SEEDS[0])]["n_params"]
        sel_table[arch] = {"mean_fa_per_hour_selection": float(np.mean(vals)),
                           "per_seed": [float(x) for x in vals],
                           "n_params": int(params)}
    order = sorted(ARCHS, key=lambda a: (sel_table[a]["mean_fa_per_hour_selection"],
                                         sel_table[a]["n_params"]))
    best = order[0]
    best_rate = sel_table[best]["mean_fa_per_hour_selection"]
    tied = [a for a in ARCHS
            if sel_table[a]["mean_fa_per_hour_selection"] - best_rate < 0.05]
    selected = sorted(tied, key=lambda a: sel_table[a]["n_params"])[0]
    results["selection"] = {
        "rule": "menor FA/h media en val9+val10 con tau_bootstrap; empate <0.05 FA/h -> menos parametros",
        "table": sel_table, "order": order, "tied": tied, "selected": selected}
    (OUT / "train_summary.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SELECTED:", selected, "tied:", tied, flush=True)


if __name__ == "__main__":
    main()
