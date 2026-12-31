"""Desarrollo SOLO: fusion AE11 + max|z| y CUSUM por cliente en attack_test.

No es evaluacion final. Usa las particiones reales existentes y `attack_test`
como desarrollo. La fusion convierte cada score en p-valor empirico con
benignos de calibracion `cal_mix` (cal_near + cal_shift), toma el minimo y lo
recalibra contra la distribucion nula de calibracion.

CUSUM (Page) por cliente sobre ventanas stride 50 ordenadas por tiempo:
    e_t = -log(p_fusionado) ; S_t = max(0, S_{t-1} + e_t - k), k = 1.0
alarma si S_t > h; h se fija al p99 de S_t en `test` benigno (FPR realizado
<= 1 % en test). Es un piloto de desarrollo: 8 ventanas por cliente en
attack_test; las capturas finales deben ser mas largas.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd

from .baseline import _scaler_fit, train_ae
from .fase1_real_attack_eval import (ATTACKS, CAPTURE, FEATURE_SETS,
                                     threshold_at_fpr)
from .fase1_real_eval import EVAL_BLOCKS, load_partitions, max_abs_z
from .features import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "fase1_dev_fusion_cusum"
SEEDS = [42, 43, 44]


def empirical_p(cal: np.ndarray, x: np.ndarray) -> np.ndarray:
    cal_s = np.sort(np.asarray(cal, dtype=float))
    x = np.asarray(x, dtype=float)
    n = len(cal_s)
    # p = (1 + #{cal >= x}) / (n + 1), mayor score -> menor p
    ge = len(cal_s) - np.searchsorted(cal_s, x, side="left")
    return (1.0 + ge) / (n + 1.0)


def calibrate_fusion(cal_scores: dict[str, np.ndarray], S: dict[str, np.ndarray]):
    """Devuelve p_ae, p_rule, p_fused para cada bloque."""
    cal_ae = np.r_[S["cal_near"]["ae"], S["cal_shift"]["ae"]]
    cal_rule = np.r_[S["cal_near"]["rule"], S["cal_shift"]["rule"]]
    # p_min en calibracion para recalibrar el minimo
    p_ae_cal = empirical_p(cal_ae, cal_ae)
    p_rule_cal = empirical_p(cal_rule, cal_rule)
    p_min_cal = np.minimum(p_ae_cal, p_rule_cal)
    out = {}
    for k in S:
        p_ae = empirical_p(cal_ae, S[k]["ae"])
        p_rule = empirical_p(cal_rule, S[k]["rule"])
        p_min = np.minimum(p_ae, p_rule)
        # recalibrar: cuantos p_min de calibracion son <= p_min actual
        le = np.searchsorted(np.sort(p_min_cal), p_min, side="right")
        p_fused = (1.0 + le) / (len(p_min_cal) + 1.0)
        out[k] = {"ae": p_ae, "rule": p_rule,
                  "fused": p_fused, "p_min": p_min}
    return out


def cusum_sequence(times: np.ndarray, values: np.ndarray, k: float = 1.0):
    order = np.argsort(times)
    s = 0.0
    out = np.empty(len(values))
    for j, idx in enumerate(order):
        s = max(0.0, s + values[idx] - k)
        out[idx] = s
    return out


def cusum_block(df: pd.DataFrame, scores: np.ndarray, k: float = 1.0) -> np.ndarray:
    out = np.zeros(len(df))
    for _, idx in df.groupby("client_id").groups.items():
        idx = np.asarray(list(idx))
        out[idx] = cusum_sequence(df.loc[idx, "window_start_ms"].to_numpy(float),
                                  scores[idx], k=k)
    return out


def run(out_dir: Path = OUT) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = load_partitions(CAPTURE)
    att = pd.read_csv(ATTACKS)
    parts["attack_test"] = att
    y = att["label"].to_numpy() == 1
    fam = att["attack_family"].to_numpy()
    var = att["mimetismo"].to_numpy()

    Xall = {k: parts[k][list(FEATURE_NAMES)].to_numpy(dtype=float) for k in parts}
    mean_all, std_all = _scaler_fit(Xall["train"])
    std_all = np.where(std_all < 1e-8, 1.0, std_all)
    rule_scores = {k: max_abs_z(v, mean_all, std_all) for k, v in Xall.items()}

    rows = []
    for seed in SEEDS:
        features = FEATURE_SETS["ae11_nopayload"]
        X = {k: parts[k][features].to_numpy(dtype=float) for k in parts}
        mean, std = _scaler_fit(X["train"])
        std = np.where(std < 1e-8, 1.0, std)
        Z = {k: (v - mean) / std for k, v in X.items()}
        model = train_ae(Z["train"], Z["val"], seed)
        ae_scores = {k: np.mean((Z[k] - model.predict(Z[k], verbose=0)) ** 2, axis=1)
                     for k in Z}
        S = {k: {"ae": ae_scores[k], "rule": rule_scores[k]} for k in parts}
        P = calibrate_fusion({}, S)
        for method in ["ae", "rule", "fused"]:
            raw_score = {k: -np.log(np.clip(P[k][method], 1e-12, 1.0)) for k in P}
            # Sin CUSUM: igual FPR 1 % en test benigno
            thr = threshold_at_fpr(raw_score["test"], 0.01)
            det = {k: raw_score[k] >= thr for k in raw_score}
            rows.append(_metric_row(seed, method, "none", thr, det, att,
                                    parts, y, fam, var))
            # CUSUM sobre -log(p), k=1, h = p99 de S en test benigno
            S_cus = {k: cusum_block(parts[k], -np.log(P[k][method]), k=1.0)
                     for k in P}
            h = float(np.percentile(S_cus["test"], 99))
            detc = {k: S_cus[k] > h for k in S_cus}
            rows.append(_metric_row(seed, method, "cusum", h, detc, att,
                                    parts, y, fam, var))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out_dir / "fusion_cusum_metrics.csv", index=False)
    summary = metrics.groupby(["method", "cusum"]).agg(
        fpr_test=("fpr_test", "mean"),
        fpr_ood_near=("fpr_ood_near", "mean"),
        fpr_ood_shift=("fpr_ood_shift", "mean"),
        recall_all=("recall_all", "mean"),
        recall_no_subscribe=("recall_no_subscribe", "mean"),
        recall_L2=("recall_L2", "mean"),
        recall_compromised=("recall_compromised", "mean"),
        recall_flood=("recall_flood", "mean"),
        n_seeds=("seed", "nunique"),
    ).reset_index()
    summary.to_csv(out_dir / "fusion_cusum_summary.csv", index=False)
    out = {
        "plan": "fase1_dev_fusion_cusum",
        "scope": "DESARROLLO attack_test actual; no evaluacion final",
        "note": "CUSUM con 8 ventanas/cliente es piloto; requiere capturas largas.",
        "summary": summary.to_dict(orient="records"),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def _metric_row(seed, method, cusum, threshold, det, att, parts, y, fam, var):
    return {
        "seed": seed, "method": method, "cusum": cusum,
        "threshold": float(threshold),
        "fpr_test": float(det["test"].mean()),
        "fpr_ood_near": float(det["ood_near"].mean()),
        "fpr_ood_shift": float(det["ood_shift"].mean()),
        "recall_all": float(det["attack_test"][y].mean()),
        "recall_no_subscribe": float(det["attack_test"][y & (fam != "subscribe")].mean()),
        "recall_L2": float(det["attack_test"][y & (var == "L2")].mean()),
        "recall_compromised": float(det["attack_test"][y & (fam == "compromised")].mean()),
        "recall_flood": float(det["attack_test"][y & (fam == "flood")].mean()),
    }


def main() -> None:
    print(json.dumps(run(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
