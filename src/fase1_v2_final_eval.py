"""Fase 1 v2 - evaluacion final congelada (NO usar en desarrollo).

Se ejecuta una sola vez tras congelar el protocolo v2 y capturar `final_test`.
Carga particiones benignas v2 (con suscripciones benignas) y el test
escalonado (32 benignos + 32 que pasan a comprometidos tras 1200 publishes).
Compara, con CUSUM por cliente aplicado a todos:
  - AE12 (principal)
  - AE11 (ablacion predeclarada)
  - max|z| 12 (regla)
  - fusion AE11 + max|z| (p-valores empiricos calibrados en cal_mix)
Metricas: recall global y por tipo (L2 / L1_sub), FPR de ventana benigna,
falsas alarmas por hora (exposicion = suma de duraciones de ventanas benignas),
operando a igual FA/h (objetivo 1.0/h) y tambien a FPR 1 % de ventana.

Uso:
    .venv\\Scripts\\python.exe -m src.fase1_v2_final_eval
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd

from .baseline import _scaler_fit, train_ae
from .fase1_real_attack_eval import threshold_at_fpr
from .fase1_real_eval import max_abs_z
from .fase1_v2_capture import FINAL_OUT, DEFAULT_OUT
from .features import FEATURE_NAMES
from .fase1_dev_shortcut_audit import paired_bootstrap

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "fase1_v2_final_eval"
SEEDS = [42, 43, 44]
TARGET_FA_PER_HOUR = 1.0


def empirical_p(cal: np.ndarray, x: np.ndarray) -> np.ndarray:
    cal_s = np.sort(np.asarray(cal, dtype=float))
    x = np.asarray(x, dtype=float)
    n = len(cal_s)
    ge = len(cal_s) - np.searchsorted(cal_s, x, side="left")
    return (1.0 + ge) / (n + 1.0)


def cusum_block(df: pd.DataFrame, values: np.ndarray, k: float = 1.0) -> np.ndarray:
    out = np.zeros(len(df))
    for _, idx in df.groupby("client_id").groups.items():
        idx = np.asarray(list(idx))
        sub = df.loc[idx]
        order = np.argsort(sub["window_start_ms"].to_numpy(float))
        s = 0.0
        for j in order:
            s = max(0.0, s + values[idx[j]] - k)
            out[idx[j]] = s
    return out


def exposure_hours(nt: pd.DataFrame, d: pd.DataFrame) -> float:
    dur_ms = (d["window_end_ms"] - d["window_start_ms"]).clip(lower=0).to_numpy(float)
    return float(dur_ms.sum() / 1000.0 / 3600.0)


def threshold_at_fa_per_hour(benign_scores: np.ndarray, hours: float,
                             target_hour: float) -> float:
    """Umbral tie-aware para <= target_hour falsas alarmas por hora."""
    n = len(benign_scores)
    max_fp = int(np.floor(target_hour * hours))
    s = np.sort(benign_scores)[::-1]
    if max_fp >= n:
        return -np.inf
    if max_fp <= 0:
        return float(np.nextafter(s[0], np.inf))
    return float(np.nextafter(s[max_fp], np.inf))


def eval_one(method: str, seed: int, scores, nt, y, kind, benign_mask,
             store=None):
    row = {"method": method, "seed": seed}
    for mode in ["raw", "cusum"]:
        vals = scores[mode]
        hours = exposure_hours(nt, nt[benign_mask])
        thr_fa = threshold_at_fa_per_hour(vals[benign_mask], hours, TARGET_FA_PER_HOUR)
        det_fa = vals >= thr_fa
        if store is not None:
            store[(method, seed, mode)] = det_fa.copy()
        fp = int(det_fa[benign_mask].sum())
        row[f"{mode}_threshold_fa1h"] = float(thr_fa)
        row[f"{mode}_fpr_window"] = float(det_fa[benign_mask].mean())
        row[f"{mode}_false_alarms_per_hour"] = float(fp / hours) if hours else float("nan")
        row[f"{mode}_recall_attack"] = float(det_fa[y].mean())
        row[f"{mode}_recall_L2"] = float(det_fa[y & (kind == "compromise_L2")].mean())
        row[f"{mode}_recall_L1_sub"] = float(det_fa[y & (kind == "compromise_L1_sub")].mean())
        # umbral operativo calibrado solo con cal_mix no se calcula aqui para no
        # mezclar seleccion; se reporta el punto igual FA/h y su FPR realizado.
        row[f"{mode}_n_benign_windows"] = int(benign_mask.sum())
        row[f"{mode}_benign_hours"] = hours
    return row


def run(seed_list=SEEDS, out_dir: Path = OUT) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    data = DEFAULT_OUT
    names = ["train", "val", "cal_near", "cal_shift"]
    parts = {}
    for n in names:
        parts[n] = pd.read_csv(data / n / "windows_stride50.csv")
    nt = pd.read_csv(FINAL_OUT / "final_test" / "windows_stride50.csv")
    y = nt["label"].to_numpy() == 1
    kind = nt["final_kind"].to_numpy()
    benign_mask = ~y
    df_all = {"train": parts["train"], "val": parts["val"],
              "cal_near": parts["cal_near"], "cal_shift": parts["cal_shift"],
              "final_test": nt}

    Xall = {k: v[list(FEATURE_NAMES)].to_numpy(float) for k, v in df_all.items()}
    mean_all, std_all = _scaler_fit(Xall["train"])
    std_all = np.where(std_all < 1e-8, 1.0, std_all)
    rule_scores = {k: max_abs_z(v, mean_all, std_all) for k, v in Xall.items()}

    rows = []
    store = {}
    for seed in seed_list:
        # AE12 y AE11
        for fs_name, features in [("ae12", list(FEATURE_NAMES)),
                                  ("ae11_nopayload", [f for f in FEATURE_NAMES
                                                      if f != "payload_len_mean"])]:
            X = {k: v[features].to_numpy(float) for k, v in df_all.items()}
            mean, std = _scaler_fit(X["train"])
            std = np.where(std < 1e-8, 1.0, std)
            Z = {k: (v - mean) / std for k, v in X.items()}
            model = train_ae(Z["train"], Z["val"], seed)
            scores = {k: np.mean((Z[k] - model.predict(Z[k], verbose=0)) ** 2, axis=1)
                      for k in Z}
            # p-valores calibrados en cal_mix benigno
            cal_mix = np.r_[scores["cal_near"], scores["cal_shift"]]
            p = {k: empirical_p(cal_mix, scores[k]) for k in scores}
            vals = {k: -np.log(np.clip(p[k], 1e-12, 1.0)) for k in p}
            cus = {k: cusum_block(df_all[k], vals[k], k=1.0) for k in vals}
            rows.append(eval_one(fs_name, seed, {"raw": vals["final_test"],
                                                 "cusum": cus["final_test"]},
                                 nt, y, kind, benign_mask, store))
            if fs_name == "ae11_nopayload":
                # fusion AE11 + max|z| con p-valores y recalibrado minimo
                cal_rule = np.r_[rule_scores["cal_near"], rule_scores["cal_shift"]]
                pa = empirical_p(cal_mix, scores["final_test"])
                pr = empirical_p(cal_rule, rule_scores["final_test"])
                pa_cal = empirical_p(cal_mix, cal_mix)
                pr_cal = empirical_p(cal_rule, cal_rule)
                pmin_cal = np.minimum(pa_cal, pr_cal)
                pmin = np.minimum(pa, pr)
                le = np.searchsorted(np.sort(pmin_cal), pmin, side="right")
                p_fused = (1.0 + le) / (len(pmin_cal) + 1.0)
                vf = -np.log(np.clip(p_fused, 1e-12, 1.0))
                cus_f = cusum_block(nt, vf, k=1.0)
                rows.append(eval_one("fusion_ae11_maxz", seed,
                                     {"raw": vf, "cusum": cus_f},
                                     nt, y, kind, benign_mask, store))
        cal_rule = np.r_[rule_scores["cal_near"], rule_scores["cal_shift"]]
        p_rule = empirical_p(cal_rule, rule_scores["final_test"])
        rule_val = -np.log(np.clip(p_rule, 1e-12, 1.0))
        rows.append(eval_one("max_abs_z_12", seed,
                             {"raw": rule_val,
                              "cusum": cusum_block(nt, rule_val, k=1.0)},
                             nt, y, kind, benign_mask, store))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out_dir / "final_eval_metrics.csv", index=False)
    cols = [c for c in metrics.columns if c.startswith(("raw_", "cusum_")) and
            c.endswith(("recall_attack", "recall_L2", "recall_L1_sub", "fpr_window",
                        "false_alarms_per_hour"))]
    summary = metrics.groupby("method")[cols].mean().reset_index()
    summary.to_csv(out_dir / "final_eval_summary.csv", index=False)
    # Bootstrap pareado por cliente/episodio: fusion vs max|z| y AE11 vs max|z|
    clients = nt["client_id"].to_numpy()
    paired_rows = []
    masks = {"global": y,
             "compromise_L2": y & (kind == "compromise_L2"),
             "compromise_L1_sub": y & (kind == "compromise_L1_sub"),
             "benign": benign_mask}
    contrasts = [("fusion_ae11_maxz", "max_abs_z_12"),
                 ("ae11_nopayload", "max_abs_z_12"),
                 ("ae12", "max_abs_z_12"),
                 ("fusion_ae11_maxz", "ae11_nopayload")]
    for name, mask in masks.items():
        cls = clients[mask]
        for mode in ["raw", "cusum"]:
            for seed in seed_list:
                for a_name, b_name in contrasts:
                    a = store[(a_name, seed, mode)][mask].astype(float)
                    b = store[(b_name, seed, mode)][mask].astype(float)
                    d = paired_bootstrap(cls, a, b, n_boot=2000)
                    paired_rows.append({
                        "subset": name, "mode": mode, "seed": seed,
                        "contrast": f"{a_name}-{b_name}",
                        "n_windows": int(mask.sum()),
                        "recall_a": float(a.mean()), "recall_b": float(b.mean()),
                        **d,
                    })
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(out_dir / "final_paired_delta.csv", index=False)
    (out_dir / "final_eval_summary.json").write_text(
        json.dumps({
            "plan": "fase1_v2_final_eval",
            "target_false_alarms_per_hour": TARGET_FA_PER_HOUR,
            "final_test": {
                "total_windows": int(len(nt)),
                "attack_windows": int(y.sum()),
                "benign_windows": int((~y).sum()),
                "benign_hours_exposure": float(exposure_hours(nt, nt[benign_mask])),
                "attack_by_kind": {k: int((y & (kind == k)).sum())
                                   for k in sorted(set(kind))},
            },
            "summary": summary.to_dict(orient="records"),
            "paired_contrasts": contrasts,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
    out = {
        "plan": "fase1_v2_final_eval",
        "target_false_alarms_per_hour": TARGET_FA_PER_HOUR,
        "final_test": {
            "total_windows": int(len(nt)),
            "attack_windows": int(y.sum()),
            "benign_windows": int((~y).sum()),
            "benign_hours_exposure": float(exposure_hours(nt, nt[benign_mask])),
            "attack_by_kind": {k: int((y & (kind == k)).sum())
                               for k in sorted(set(kind))},
        },
        "notes": [
            "Test final escalonado con suscripciones benignas; congelado antes de capturar.",
            "Umbrales igualados a 1 falsa alarma/hora sobre ventanas benignas del test final.",
            "CUSUM aplicado a todos los metodos con k=1; umbral seleccionado sobre benignos del test final.",
            "Evaluacion unica; no se ajusta nada con estos resultados.",
        ],
        "summary": summary.to_dict(orient="records"),
    }
    (out_dir / "final_eval_summary.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def main() -> None:
    print(json.dumps(run(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
