"""Auditoria E7 - comparacion punto 1-4 (diagnostico, datos quemados).

No modifica el detector, features ni tau desplegado. Recalibra umbrales
solo como diagnostico con el mismo procedimiento (cluster bootstrap de
clientes, cal10i-l) en el subconjunto comun de ventanas con baseline
disponible (window_index >= 20) para todos los metodos.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .fase1_tau_protocol import exposure_hours, threshold_cluster_bootstrap
from .fase1_v41_audit import BASE12, _max_abs_z, _max_abs_z_fit_cal, wilson_ci

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "out" / "fase1_v41_eval"
OUT = ROOT / "out" / "fase1_v41_audit"
BASEW = 20
SIG_RAW = ("payload_topic_eta2", "topic_repeat_run_mean_frac",
           "publish_rate", "payload_len_mean")


def _alt_scales(cal: pd.DataFrame, sigs: tuple[str, ...]) -> dict[str, float]:
    sc = {}
    for s in sigs:
        res = []
        for _, g in cal.groupby("client_id"):
            x = g[s].astype(float)
            res.append((x - x.median()).dropna().to_numpy())
        sc[s] = float(np.nanstd(np.concatenate(res), ddof=1))
    return sc


def _alt_score(d: pd.DataFrame, sigs: tuple[str, ...], scales: dict[str, float]) -> pd.Series:
    out = pd.Series(np.nan, index=d.index, dtype=float)
    for _, g in d.sort_values(["client_id", "window_index"]).groupby("client_id"):
        z = np.full(len(g), np.nan, dtype=float)
        for s in sigs:
            x = g[s].astype(float).to_numpy()
            b = np.nanmedian(x[:BASEW])
            zz = np.abs(x - b) / scales[s]
            z = np.where(np.isfinite(zz), np.maximum(np.nan_to_num(z, nan=-1.0), zz), z)
        z[:BASEW] = np.nan
        out.loc[g.index] = z
    return out


def _client_boot_fa(df: pd.DataFrame, alarm: pd.Series, n_boot: int = 1000,
                    seed: int = 20270101) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    clients = sorted(df["client_id"].unique())
    fa, hr = [], []
    for c in clients:
        m = df["client_id"].to_numpy() == c
        fa.append(int(alarm.to_numpy()[m].sum()))
        hr.append(exposure_hours(df[m]))
    fa = np.array(fa, float); hr = np.array(hr, float)
    idx = rng.integers(0, len(clients), size=(n_boot, len(clients)))
    rates = fa[idx].sum(1) / hr[idx].sum(1)
    return {"fa": int(fa.sum()), "hours": float(hr.sum()),
            "rate": float(fa.sum() / hr.sum()),
            "boot_low": float(np.quantile(rates, 0.025)),
            "boot_high": float(np.quantile(rates, 0.975))}


def _client_recall(let, mask: pd.Series, alarm: pd.Series) -> dict[str, Any]:
    sub = let.loc[mask, ["client_id"]].copy()
    sub["a"] = alarm.loc[mask].astype(bool)
    per = sub.groupby("client_id")["a"].max()
    k = int(per.sum()); n = int(len(per))
    lo, hi = wilson_ci(k, n)
    return {"detected": k, "clients": n, "recall": float(k / n),
            "wilson_low": lo, "wilson_high": hi}


def run() -> dict[str, Any]:
    cal = pd.read_csv(EVAL / "cal_all_features.csv")
    val = pd.read_csv(EVAL / "val11_features.csv")
    atk = pd.read_csv(EVAL / "attack_val12_features.csv")
    th = json.loads((EVAL / "thresholds_frozen.json").read_text(encoding="utf-8"))
    tau_hsd = float(th["tau_comb"])

    # max|z|_12 ajustado solo en cal10i-l
    mu, sd = _max_abs_z_fit_cal(cal)
    for d in (cal, val, atk):
        d["mz"] = _max_abs_z(d, mu, sd)
    # alternativa simple: |z| max por cliente con las 4 senales crudas y baseline 20
    scales = _alt_scales(cal, SIG_RAW)
    for d in (cal, val, atk):
        d["alt"] = _alt_score(d, SIG_RAW, scales)
    # subconjunto comun (baseline disponible: window_index >= 20)
    for d in (cal, val, atk):
        d["alarm_rule"] = d["foreign_namespace_share"].fillna(0.0) > 0
    common = lambda d: d[d["window_index"] >= BASEW].reset_index(drop=True)
    cc, vc, ac = common(cal), common(val), common(atk)
    hrs_cal, hrs_val = exposure_hours(cc), exposure_hours(vc)

    out: dict[str, Any] = {
        "note": "Diagnostico sobre datos quemados; no cambia detector, features ni tau desplegado.",
        "common_subset": {"baseline_windows": BASEW, "rows_cal": int(len(cc)),
                          "rows_val": int(len(vc)), "rows_atk": int(len(ac)),
                          "hours_cal": float(hrs_cal), "hours_val": float(hrs_val)},
        "deployed_hsd_full_val11": {
            "tau": tau_hsd, "fa": 8, "hours": float(exposure_hours(val)),
            "fa_per_hour": float(8 / exposure_hours(val)),
            "note": "cifra de la evaluacion E7 completa; tau congelado",
        },
        "maxz_cal_tie_cliff": {},
    }

    # explicacion del 0 FA de max|z| en cal
    zcal = cc["mz"].to_numpy(float)
    zmax = float(zcal.max())
    tie = int((zcal >= zmax).sum())
    tie_full = int((cal["mz"] >= cal["mz"].max()).sum())
    # ventana que domina el max: feature con mayor z en esas filas
    Zc = np.abs((cal[list(BASE12)].to_numpy(float) - mu) / sd)
    idx = Zc.argmax(axis=1)
    maskmax = cal["mz"].to_numpy(float) >= cal["mz"].max()
    driving = pd.Series([BASE12[i] for i in idx[maskmax]]).value_counts().to_dict()
    out["maxz_cal_tie_cliff"] = {
        "maxz_max_full_cal": float(cal["mz"].max()), "tie_windows_full_cal": tie_full,
        "hours_full_cal": float(exposure_hours(cal)),
        "rate_at_max_full_cal": float(tie_full / exposure_hours(cal)),
        "tie_windows_common_cal": tie, "hours_common_cal": float(hrs_cal),
        "rate_at_max_common_cal": float(tie / hrs_cal),
        "maxz_max_common_cal": zmax, "driving_features": driving,
        "distinct_topics_std_cal": float(sd[list(BASE12).index("distinct_topics")]),
        "why_zero": ("max|z| tiene un empate masivo en su maximo (distinct_topics=8, "
                     "z=7.50488 en 87 ventanas de cal); cualquier umbral <= ese maximo "
                     "alarma >=87 ventanas (2.29 FA/h en 37.92 h), por encima del objetivo "
                     "0.8; el bootstrap no acepta ningun candidato y devuelve "
                     "nextafter(max, inf)=7.504880925764517, dejando 0 FA."),
    }

    # helper evaluate a threshold vector
    def evaluate_scores(d_eval: pd.DataFrame, alarm: pd.Series) -> dict[str, Any]:
        fa = _client_boot_fa(d_eval, alarm)
        post = (d_eval["role"] == "attack") & d_eval["post_change"]
        excl = post & (d_eval["ladder_variant"] != "L2-0")
        rec = _client_recall(d_eval, excl, alarm)
        by_var = {}
        for v in ("L2-0", "L2-seq", "L2-cond", "L2-drift", "L2-takeover"):
            m = post & (d_eval["ladder_variant"] == v)
            per = d_eval.loc[m, ["client_id"]].assign(a=alarm.loc[m].astype(bool)).groupby("client_id")["a"].max()
            by_var[v] = {"detected": int(per.sum()), "clients": int(len(per))}
        win = post & (d_eval["ladder_variant"] != "L2-0")
        return {"block_fa": fa, "recall_excl_L2_0_window": float(alarm.loc[win].mean()),
                "recall_excl_L2_0": rec, "by_variant_clients": by_var}

    # puntos de curva: mismo procedimiento cluster bootstrap sobre cal comun
    targets = [0.5, 0.8, 2.0, 3.0, 5.0]
    methods = {
        "MQTT-HSD (max(u_cond,u_seq,u_drift)+regla)": "u_comb",
        "max|z|_12 + regla": "mz",
        "|z|max por cliente (4 senales crudas)+regla": "alt",
    }
    curves: dict[str, Any] = {}
    for mname, col in methods.items():
        rows = []
        for tgt in targets:
            tau = float(threshold_cluster_bootstrap(
                cc, cc[col].to_numpy(float), tgt, alpha=0.95, n_boot=400, seed=0))
            a_cal = (cc[col].to_numpy(float) >= tau) | cc["alarm_rule"].to_numpy()
            a_val = (vc[col].to_numpy(float) >= tau) | vc["alarm_rule"].to_numpy()
            a_atk = (ac[col].to_numpy(float) >= tau) | ac["alarm_rule"].to_numpy()
            ev = evaluate_scores(ac, pd.Series(a_atk, index=ac.index))
            vfa = _client_boot_fa(vc, pd.Series(a_val, index=vc.index))
            rows.append({
                "target_cal_fa_per_hour": tgt, "tau": tau,
                "cal_fa": int(a_cal.sum()), "cal_fa_per_hour": float(a_cal.sum() / hrs_cal),
                "val11_fa": vfa["fa"],
                "val11_fa_per_hour": vfa["rate"],
                "val11_fa_boot_ci95": [vfa["boot_low"], vfa["boot_high"]],
                "recall_excl_L2_0_window": ev["recall_excl_L2_0_window"],
                "recall_excl_L2_0_clients": ev["recall_excl_L2_0"],
                "by_variant_clients": ev["by_variant_clients"],
                "val11_alarm_hours": hrs_val,
            })
        curves[mname] = rows

    # punto desplegado HSD sobre subconjunto comun (tau congelado) y sobre full
    a_cal_def = (cc["u_comb"].to_numpy(float) >= tau_hsd) | cc["alarm_rule"].to_numpy()
    a_val_def = (vc["u_comb"].to_numpy(float) >= tau_hsd) | vc["alarm_rule"].to_numpy()
    a_atk_def = (ac["u_comb"].to_numpy(float) >= tau_hsd) | ac["alarm_rule"].to_numpy()
    out["deployed_hsd_common_subset"] = {
        "tau": tau_hsd,
        "cal_fa": int(a_cal_def.sum()), "cal_fa_per_hour": float(a_cal_def.sum() / hrs_cal),
        "val11": _client_boot_fa(vc, pd.Series(a_val_def, index=vc.index)),
        "attack_val12": evaluate_scores(ac, pd.Series(a_atk_def, index=ac.index)),
    }
    out["curves"] = curves
    out["scales_alt"] = scales
    out["maxz_scaler"] = {"mean": mu.tolist(), "std": sd.tolist()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "comparison.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    return out


if __name__ == "__main__":
    r = run()
    print("[v41-audit-compare] escrito en", OUT)
