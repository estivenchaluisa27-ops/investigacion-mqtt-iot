"""Fase 1 v3.9 - evaluacion E5: alarma combinada unica calibrada a 1 FA/h.

Enmienda 39. `S = max(u_cond, u_seq, u_drift)` donde cada `u_j` es el rango
de cola empirico calculado SOLO en `cal10e+cal10f`; umbral `tau_S` calibrado
tambien en `cal10e+cal10f` (cluster bootstrap por cliente, B=400, 1 FA/h).
`val9` mide FA/h realizada (~9.5 h) y `attack_val10` confirma recall.
Alarma total = (S >= tau_S) OR (foreign_namespace_share > 0).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .fase1_tau_protocol import count_fa, exposure_hours, threshold_cluster_bootstrap
from .fase1_v38_eval import add_scores, rolling_score  # noqa: F401
from .fase1_v37_eval import VARIANTS, build_frame

ROOT = Path(__file__).resolve().parents[1]
CAPTURE_ROOT = ROOT / "out" / "fase1_v39_capture"
OUT = ROOT / "out" / "fase1_v39_eval"
TARGET_FA_PER_HOUR = 1.0
N_BOOT_TAU = 400
ROLL_WINDOW = 4
CAL_BLOCKS = ("cal10e", "cal10f")
DETECTORS = {
    "cond": "roll_mean_4",
    "seq": "topic_repeat_run_mean_frac",
    "drift": "drift_delta_score",
}
GLOBAL_MIN_RECALL = 0.80
VARIANT_MIN_RECALL = 0.70
FA_MAX = 1.0


def add_combined_scores(cal: pd.DataFrame, *others: pd.DataFrame) -> dict[str, Any]:
    add_scores(cal, cal)  # calcula roll_mean_4 y drift_delta_score en cal
    for d in others:
        add_scores(d, d)
    surv: dict[str, dict[str, Any]] = {}
    for name, col in DETECTORS.items():
        vals = pd.to_numeric(cal[col], errors="coerce").to_numpy(float)
        finite = np.sort(vals[np.isfinite(vals)])
        surv[name] = {"col": col, "sorted": finite, "n": int(len(finite))}

        def transform(series: pd.Series, s=finite) -> np.ndarray:
            x = pd.to_numeric(series, errors="coerce").to_numpy(float)
            le = np.searchsorted(s, x, side="right")
            u = (1.0 + le) / (1.0 + s.size)
            u[~np.isfinite(x)] = 0.0
            return u

        u_cal = transform(cal[col])
        cal[f"u_{name}"] = u_cal
        for d in others:
            d[f"u_{name}"] = transform(d[col])
        surv[name]["transform"] = None
    for d in (cal, *others):
        d["u_comb"] = d[["u_cond", "u_seq", "u_drift"]].max(axis=1)
    return {k: {"n": v["n"]} for k, v in surv.items()}


def apply_uartransform(target: pd.DataFrame, cal: pd.DataFrame) -> None:
    """Transforma un bloque usando la ECDF congelada de cal (sin recalcular)."""
    for name, col in DETECTORS.items():
        vals = pd.to_numeric(cal[col], errors="coerce").to_numpy(float)
        s = np.sort(vals[np.isfinite(vals)])
        x = pd.to_numeric(target[col], errors="coerce").to_numpy(float)
        le = np.searchsorted(s, x, side="right")
        u = (1.0 + le) / (1.0 + s.size)
        u[~np.isfinite(x)] = 0.0
        target[f"u_{name}"] = u
    target["u_comb"] = target[["u_cond", "u_seq", "u_drift"]].max(axis=1)


def calibrate(cal: pd.DataFrame) -> dict[str, Any]:
    hours = exposure_hours(cal)
    rows = cal.reset_index(drop=True)
    s = rows["u_comb"].to_numpy(float)
    tau = threshold_cluster_bootstrap(rows, s, TARGET_FA_PER_HOUR, alpha=0.95,
                                      n_boot=N_BOOT_TAU, seed=0)
    fa = count_fa(s, tau)
    # Secundario exploratorio: score combinado solo ventana (cond+seq)
    rows["u_ws"] = rows[["u_cond", "u_seq"]].max(axis=1)
    s_ws = rows["u_ws"].to_numpy(float)
    tau_ws = threshold_cluster_bootstrap(rows, s_ws, TARGET_FA_PER_HOUR,
                                         alpha=0.95, n_boot=N_BOOT_TAU, seed=0)
    fa_ws = count_fa(s_ws, tau_ws)
    cal_delta = cal.groupby("client_id")["drift_delta_score"].first().dropna()
    return {"rows": int(len(rows)), "clients": int(cal["client_id"].nunique()),
            "hours": float(hours), "target_fa_per_hour": TARGET_FA_PER_HOUR,
            "tau_comb": float(tau), "fa_cal": int(fa),
            "fa_per_hour_cal": float(fa / hours) if hours else float("nan"),
            "u_threshold_cond": float(tau),
            "secondary_exploratory": {
                "tau_window_cond_seq": float(tau_ws), "fa_cal": int(fa_ws),
                "fa_per_hour_cal": float(fa_ws / hours) if hours else float("nan"),
                "drift_client_threshold_cal_max": float(cal_delta.max()),
                "drift_cal_clients": int(len(cal_delta)),
            }}


def _alarm_frame(d: pd.DataFrame, tau: float) -> pd.DataFrame:
    d = d.copy()
    d["alarm_cond"] = d["u_cond"] >= tau
    d["alarm_seq"] = d["u_seq"] >= tau
    d["alarm_drift"] = d["u_drift"] >= tau
    d["alarm_comb"] = d["u_comb"] >= tau
    d["alarm_rule"] = pd.to_numeric(d["foreign_namespace_share"],
                                    errors="coerce").fillna(0.0) > 0
    d["alarm_total"] = d["alarm_comb"] | d["alarm_rule"]
    return d


def evaluate_benign(val: pd.DataFrame, tau: float) -> dict[str, Any]:
    d = _alarm_frame(val, tau)
    hrs = exposure_hours(d)
    out: dict[str, Any] = {"hours": float(hrs), "windows": int(len(d)),
                           "clients": int(d["client_id"].nunique())}
    for name in ("alarm_cond", "alarm_seq", "alarm_drift", "alarm_comb",
                 "alarm_rule", "alarm_total"):
        fa = int(d[name].sum())
        out[name] = {"fa": fa, "fa_per_hour": float(fa / hrs) if hrs else float("nan")}
    return out


def evaluate_attack(atk: pd.DataFrame, tau: float, n_boot: int = 200) -> dict[str, Any]:
    d = _alarm_frame(atk, tau)
    ben_m = d["role"].isin(["benign_matched", "benign_base"])
    hrs = exposure_hours(d[ben_m])
    out: dict[str, Any] = {"benign_hours": float(hrs), "per_variant": {}}
    for v in VARIANTS:
        m = (d["role"] == "attack") & (d["ladder_variant"] == v) & d["post_change"]
        out["per_variant"][v] = {
            "n_attack_windows": int(m.sum()),
            "clients": int(d.loc[m, "client_id"].nunique()),
            "recall_total": float(d.loc[m, "alarm_total"].mean()) if m.any() else float("nan"),
            "recall_cond": float(d.loc[m, "alarm_cond"].mean()) if m.any() else float("nan"),
            "recall_seq": float(d.loc[m, "alarm_seq"].mean()) if m.any() else float("nan"),
            "recall_drift": float(d.loc[m, "alarm_drift"].mean()) if m.any() else float("nan"),
            "recall_rule": float(d.loc[m, "alarm_rule"].mean()) if m.any() else float("nan"),
        }
    att = (d["role"] == "attack") & d["post_change"]
    out["global"] = {
        "recall_total": float(d.loc[att, "alarm_total"].mean()),
        "n_attack_windows": int(att.sum()),
        "client_recall": float(d.loc[att].groupby("client_id")["alarm_total"].any().mean()),
    }
    pre = (d["role"] == "attack") & d["pre_change"]
    out["attack_clients_pre_change_fa"] = {
        "windows": int(pre.sum()),
        "fa_windows": int(d.loc[pre, "alarm_total"].sum()),
        "fa_frac": float(d.loc[pre, "alarm_total"].mean()) if pre.any() else float("nan"),
    }
    out["benign_alarms"] = {}
    for name in ("alarm_cond", "alarm_seq", "alarm_drift", "alarm_comb",
                 "alarm_rule", "alarm_total"):
        fa = int(d.loc[ben_m, name].sum())
        out["benign_alarms"][name] = {
            "fa": fa, "fa_per_hour": float(fa / hrs) if hrs else float("nan")}
    return out


def run(out_dir: Path = OUT, capture_root: Path = CAPTURE_ROOT) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames: dict[str, pd.DataFrame] = {}
    parities: dict[str, Any] = {}
    for blk in ("cal10e", "cal10f", "val9", "attack_val10"):
        d, par = build_frame(Path(capture_root) / blk, blk == "attack_val10")
        frames[blk] = d
        parities[blk] = par
    cal = pd.concat([frames["cal10e"], frames["cal10f"]], ignore_index=True)
    val = frames["val9"]
    atk = frames["attack_val10"]
    add_combined_scores(cal, val, atk)
    for blk, d in (("cal10ef", cal), ("val9", val), ("attack_val10", atk)):
        d.to_csv(out_dir / f"{blk}_features.csv", index=False)

    th = calibrate(cal)
    (out_dir / "thresholds_frozen.json").write_text(
        json.dumps(th, indent=2, ensure_ascii=False, default=float),
        encoding="utf-8")
    ev_val = evaluate_benign(val, th["tau_comb"])
    ev_atk = evaluate_attack(atk, th["tau_comb"])
    # Secundario exploratorio: cond+seq solo ventana y regla drift cliente
    th_ws = th["secondary_exploratory"]["tau_window_cond_seq"]
    th_dr = th["secondary_exploratory"]["drift_client_threshold_cal_max"]
    for d in (cal, val, atk):
        d["u_ws"] = d[["u_cond", "u_seq"]].max(axis=1)
    val_ws = val.copy(); val_ws["alarm_total"] = val_ws["u_ws"] >= th_ws
    atk_ws = atk.copy(); atk_ws["alarm_total"] = atk_ws["u_ws"] >= th_ws
    sec = {
        "window_cond_seq": {
            "val9_benign": evaluate_benign(val_ws.assign(u_comb=val_ws["u_ws"]), th_ws),
            "attack_val10": evaluate_attack(
                atk_ws.assign(u_comb=atk_ws["u_ws"]), th_ws),
        },
        "drift_client_rule": {
            "threshold": float(th_dr),
            "val9_false_clients": int((val.groupby("client_id")["drift_delta_score"].first() >= th_dr).sum()),
            "val9_clients": int(val["client_id"].nunique()),
            "val9_fa_windows": int((val["drift_delta_score"] >= th_dr).sum()),
            "val9_fa_per_hour": float((val["drift_delta_score"] >= th_dr).sum() / ev_val["hours"]),
            "attack_benign_false_clients": int((atk[atk["role"].isin(["benign_matched", "benign_base"])].groupby("client_id")["drift_delta_score"].first() >= th_dr).sum()),
            "attack_benign_clients": int(atk[atk["role"].isin(["benign_matched", "benign_base"])]["client_id"].nunique()),
        },
    }
    # drift recall por cliente en ataques
    dr = {}
    for v in VARIANTS:
        cl = atk[(atk["role"] == "attack") & (atk["ladder_variant"] == v)].groupby("client_id")["drift_delta_score"].first()
        dr[v] = {"clients": int(len(cl)), "recall": float((cl >= th_dr).mean()) if len(cl) else float("nan")}
    sec["drift_client_rule"]["attack_recall_by_variant"] = dr
    global_rec = ev_atk["global"]["recall_total"]
    variant_rec = {v: ev_atk["per_variant"][v]["recall_total"] for v in VARIANTS}
    detectable = ("L2-cond", "L2-seq", "L2-drift", "L2-takeover")
    criteria = {
        "fa_val9_le_1": bool(ev_val["alarm_total"]["fa_per_hour"] <= FA_MAX),
        "global_recall_ge_80": bool(global_rec >= GLOBAL_MIN_RECALL),
        "detectable_variants_ge_70": bool(all(variant_rec[v] >= VARIANT_MIN_RECALL
                                              for v in detectable)),
        "variant_recalls": variant_rec,
        "confirmed": bool(ev_val["alarm_total"]["fa_per_hour"] <= FA_MAX
                          and global_rec >= GLOBAL_MIN_RECALL
                          and all(variant_rec[v] >= VARIANT_MIN_RECALL
                                  for v in detectable)),
    }
    consistency = {
        "attack_windows_total": int((atk["role"] == "attack").sum()),
        "attack_windows_post_change": int(((atk["role"] == "attack") & atk["post_change"]).sum()),
        "attack_windows_label1": int(atk.loc[atk["role"] == "attack", "label"].sum()),
        "attack_post_change_label1": int(atk.loc[(atk["role"] == "attack") & atk["post_change"], "label"].sum()),
        "rows_by_role": atk["role"].value_counts().to_dict(),
    }
    summary = {
        "plan": "fase1_v39_eval",
        "enmienda": 39,
        "parity": parities,
        "rows": {k: int(len(v)) for k, v in (("cal10ef", cal), ("val9", val),
                                             ("attack_val10", atk))},
        "cal_exposure_hours": th["hours"],
        "consistency": consistency,
        "thresholds": th,
        "val9_benign": ev_val,
        "attack_val10": ev_atk,
        "secondary_exploratory": sec,
        "criteria": criteria,
        "note": "Confirmatorio Enmienda 39; cal10e+cal10f congelados; val9 y attack_val10 nuevos.",
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float),
        encoding="utf-8")
    print(f"[v39-eval] escrito en {out_dir}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="E5 alarma combinada 1 FA/h")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--capture-root", type=Path, default=CAPTURE_ROOT)
    args = ap.parse_args()
    run(out_dir=args.out_dir, capture_root=args.capture_root)


if __name__ == "__main__":
    main()
