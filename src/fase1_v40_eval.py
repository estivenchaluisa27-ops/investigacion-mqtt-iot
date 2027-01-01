"""Fase 1 v4.0 - evaluacion E6: alarma unica con deriva por ventana.

Enmienda 40. `S = max(u_cond, u_seq, u_drift_win)` con CDF congelada en
`cal10g+cal10h`; umbral `tau_S` calibrado alli (cluster bootstrap, B=400,
1 FA/h). `s_drift_win` = media movil de 4 ventanas de la desviacion absoluta
media de `publish_rate` y `payload_len_mean` respecto a las primeras 12
ventanas consecutivas del cliente, normalizada por `max(sd, floor)`.
Alarma total = (S >= tau_S) OR (foreign_namespace_share > 0).
`val10` mide FA/h realizada (~9.5 h) y `attack_val11` confirma recall.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .fase1_tau_protocol import count_fa, exposure_hours, threshold_cluster_bootstrap
from .fase1_v37_eval import VARIANTS, build_frame
from .fase1_v38_eval import rolling_score
from .fase1_v40_capture import (
    DRIFT_BASELINE_WINDOWS,
    DRIFT_FEATURES,
    DRIFT_ROLL,
)

ROOT = Path(__file__).resolve().parents[1]
CAPTURE_ROOT = ROOT / "out" / "fase1_v40_capture"
OUT = ROOT / "out" / "fase1_v40_eval"
TARGET_FA_PER_HOUR = 1.0
N_BOOT_TAU = 400
ROLL_WINDOW = 4
CAL_BLOCKS = ("cal10g", "cal10h")
SCORE_COLS = {
    "cond": "roll_mean_4",
    "seq": "topic_repeat_run_mean_frac",
    "drift": "drift_win",
}
DETECTABLE_MIN = {"L2-seq": 0.90, "L2-cond": 0.90, "L2-takeover": 0.90,
                  "L2-drift": 0.60}
GLOBAL_MIN = 0.75
FA_MAX = 1.0


def _baseline_stats(g: pd.DataFrame, floors: dict[str, float]) -> dict[str, tuple[float, float]]:
    b = g.iloc[:DRIFT_BASELINE_WINDOWS]
    out = {}
    for f in DRIFT_FEATURES:
        x = pd.to_numeric(b[f], errors="coerce").to_numpy(float)
        mu = float(np.nanmean(x))
        sd = float(np.nanstd(x, ddof=1))
        out[f] = (mu, max(sd, float(floors[f])))
    return out


def drift_floors(cal: pd.DataFrame) -> dict[str, float]:
    floors = {}
    for f in DRIFT_FEATURES:
        sds = []
        for _, g in cal.sort_values(["client_id", "window_index"]).groupby("client_id"):
            x = pd.to_numeric(g.iloc[:DRIFT_BASELINE_WINDOWS][f], errors="coerce").to_numpy(float)
            sd = float(np.nanstd(x, ddof=1))
            if np.isfinite(sd):
                sds.append(sd)
        floors[f] = float(np.median(sds))
    return floors


def drift_window_score(df: pd.DataFrame, floors: dict[str, float]) -> pd.Series:
    out = pd.Series(np.nan, index=df.index, dtype=float)
    for _, g in df.sort_values(["client_id", "window_index"]).groupby("client_id"):
        stats = _baseline_stats(g, floors)
        zmat = []
        for f in DRIFT_FEATURES:
            mu, scale = stats[f]
            x = pd.to_numeric(g[f], errors="coerce").to_numpy(float)
            z = np.abs(x - mu) / scale
            z[:DRIFT_BASELINE_WINDOWS] = np.nan
            z[~np.isfinite(x)] = np.nan
            zmat.append(z)
        zmat = np.vstack(zmat)
        with np.errstate(invalid="ignore"):
            z = np.nanmean(zmat, axis=0)
        z[:DRIFT_BASELINE_WINDOWS] = np.nan
        r = pd.Series(z).rolling(DRIFT_ROLL, min_periods=DRIFT_ROLL).mean().to_numpy(float).copy()
        r[:DRIFT_BASELINE_WINDOWS] = np.nan
        out.loc[g.index] = r
    return out


def add_scores(cal: pd.DataFrame, *others: pd.DataFrame) -> dict[str, float]:
    floors = drift_floors(cal)
    for d in (cal, *others):
        d["roll_mean_4"] = rolling_score(d, "payload_topic_eta2", ROLL_WINDOW)
        d["drift_win"] = drift_window_score(d, floors)
    s_name = "drift_win"  # ya calculado
    _ = s_name
    for name, col in SCORE_COLS.items():
        vals = pd.to_numeric(cal[col], errors="coerce").to_numpy(float)
        s = np.sort(vals[np.isfinite(vals)])
        for d in (cal, *others):
            x = pd.to_numeric(d[col], errors="coerce").to_numpy(float)
            le = np.searchsorted(s, x, side="right")
            u = (1.0 + le) / (1.0 + s.size)
            u[~np.isfinite(x)] = 0.0
            d[f"u_{name}"] = u
    for d in (cal, *others):
        d["u_comb"] = d[["u_cond", "u_seq", "u_drift"]].max(axis=1)
    return {"floors_" + k: v for k, v in floors.items()}


def calibrate(cal: pd.DataFrame) -> dict[str, Any]:
    hours = exposure_hours(cal)
    rows = cal.reset_index(drop=True)
    s = rows["u_comb"].to_numpy(float)
    tau = threshold_cluster_bootstrap(rows, s, TARGET_FA_PER_HOUR, alpha=0.95,
                                      n_boot=N_BOOT_TAU, seed=0)
    fa = count_fa(s, tau)
    return {"rows": int(len(rows)), "clients": int(cal["client_id"].nunique()),
            "hours": float(hours), "target_fa_per_hour": TARGET_FA_PER_HOUR,
            "tau_comb": float(tau), "fa_cal": int(fa),
            "fa_per_hour_cal": float(fa / hours) if hours else float("nan")}


def _alarms(d: pd.DataFrame, tau: float) -> pd.DataFrame:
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
    d = _alarms(val, tau)
    hrs = exposure_hours(d)
    out: dict[str, Any] = {"hours": float(hrs), "windows": int(len(d)),
                           "clients": int(d["client_id"].nunique()),
                           "scorable_windows": int((d["drift_win"].notna()).sum())}
    for name in ("alarm_cond", "alarm_seq", "alarm_drift", "alarm_comb",
                 "alarm_rule", "alarm_total"):
        fa = int(d[name].sum())
        out[name] = {"fa": fa, "fa_per_hour": float(fa / hrs) if hrs else float("nan")}
    return out


def evaluate_attack(atk: pd.DataFrame, tau: float) -> dict[str, Any]:
    d = _alarms(atk, tau)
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
    for blk in ("cal10g", "cal10h", "val10", "attack_val11"):
        d, par = build_frame(Path(capture_root) / blk, blk == "attack_val11")
        frames[blk] = d
        parities[blk] = par
    cal = pd.concat([frames["cal10g"], frames["cal10h"]], ignore_index=True)
    val = frames["val10"]
    atk = frames["attack_val11"]
    floor_meta = add_scores(cal, val, atk)
    for blk, d in (("cal10gh", cal), ("val10", val), ("attack_val11", atk)):
        d.to_csv(out_dir / f"{blk}_features.csv", index=False)

    th = calibrate(cal)
    th.update(floor_meta)
    (out_dir / "thresholds_frozen.json").write_text(
        json.dumps(th, indent=2, ensure_ascii=False, default=float),
        encoding="utf-8")
    ev_val = evaluate_benign(val, th["tau_comb"])
    ev_atk = evaluate_attack(atk, th["tau_comb"])
    variant_rec = {v: ev_atk["per_variant"][v]["recall_total"] for v in VARIANTS}
    checks = {v: bool(variant_rec[v] >= thr) for v, thr in DETECTABLE_MIN.items()}
    criteria = {
        "fa_val10_le_1": bool(ev_val["alarm_total"]["fa_per_hour"] <= FA_MAX),
        "global_recall_ge_75": bool(ev_atk["global"]["recall_total"] >= GLOBAL_MIN),
        "variant_recalls": variant_rec,
        "variant_checks": checks,
        "confirmed": bool(ev_val["alarm_total"]["fa_per_hour"] <= FA_MAX
                          and ev_atk["global"]["recall_total"] >= GLOBAL_MIN
                          and all(checks.values())),
    }
    consistency = {
        "attack_windows_total": int((atk["role"] == "attack").sum()),
        "attack_windows_post_change": int(((atk["role"] == "attack") & atk["post_change"]).sum()),
        "attack_windows_label1": int(atk.loc[atk["role"] == "attack", "label"].sum()),
        "rows_by_role": atk["role"].value_counts().to_dict(),
    }
    summary = {
        "plan": "fase1_v40_eval",
        "enmienda": 40,
        "parity": parities,
        "rows": {k: int(len(v)) for k, v in (("cal10gh", cal), ("val10", val),
                                             ("attack_val11", atk))},
        "cal_exposure_hours": th["hours"],
        "consistency": consistency,
        "thresholds": th,
        "val10_benign": ev_val,
        "attack_val11": ev_atk,
        "criteria": criteria,
        "note": "Confirmatorio Enmienda 40; cal10g+cal10h congelados; val10 y attack_val11 nuevos.",
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float),
        encoding="utf-8")
    print(f"[v40-eval] escrito en {out_dir}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="E6 alarma unica con deriva por ventana")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--capture-root", type=Path, default=CAPTURE_ROOT)
    args = ap.parse_args()
    run(out_dir=args.out_dir, capture_root=args.capture_root)


if __name__ == "__main__":
    main()
