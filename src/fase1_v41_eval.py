"""Fase 1 v4.1 - evaluacion E7: alarma unica con deriva robusta multipool.

Enmienda 41. `S = max(u_cond, u_seq, u_drift)` con CDF congelada en
`cal10i+cal10j+cal10k+cal10l` (256 clientes, 4 pools); `tau_S` calibrado alli
con cluster bootstrap por cliente (B=400, alpha=0.95, objetivo 0.8 FA/h).
`s_drift` = media movil 4 ventanas de la desviacion absoluta media de
`publish_rate` y `payload_len_mean` respecto a la mediana de las primeras 20
ventanas del cliente, normalizada por escala global por feature (std combinada
de residuos dentro de cliente, congelada en calibracion) y recortada a 4.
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
from .fase1_v35_tap_audit import _auc_bootstrap
from .fase1_v37_eval import VARIANTS, build_frame
from .fase1_v38_eval import rolling_score
from .fase1_v41_capture import (
    CAL_BLOCKS,
    DRIFT_BASELINE_WINDOWS,
    DRIFT_CLIP,
    DRIFT_FEATURES,
    DRIFT_ROLL,
    VAL_BLOCK,
    ATTACK_BLOCK,
)

ROOT = Path(__file__).resolve().parents[1]
CAPTURE_ROOT = ROOT / "out" / "fase1_v41_capture"
OUT = ROOT / "out" / "fase1_v41_eval"
TARGET_FA_PER_HOUR = 0.8
N_BOOT_TAU = 400
N_BOOT_AUC = 200
ROLL_WINDOW = 4
SCORE_COLS = {
    "cond": "roll_mean_4",
    "seq": "topic_repeat_run_mean_frac",
    "drift": "drift_win",
}
DETECTABLE_MIN = {"L2-seq": 0.90, "L2-cond": 0.85, "L2-takeover": 0.90,
                  "L2-drift": 0.60}
GLOBAL_MIN = 0.75
FA_MAX = 1.0


def drift_scales(cal: pd.DataFrame) -> dict[str, float]:
    scales = {}
    for f in DRIFT_FEATURES:
        res = []
        for _, g in cal.groupby("client_id"):
            x = pd.to_numeric(g[f], errors="coerce").to_numpy(float)
            res.append(x - np.nanmedian(x))
        all_res = np.concatenate(res)
        scales[f] = float(np.nanstd(all_res, ddof=1))
    return scales


def drift_window_score(df: pd.DataFrame, scales: dict[str, float]) -> pd.Series:
    out = pd.Series(np.nan, index=df.index, dtype=float)
    for _, g in df.sort_values(["client_id", "window_index"]).groupby("client_id"):
        n = len(g)
        zsum = np.zeros(n, dtype=float)
        zcnt = np.zeros(n, dtype=float)
        for f in DRIFT_FEATURES:
            x = pd.to_numeric(g[f], errors="coerce").to_numpy(float)
            base = np.nanmedian(x[:DRIFT_BASELINE_WINDOWS])
            z = np.minimum(np.abs(x - base) / float(scales[f]), DRIFT_CLIP)
            ok = np.isfinite(z)
            ok[:DRIFT_BASELINE_WINDOWS] = False
            zsum[ok] += z[ok]
            zcnt[ok] += 1.0
        z = np.full(n, np.nan, dtype=float)
        good = zcnt > 0
        z[good] = zsum[good] / zcnt[good]
        r = pd.Series(z).rolling(DRIFT_ROLL, min_periods=DRIFT_ROLL).mean().to_numpy(float).copy()
        r[:DRIFT_BASELINE_WINDOWS] = np.nan
        out.loc[g.index] = r
    return out


def add_scores(cal: pd.DataFrame, *others: pd.DataFrame) -> dict[str, float]:
    scales = drift_scales(cal)
    for d in (cal, *others):
        d["roll_mean_4"] = rolling_score(d, "payload_topic_eta2", ROLL_WINDOW)
        d["drift_win"] = drift_window_score(d, scales)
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
    return {"scale_" + k: v for k, v in scales.items()}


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


def _episodes(d: pd.DataFrame, col: str = "alarm_total") -> int:
    eps = 0
    for _, g in d.sort_values(["client_id", "window_index"]).groupby("client_id"):
        a = g[col].astype(bool).to_numpy().astype(int)
        if len(a) == 0:
            continue
        eps += int(a[0]) + int(((a[1:] == 1) & (a[:-1] == 0)).sum())
    return eps


def evaluate_benign(val: pd.DataFrame, tau: float) -> dict[str, Any]:
    d = _alarms(val, tau)
    hrs = exposure_hours(d)
    out: dict[str, Any] = {"hours": float(hrs), "windows": int(len(d)),
                           "clients": int(d["client_id"].nunique()),
                           "scorable_windows": int(d["drift_win"].notna().sum())}
    for name in ("alarm_cond", "alarm_seq", "alarm_drift", "alarm_comb",
                 "alarm_rule", "alarm_total"):
        fa = int(d[name].sum())
        out[name] = {"fa": fa, "fa_per_hour": float(fa / hrs) if hrs else float("nan")}
    out["alarm_total_episodes"] = int(_episodes(d))
    out["alarm_total_episodes_per_hour"] = float(out["alarm_total_episodes"] / hrs) if hrs else float("nan")
    out["alarm_total_clients"] = int(d.groupby("client_id")["alarm_total"].any().sum())
    return out


def evaluate_attack(atk: pd.DataFrame, tau: float) -> dict[str, Any]:
    d = _alarms(atk, tau)
    ben_m = d["role"].isin(["benign_matched", "benign_base"])
    hrs = exposure_hours(d[ben_m])
    out: dict[str, Any] = {"benign_hours": float(hrs), "per_variant": {}}
    for v in VARIANTS:
        m = (d["role"] == "attack") & (d["ladder_variant"] == v) & d["post_change"]
        v_out = {
            "n_attack_windows": int(m.sum()),
            "clients": int(d.loc[m, "client_id"].nunique()),
            "recall_total": float(d.loc[m, "alarm_total"].mean()) if m.any() else float("nan"),
            "recall_cond": float(d.loc[m, "alarm_cond"].mean()) if m.any() else float("nan"),
            "recall_seq": float(d.loc[m, "alarm_seq"].mean()) if m.any() else float("nan"),
            "recall_drift": float(d.loc[m, "alarm_drift"].mean()) if m.any() else float("nan"),
            "recall_rule": float(d.loc[m, "alarm_rule"].mean()) if m.any() else float("nan"),
            "episodes": int(_episodes(d[m])),
        }
        out["per_variant"][v] = v_out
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
    out["benign_alarms"]["alarm_total_episodes"] = int(_episodes(d[ben_m]))
    return out


def _auc_variant(d: pd.DataFrame, v: str) -> dict[str, float]:
    ben_m = d["role"].isin(["benign_matched", "benign_base"])
    m = (d["role"] == "attack") & (d["ladder_variant"] == v) & d["post_change"]
    sel = m | ben_m
    y = m[sel].astype(int).to_numpy()
    if y.sum() == 0 or y.sum() == len(y):
        return {"auc": float("nan"), "ci_low": float("nan"),
                "ci_high": float("nan"), "pr_auc": float("nan")}
    score = pd.to_numeric(d.loc[sel, "u_comb"], errors="coerce").fillna(0.0).to_numpy(float)
    clients = d.loc[sel, "client_id"].astype(str).to_numpy()
    auc, lo, hi, pr = _auc_bootstrap(y, score, clients, n_boot=N_BOOT_AUC, seed=42)
    return {"auc": float(auc), "ci_low": float(lo), "ci_high": float(hi),
            "pr_auc": float(pr)}


def run(out_dir: Path = OUT, capture_root: Path = CAPTURE_ROOT) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames: dict[str, pd.DataFrame] = {}
    parities: dict[str, Any] = {}
    for blk in (*CAL_BLOCKS, VAL_BLOCK, ATTACK_BLOCK):
        d, par = build_frame(Path(capture_root) / blk, blk == ATTACK_BLOCK)
        frames[blk] = d
        parities[blk] = par
    cal = pd.concat([frames[b] for b in CAL_BLOCKS], ignore_index=True)
    val = frames[VAL_BLOCK].copy()
    atk = frames[ATTACK_BLOCK].copy()
    scale_meta = add_scores(cal, val, atk)
    for blk, d in (("cal_all", cal), (VAL_BLOCK, val), (ATTACK_BLOCK, atk)):
        d.to_csv(out_dir / f"{blk}_features.csv", index=False)

    th = calibrate(cal)
    th.update(scale_meta)
    (out_dir / "thresholds_frozen.json").write_text(
        json.dumps(th, indent=2, ensure_ascii=False, default=float),
        encoding="utf-8")
    ev_val = evaluate_benign(val, th["tau_comb"])
    ev_atk = evaluate_attack(atk, th["tau_comb"])
    ev_atk["auc_by_variant"] = {v: _auc_variant(atk, v) for v in VARIANTS}
    variant_rec = {v: ev_atk["per_variant"][v]["recall_total"] for v in VARIANTS}
    checks = {v: bool(variant_rec[v] >= thr) for v, thr in DETECTABLE_MIN.items()}
    criteria = {
        "fa_val11_le_1": bool(ev_val["alarm_total"]["fa_per_hour"] <= FA_MAX),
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
        "plan": "fase1_v41_eval",
        "enmienda": 41,
        "parity": parities,
        "rows": {k: int(len(v)) for k, v in (("cal_all", cal),
                                             (VAL_BLOCK, val),
                                             (ATTACK_BLOCK, atk))},
        "cal_exposure_hours": th["hours"],
        "consistency": consistency,
        "thresholds": th,
        "val11_benign": ev_val,
        "attack_val12": ev_atk,
        "criteria": criteria,
        "note": ("Confirmatorio Enmienda 41; cal10i-l congelados; val11 y "
                 "attack_val12 nuevos; target cal 0.8 FA/h; metrica primaria "
                 "FA/h en ventanas, secundaria episodios/h."),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float),
        encoding="utf-8")
    print(f"[v41-eval] escrito en {out_dir}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="E7 alarma unica deriva robusta")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--capture-root", type=Path, default=CAPTURE_ROOT)
    args = ap.parse_args()
    run(out_dir=args.out_dir, capture_root=args.capture_root)


if __name__ == "__main__":
    main()
