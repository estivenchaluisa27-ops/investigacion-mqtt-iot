"""Fase 1 v3.8 - evaluacion E4: detector sostenido de L2-cond y hibrido OR.

Enmienda 38. Umbrales calibrados SOLO en `cal10c+cal10d` (~19 h, 128 clientes);
`attack_val9` es confirmatorio. `roll_mean_4` = media de `payload_topic_eta2`
sobre las 4 ventanas consecutivas mas recientes del cliente.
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
from .fase1_v37_eval import VARIANTS, build_frame, drift_delta_scores

ROOT = Path(__file__).resolve().parents[1]
CAPTURE_ROOT = ROOT / "out" / "fase1_v38_capture"
OUT = ROOT / "out" / "fase1_v38_eval"
TARGET_FA_PER_HOUR = 1.0
N_BOOT_TAU = 400
N_BOOT_AUC = 200
ROLL_WINDOW = 4
WINDOW_SCORES = ("topic_repeat_run_mean_frac", "publish_rate",
                 "payload_topic_eta2", "mahalanobis_12", "cusum_12")
VARIANT_DETECTOR = {
    "L2-0": "roll_mean_4",
    "L2-seq": "topic_repeat_run_mean_frac",
    "L2-cond": "roll_mean_4",
    "L2-drift": "drift_delta_score",
    "L2-takeover": "foreign_namespace_share",
}


def rolling_score(df: pd.DataFrame, col: str, k: int = ROLL_WINDOW) -> pd.Series:
    out = pd.Series(np.nan, index=df.index, dtype=float)
    for _, g in df.sort_values(["client_id", "window_index"]).groupby("client_id"):
        s = pd.to_numeric(g[col], errors="coerce").to_numpy(float)
        r = pd.Series(s).rolling(k, min_periods=k).mean().to_numpy(float)
        out.loc[g.index] = r
    return out


def add_scores(cal: pd.DataFrame, atk: pd.DataFrame) -> None:
    for d in (cal, atk):
        d["roll_mean_4"] = rolling_score(d, "payload_topic_eta2", ROLL_WINDOW)
        d["drift_delta_score"] = drift_delta_scores(d)


def calibrate(cal: pd.DataFrame) -> dict[str, Any]:
    hours = exposure_hours(cal)
    out: dict[str, Any] = {"rows": int(len(cal)),
                           "clients": int(cal["client_id"].nunique()),
                           "hours": float(hours),
                           "target_fa_per_hour": TARGET_FA_PER_HOUR,
                           "scores": {}}
    for name in ("roll_mean_4",) + WINDOW_SCORES:
        s_full = pd.to_numeric(cal[name], errors="coerce").to_numpy(float)
        m = np.isfinite(s_full)
        s = s_full[m]
        tau = threshold_cluster_bootstrap(cal[m].reset_index(drop=True), s,
                                          TARGET_FA_PER_HOUR, alpha=0.95,
                                          n_boot=N_BOOT_TAU, seed=0)
        fa = count_fa(s, tau)
        out["scores"][name] = {
            "threshold": float(tau), "rows_used": int(m.sum()),
            "fa_cal": int(fa),
            "fa_per_hour_cal": float(fa / hours) if hours else float("nan")}
    cal_delta = cal.groupby("client_id")["drift_delta_score"].first().dropna()
    out["drift_delta"] = {
        "cal_clients": int(len(cal_delta)),
        "threshold": float(cal_delta.max()),
        "mean": float(cal_delta.mean())}
    s_ns = pd.to_numeric(cal["foreign_namespace_share"], errors="coerce").fillna(0.0)
    fa_ns = int((s_ns > 0).sum())
    out["scores"]["foreign_namespace_share"] = {
        "threshold": 0.0, "fa_cal": fa_ns,
        "fa_per_hour_cal": float(fa_ns / hours) if hours else float("nan")}
    return out


def _window_recall(atk: pd.DataFrame, variant: str, score: str, tau: float,
                   rule_gt0: bool = False) -> dict[str, Any]:
    m = ((atk["role"] == "attack") & (atk["ladder_variant"] == variant)
         & atk["post_change"])
    if not m.any():
        return {"n_attack_windows": 0, "recall": float("nan")}
    s = pd.to_numeric(atk.loc[m, score], errors="coerce").fillna(0.0).to_numpy(float)
    alarm = (s > 0.0) if rule_gt0 else (s >= tau)
    return {"n_attack_windows": int(m.sum()), "recall": float(np.mean(alarm))}


def _client_recall(atk: pd.DataFrame, variant: str, tau: float) -> dict[str, Any]:
    scores = atk.groupby("client_id")["drift_delta_score"].first()
    atk_clients = sorted(atk.loc[(atk["role"] == "attack")
                                 & (atk["ladder_variant"] == variant)
                                 & atk["post_change"], "client_id"].unique())
    ben_clients = sorted(atk.loc[atk["role"].isin(["benign_matched", "benign_base"]),
                                 "client_id"].unique())
    rec = float(np.mean(scores.loc[atk_clients] >= tau)) if atk_clients else float("nan")
    fa = int((scores.loc[ben_clients] >= tau).sum())
    return {"n_attack_clients": len(atk_clients), "recall": rec,
            "benign_clients": len(ben_clients), "fa_benign_clients": fa}


def evaluate(atk: pd.DataFrame, th: dict[str, Any]) -> dict[str, Any]:
    ben_m = atk["role"].isin(["benign_matched", "benign_base"])
    hrs = exposure_hours(atk[ben_m])
    out: dict[str, Any] = {"benign_hours": float(hrs), "per_variant": {}}
    tau_roll = th["scores"]["roll_mean_4"]["threshold"]
    tau_seq = th["scores"]["topic_repeat_run_mean_frac"]["threshold"]
    tau_rate = th["scores"]["publish_rate"]["threshold"]
    tau_drift = th["drift_delta"]["threshold"]
    # alarmas por ventana
    atk["alarm_roll"] = pd.to_numeric(atk["roll_mean_4"], errors="coerce").fillna(0.0) >= tau_roll
    atk["alarm_seq"] = pd.to_numeric(atk["topic_repeat_run_mean_frac"], errors="coerce").fillna(0.0) >= tau_seq
    atk["alarm_drift"] = atk.groupby("client_id")["drift_delta_score"].transform("first") >= tau_drift
    atk["alarm_ns"] = pd.to_numeric(atk["foreign_namespace_share"], errors="coerce").fillna(0.0) > 0
    atk["alarm_or"] = (atk["alarm_roll"] | atk["alarm_seq"]
                       | atk["alarm_drift"] | atk["alarm_ns"])

    for variant in VARIANTS:
        m = ((atk["role"] == "attack") & (atk["ladder_variant"] == variant)
             & atk["post_change"])
        v: dict[str, Any] = {
            "n_attack_windows": int(m.sum()),
            "roll_mean_4": _window_recall(atk, variant, "roll_mean_4", tau_roll),
            "topic_repeat_run_mean_frac": _window_recall(
                atk, variant, "topic_repeat_run_mean_frac", tau_seq),
            "publish_rate": _window_recall(atk, variant, "publish_rate", tau_rate),
            "payload_topic_eta2": _window_recall(
                atk, variant, "payload_topic_eta2",
                th["scores"]["payload_topic_eta2"]["threshold"]),
            "drift_delta_score": _client_recall(atk, variant, tau_drift),
            "foreign_namespace_share": _window_recall(
                atk, variant, "foreign_namespace_share", 0.0, rule_gt0=True),
        }
        for name in ("alarm_roll", "alarm_seq", "alarm_drift",
                     "alarm_ns", "alarm_or"):
            v[name] = {"recall": float(atk.loc[m, name].mean()) if m.any() else float("nan")}
        # AUC del score sostenido (cond vs benigno) y de seq si aplica
        sel = m | ben_m
        y = m[sel].astype(int).to_numpy()
        clients = atk.loc[sel, "client_id"].astype(str).to_numpy()
        auc, lo, hi, pr = _auc_bootstrap(
            y, pd.to_numeric(atk.loc[sel, "roll_mean_4"], errors="coerce").fillna(0.0).to_numpy(float),
            clients, n_boot=N_BOOT_AUC, seed=42)
        v["roll_mean_4_auc"] = {"auc": auc, "ci_low": lo, "ci_high": hi, "pr_auc": pr}
        out["per_variant"][variant] = v

    # FA/h realizada en benignos para cada alarma
    fa_out: dict[str, Any] = {}
    for name in ("alarm_roll", "alarm_seq", "alarm_drift",
                 "alarm_ns", "alarm_or"):
        fa = int(atk.loc[ben_m, name].sum())
        fa_out[name] = {"fa_benign": fa, "hour_benign": float(hrs),
                        "fa_per_hour": float(fa / hrs) if hrs else float("nan")}
    out["benign_alarms"] = fa_out
    # recall global del hibrido OR y por variante
    att = (atk["role"] == "attack") & atk["post_change"]
    out["global_or"] = {
        "recall_global": float(atk.loc[att, "alarm_or"].mean()),
        "fa_per_hour": fa_out["alarm_or"]["fa_per_hour"],
        "recall_by_variant": {v: float(atk.loc[(atk["role"] == "attack")
                                               & (atk["ladder_variant"] == v)
                                               & atk["post_change"], "alarm_or"].mean())
                              for v in VARIANTS},
    }
    # umbral de OR: una alarma si cualquiera dispara; no hay un score unico
    # por eso FA/h se reporta sobre ventanas benignas de attack_val9.
    return out


def run(out_dir: Path = OUT, capture_root: Path = CAPTURE_ROOT) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cal_parts, parities = [], {}
    for blk in ("cal10c", "cal10d"):
        d, par = build_frame(Path(capture_root) / blk, False)
        parities[blk] = par
        cal_parts.append(d)
    cal = pd.concat(cal_parts, ignore_index=True)
    atk, par = build_frame(Path(capture_root) / "attack_val9", True)
    parities["attack_val9"] = par
    add_scores(cal, atk)
    cal.to_csv(out_dir / "cal10cd_features.csv", index=False)
    atk.to_csv(out_dir / "attack_val9_features.csv", index=False)

    th = calibrate(cal)
    (out_dir / "thresholds_frozen.json").write_text(
        json.dumps(th, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    ev = evaluate(atk, th)

    atk_rows = atk[atk["role"] == "attack"]
    consistency = {
        "attack_windows_total": int(len(atk_rows)),
        "attack_windows_post_change": int(atk_rows["post_change"].sum()),
        "attack_windows_label1": int((atk_rows["label"] == 1).sum()),
        "attack_post_change_label1": int(((atk_rows["label"] == 1)
                                          & atk_rows["post_change"]).sum()),
    }
    primary = {}
    for v, det in VARIANT_DETECTOR.items():
        vv = ev["per_variant"][v]
        if det == "drift_delta_score":
            entry = vv[det]
            rec = entry["recall"]
            fa_val = float(entry["fa_benign_clients"])
        elif det == "foreign_namespace_share":
            entry = vv[det]
            rec = entry["recall"]
            fa_val = int(ev["benign_alarms"]["alarm_ns"]["fa_benign"])
        else:
            entry = vv[det]
            rec = entry["recall"]
            fa_val = int(ev["benign_alarms"]["alarm_roll"]["fa_benign"]) if det == "roll_mean_4" else float("nan")
        primary[v] = {"detector": det, "recall": rec,
                      "fa_benign": fa_val,
                      "auc": vv.get("roll_mean_4_auc")}

    summary = {
        "plan": "fase1_v38_eval",
        "enmienda": 38,
        "parity": parities,
        "rows": {"cal10cd": int(len(cal)), "attack_val9": int(len(atk))},
        "cal_exposure_hours": float(th["hours"]),
        "rows_by_role_attack_val9": atk["role"].value_counts().to_dict(),
        "consistency": consistency,
        "thresholds": th,
        "primary_by_variant": primary,
        "evaluation": ev,
        "note": ("Confirmatorio Enmienda 38: roll_mean_4 y umbrales congelados en "
                 "cal10c+cal10d; attack_val9 nuevo. attack_val8 solo exploratorio."),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float),
        encoding="utf-8")
    print(f"[v38-eval] escrito en {out_dir}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="E4 evaluacion L2-cond sostenido")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--capture-root", type=Path, default=CAPTURE_ROOT)
    args = ap.parse_args()
    run(out_dir=args.out_dir, capture_root=args.capture_root)


if __name__ == "__main__":
    main()
