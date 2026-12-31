"""Fase 1 v2 - validacion de ataque con tau congelado (Enmienda 19).

Lee el bloque de ataque nuevo `out/fase1_v2_attack_val3/final_test/` y los
umbrales congelados de la Enmienda 18 (`out/fase1_tau_protocol_val3_near/`),
entrena AE/scaler solo con `train`/`val` benignos v2 y evalua AE12, AE11 y
`max|z|_12` con `score >= tau` sin recalibrar. No usa `final_test`.

Uso:
    .venv\\Scripts\\python.exe -m src.fase1_v2_attack_val3_eval
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd

from .fase1_dev_shortcut_audit import paired_bootstrap
from .fase1_tau_protocol import _method_scores, exposure_hours
from .fase1_v2_capture import DEFAULT_OUT

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "fase1_v2_attack_val3_eval"
ATTACK_CSV = (ROOT / "out" / "fase1_v2_attack_val3" / "final_test" /
              "windows_stride50.csv")
THRESHOLDS_CSV = (ROOT / "out" / "fase1_tau_protocol_val3_near" /
                  "tau_thresholds_per_seed.csv")
SEEDS = [42, 43, 44]
TARGET_FA_PER_HOUR = 1.0
CAL_SOURCE = "cal_near"
METHODS = ["ae12", "ae11_nopayload", "max_abs_z_12"]
CONTRASTS = [("ae12", "max_abs_z_12"),
             ("ae11_nopayload", "max_abs_z_12")]


def load_frozen_thresholds(path: Path = THRESHOLDS_CSV,
                           cal_source: str = CAL_SOURCE,
                           target: float = TARGET_FA_PER_HOUR,
                           seeds=SEEDS) -> dict[tuple[str, int], float]:
    df = pd.read_csv(path)
    sel = df[(df["cal_source"] == cal_source) &
             (df["target_fa_per_hour"] == target)]
    out = {(str(r.method), int(r.seed)): float(r.threshold)
           for r in sel.itertuples(index=False)}
    missing = [(m, s) for m in METHODS for s in seeds if (m, s) not in out]
    if missing:
        raise ValueError(f"faltan umbrales congelados: {missing}")
    return out


def attack_scores(attack_df: pd.DataFrame, seeds=SEEDS,
                  data_dir: Path = DEFAULT_OUT) -> dict[tuple[str, int], np.ndarray]:
    parts = {
        "train": pd.read_csv(data_dir / "train" / "windows_stride50.csv"),
        "val": pd.read_csv(data_dir / "val" / "windows_stride50.csv"),
        "attack_val3": attack_df,
    }
    out: dict[tuple[str, int], np.ndarray] = {}
    for seed in seeds:
        scores = _method_scores(parts, seed)
        for method in METHODS:
            out[(method, seed)] = scores[method]["attack_val3"]
    return out


def evaluate(attack_df: pd.DataFrame, thresholds: dict[tuple[str, int], float],
             scores: dict[tuple[str, int], np.ndarray], seeds=SEEDS) -> dict:
    y = attack_df["label"].to_numpy() == 1
    benign = ~y
    kind = attack_df["final_kind"].astype(str).to_numpy()
    benign_hours = float(exposure_hours(attack_df.loc[benign]))
    rows = []
    det_store: dict[tuple[str, int], np.ndarray] = {}

    for seed in seeds:
        for method in METHODS:
            thr = float(thresholds[(method, seed)])
            det = scores[(method, seed)] >= thr
            det_store[(method, seed)] = det
            fa = int(det[benign].sum())
            rows.append({
                "method": method,
                "seed": int(seed),
                "threshold": thr,
                "n_windows": int(len(attack_df)),
                "n_attack": int(y.sum()),
                "n_benign": int(benign.sum()),
                "benign_hours": benign_hours,
                "false_alarms": fa,
                "fpr_window": float(fa / max(1, benign.sum())),
                "fa_per_hour": float(fa / benign_hours) if benign_hours else float("nan"),
                "recall_global": float(det[y].mean()),
                "recall_L2": float(det[y & (kind == "compromise_L2")].mean()),
                "recall_L1_sub": float(det[y & (kind == "compromise_L1_sub")].mean()),
                "n_L2": int((y & (kind == "compromise_L2")).sum()),
                "n_L1_sub": int((y & (kind == "compromise_L1_sub")).sum()),
            })
    per_seed = pd.DataFrame(rows)
    summary = per_seed.groupby("method", sort=False).agg(
        threshold_mean=("threshold", "mean"),
        false_alarms_mean=("false_alarms", "mean"),
        fa_per_hour_mean=("fa_per_hour", "mean"),
        fpr_window_mean=("fpr_window", "mean"),
        recall_global_mean=("recall_global", "mean"),
        recall_global_std=("recall_global", "std"),
        recall_L2_mean=("recall_L2", "mean"),
        recall_L2_std=("recall_L2", "std"),
        recall_L1_sub_mean=("recall_L1_sub", "mean"),
        recall_L1_sub_std=("recall_L1_sub", "std"),
        n_seeds=("seed", "nunique"),
        benign_hours=("benign_hours", "first"),
        n_attack=("n_attack", "first"),
        n_benign=("n_benign", "first"),
    ).reset_index()

    clients = attack_df["client_id"].to_numpy()
    masks = {"global": y,
             "L2": y & (kind == "compromise_L2"),
             "L1_sub": y & (kind == "compromise_L1_sub")}
    paired_rows = []
    for subset, mask in masks.items():
        cls = clients[mask]
        for a_name, b_name in CONTRASTS:
            for seed in seeds:
                a = det_store[(a_name, seed)][mask].astype(float)
                b = det_store[(b_name, seed)][mask].astype(float)
                d = paired_bootstrap(cls, a, b, n_boot=2000)
                paired_rows.append({
                    "subset": subset, "contrast": f"{a_name}-{b_name}",
                    "seed": int(seed), "n_windows": int(mask.sum()),
                    "recall_a": float(a.mean()), "recall_b": float(b.mean()),
                    **d,
                })
            # delta con deteccion promediada sobre semillas (ventana a ventana)
            a_avg = np.mean([det_store[(a_name, s)][mask].astype(float)
                             for s in seeds], axis=0)
            b_avg = np.mean([det_store[(b_name, s)][mask].astype(float)
                             for s in seeds], axis=0)
            d = paired_bootstrap(cls, a_avg, b_avg, n_boot=2000)
            paired_rows.append({
                "subset": subset, "contrast": f"{a_name}-{b_name}",
                "seed": -1, "n_windows": int(mask.sum()),
                "recall_a": float(a_avg.mean()), "recall_b": float(b_avg.mean()),
                **d,
            })
    paired = pd.DataFrame(paired_rows)
    paired_seedavg = paired[paired["seed"] == -1].copy()

    recall_by_method = {
        str(r.method): float(r.recall_global_mean)
        for r in summary.itertuples(index=False)
    }
    fa_ok = bool((summary["fa_per_hour_mean"] <= TARGET_FA_PER_HOUR).all())
    superiority = {}
    for a_name, b_name in CONTRASTS:
        row = paired_seedavg[
            (paired_seedavg["subset"] == "global") &
            (paired_seedavg["contrast"] == f"{a_name}-{b_name}")
        ].iloc[0]
        fa_a = float(summary.loc[summary["method"] == a_name,
                                  "fa_per_hour_mean"].iloc[0])
        ok = bool(fa_ok and fa_a <= TARGET_FA_PER_HOUR and
                  float(row["recall_a"] - row["recall_b"]) >= 0.05 and
                  float(row["ci95_lo"]) > 0.0)
        superiority[f"{a_name}_vs_{b_name}"] = ok

    return {
        "per_seed": per_seed,
        "summary": summary,
        "paired": paired,
        "paired_seedavg": paired_seedavg,
        "criteria": {
            "fa_control_ok_all_methods": fa_ok,
            "superiority_ae_global_5pp_ci_excludes_0": superiority,
            "thresholds_frozen_cal_source": CAL_SOURCE,
            "target_fa_per_hour": TARGET_FA_PER_HOUR,
        },
        "meta": {
            "n_windows": int(len(attack_df)),
            "n_attack": int(y.sum()),
            "n_benign": int(benign.sum()),
            "attack_by_kind": {k: int((y & (kind == k)).sum())
                               for k in sorted(set(kind))},
            "benign_hours": benign_hours,
        },
    }


def run(out_dir: Path = OUT, attack_csv: Path = ATTACK_CSV,
        thresholds_csv: Path = THRESHOLDS_CSV,
        data_dir: Path = DEFAULT_OUT, seeds=SEEDS) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    attack_df = pd.read_csv(attack_csv)
    thresholds = load_frozen_thresholds(thresholds_csv, seeds=seeds)
    scores = attack_scores(attack_df, seeds=seeds, data_dir=data_dir)
    res = evaluate(attack_df, thresholds, scores, seeds=seeds)
    res["per_seed"].to_csv(out_dir / "attack_eval_per_seed.csv", index=False)
    res["summary"].to_csv(out_dir / "attack_eval_summary.csv", index=False)
    res["paired"].to_csv(out_dir / "attack_paired_delta.csv", index=False)
    res["paired_seedavg"].to_csv(
        out_dir / "attack_paired_delta_seedavg.csv", index=False)
    payload = {
        "plan": "fase1_v2_attack_val3_eval",
        "attack_csv": str(attack_csv),
        "thresholds_csv": str(thresholds_csv),
        "seeds": list(seeds),
        "criteria": res["criteria"],
        "meta": res["meta"],
        "summary": res["summary"].to_dict(orient="records"),
        "paired_seedavg": res["paired_seedavg"].to_dict(orient="records"),
    }
    (out_dir / "attack_eval_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluacion attack_val3 a tau fijo")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--attack-csv", type=Path, default=ATTACK_CSV)
    ap.add_argument("--thresholds-csv", type=Path, default=THRESHOLDS_CSV)
    args = ap.parse_args()
    print(json.dumps(run(out_dir=args.out_dir, attack_csv=args.attack_csv,
                          thresholds_csv=args.thresholds_csv),
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
