"""Fase 1 - E2 calibracion (desarrollo): umbral con bloque benigno mixto.

E2 de desarrollo mostro que AE12 tiene placebo sano y OOD cercano OK, pero
FPR 99 % en OOD con deriva fuerte cuando el umbral sale solo de val benigna.
Aqui se compara el umbral de validacion contra un umbral calibrado en un
bloque benigno separado que incluye patrones OOD (cercano + deriva), sin
usar nunca los bloques de test para elegirlo.

Datos simulados de DESARROLLO; el testbed real sigue siendo la puerta E2.
Uso:
    .venv\\Scripts\\python.exe -m src.fase1_e2_cal
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .baseline import SEEDS, _scaler_fit, train_ae
from .fase1_episodes import generate_attack_windows, generate_benign_windows
from .features import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "out" / "fase1_e2_cal"
FEATURE_SETS = {
    "ae12": list(FEATURE_NAMES),
    "ae11_nopayload": [f for f in FEATURE_NAMES if f != "payload_len_mean"],
}


def _score(model, Z):
    return np.mean((Z - model.predict(Z, verbose=0)) ** 2, axis=1)


def build_splits():
    return {
        "train": generate_benign_windows(
            [f"tr_{i:03d}" for i in range(24)],
            sessions=4, messages_per_session=1500, seed=4200),
        "val": generate_benign_windows(
            [f"va_{i:03d}" for i in range(8)],
            sessions=4, messages_per_session=1000, seed=4300),
        "test_id": generate_benign_windows(
            [f"te_{i:03d}" for i in range(12)],
            sessions=4, messages_per_session=1500, seed=4400),
        "ood_near": generate_benign_windows(
            [f"on_{i:03d}" for i in range(16)],
            sessions=4, messages_per_session=2500, seed=4500, ood=False),
        "ood_shift": generate_benign_windows(
            [f"os_{i:03d}" for i in range(16)],
            sessions=4, messages_per_session=2500, seed=4500, ood=True),
        "cal_near": generate_benign_windows(
            [f"cn_{i:03d}" for i in range(8)],
            sessions=4, messages_per_session=2500, seed=4550, ood=False),
        "cal_shift": generate_benign_windows(
            [f"cs_{i:03d}" for i in range(8)],
            sessions=4, messages_per_session=2500, seed=4560, ood=True),
        "attack_dev": generate_attack_windows(
            [f"at_{i:03d}" for i in range(4)],
            families=["flood", "compromised", "mimic_l1"],
            sessions=1, messages_per_session=300, seed=4600, stride=1),
    }


def run(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    print("generando splits de desarrollo + calibracion...", flush=True)
    sp = build_splits()
    split_summary = {
        name: {"windows": int(len(df)), "clients": int(df["client_id"].nunique()),
               "attack_windows": int((df["label"] == 1).sum())}
        for name, df in sp.items()
    }

    rows: list[dict] = []
    for seed in SEEDS:
        for fs_name, features in FEATURE_SETS.items():
            X = {k: sp[k][features].to_numpy(dtype=float)
                 for k in ("train", "val", "test_id", "ood_near", "ood_shift",
                           "cal_near", "cal_shift", "attack_dev")}
            mean, std = _scaler_fit(X["train"])
            Z = {k: (v - mean) / std for k, v in X.items()}
            print(f"entrenando {fs_name} seed={seed} ...", flush=True)
            model = train_ae(Z["train"], Z["val"], seed)
            S = {k: _score(model, Z[k]) for k in Z}
            att_fam = sp["attack_dev"]["attack_family"].to_numpy()

            thresholds = {
                "val_p99": float(np.percentile(S["val"], 99)),
                "cal_near_p99": float(np.percentile(S["cal_near"], 99)),
                "cal_shift_p99": float(np.percentile(S["cal_shift"], 99)),
                "cal_mix_p95": float(np.percentile(
                    np.r_[S["cal_near"], S["cal_shift"]], 95)),
                "cal_mix_p99": float(np.percentile(
                    np.r_[S["cal_near"], S["cal_shift"]], 99)),
            }
            for policy, thr in thresholds.items():
                row = {
                    "model": fs_name, "seed": seed, "threshold_policy": policy,
                    "threshold": thr,
                    "n_val": int(len(S["val"])),
                    "n_cal_near": int(len(S["cal_near"])),
                    "n_cal_shift": int(len(S["cal_shift"])),
                    "fpr_test_id": float((S["test_id"] >= thr).mean()),
                    "fpr_ood_near": float((S["ood_near"] >= thr).mean()),
                    "fpr_ood_shift": float((S["ood_shift"] >= thr).mean()),
                    "recall_attack_dev": float((S["attack_dev"] >= thr).mean()),
                    "auc_attack_dev_vs_id": float(roc_auc_score(
                        np.r_[np.zeros(len(S["test_id"])), np.ones(len(S["attack_dev"]))],
                        np.r_[S["test_id"], S["attack_dev"]])),
                }
                for fam in ("flood", "compromised", "mimic_l1"):
                    fm = att_fam == fam
                    row[f"recall_dev_{fam}"] = float((S["attack_dev"][fm] >= thr).mean())
                rows.append(row)

    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "e2_cal_metrics.csv", index=False)
    agg = metrics.groupby(["model", "threshold_policy"]).agg(
        fpr_test_id_mean=("fpr_test_id", "mean"),
        fpr_ood_near_mean=("fpr_ood_near", "mean"),
        fpr_ood_shift_mean=("fpr_ood_shift", "mean"),
        recall_attack_dev_mean=("recall_attack_dev", "mean"),
        recall_dev_flood_mean=("recall_dev_flood", "mean"),
        recall_dev_compromised_mean=("recall_dev_compromised", "mean"),
        recall_dev_mimic_l1_mean=("recall_dev_mimic_l1", "mean"),
        auc_attack_dev_mean=("auc_attack_dev_vs_id", "mean"),
    ).reset_index()
    agg.to_csv(out / "e2_cal_summary.csv", index=False)

    p99 = agg[agg["threshold_policy"] == "cal_mix_p99"].set_index("model")
    ae12 = p99.loc["ae12"]
    ae11 = p99.loc["ae11_nopayload"]
    summary = {
        "plan": "e2_cal_dev_simulator",
        "note": "Desarrollo simulado; el testbed real sigue siendo la puerta E2 definitiva.",
        "splits": split_summary,
        "summary": agg.to_dict(orient="records"),
        "cal_mix_p99": {
            "ae12": {
                "fpr_ood_near": float(ae12["fpr_ood_near_mean"]),
                "fpr_ood_shift": float(ae12["fpr_ood_shift_mean"]),
                "recall_attack_dev": float(ae12["recall_attack_dev_mean"]),
                "recall_dev_flood": float(ae12["recall_dev_flood_mean"]),
                "recall_dev_compromised": float(ae12["recall_dev_compromised_mean"]),
                "recall_dev_mimic_l1": float(ae12["recall_dev_mimic_l1_mean"]),
                "ood_near_ok_le_2pct": bool(ae12["fpr_ood_near_mean"] <= 0.02),
                "ood_shift_ok_le_2pct": bool(ae12["fpr_ood_shift_mean"] <= 0.02),
                "e2_cal_dev_gate_ok": bool(
                    ae12["fpr_ood_near_mean"] <= 0.02 and ae12["fpr_ood_shift_mean"] <= 0.02),
            },
            "ae11_nopayload": {
                "fpr_ood_near": float(ae11["fpr_ood_near_mean"]),
                "fpr_ood_shift": float(ae11["fpr_ood_shift_mean"]),
                "recall_attack_dev": float(ae11["recall_attack_dev_mean"]),
                "ood_near_ok_le_2pct": bool(ae11["fpr_ood_near_mean"] <= 0.02),
                "ood_shift_ok_le_2pct": bool(ae11["fpr_ood_shift_mean"] <= 0.02),
                "e2_cal_dev_gate_ok": bool(
                    ae11["fpr_ood_near_mean"] <= 0.02 and ae11["fpr_ood_shift_mean"] <= 0.02),
            },
        },
    }
    (out / "e2_cal_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="E2 calibracion desarrollo")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    summary = run(args.out)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
