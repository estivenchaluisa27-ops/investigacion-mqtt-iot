"""Fase 1 - E2 (desarrollo): placebo y bloque benigno OOD para AE-MQTT.

Entrena AE-MQTT (12 features y 12 sin payload_len_mean) SOLO con benigno de
episodios simulados de desarrollo y evalua:

- AUC de placebo: etiquetar como atacante un cliente benigno al azar;
- FPR en bloque benigno OOD (clientes/patrones nuevos) con umbral p99 de
  validacion benigna;
- recall en un bloque de ataque de desarrollo (solo sanity, no es E3/E4).

Los datos son simulados a proposito: esta es una prueba de desarrollo del
harness, no un resultado del testbed. El testbed real queda para E3/E4.

Uso:
    .venv\\Scripts\\python.exe -m src.fase1_e2
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .baseline import SEEDS, _scaler_fit, train_ae
from .fase1_episodes import (generate_attack_windows, generate_benign_windows)
from .features import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "out" / "fase1_e2"

FEATURE_SETS = {
    "ae12": list(FEATURE_NAMES),
    "ae11_nopayload": [f for f in FEATURE_NAMES if f != "payload_len_mean"],
}
PLACEBO_DRAWS = 40


def _score(model, Z: np.ndarray) -> np.ndarray:
    recon = model.predict(Z, verbose=0)
    return np.mean((Z - recon) ** 2, axis=1)


def placebo_aucs(scores: np.ndarray, clients: np.ndarray, seed: int,
                 draws: int = PLACEBO_DRAWS) -> list[float]:
    rng = random.Random(seed)
    unique = sorted(set(clients.tolist()))
    out: list[float] = []
    for _ in range(draws):
        chosen = rng.choice(unique)
        y = (clients == chosen).astype(int)
        if y.sum() == 0 or y.sum() == len(y):
            continue
        out.append(float(roc_auc_score(y, scores)))
    return out


def run_e2(out: Path, train_clients: int = 24, attack_clients: int = 4) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    print("generando episodios de desarrollo...", flush=True)
    # Todos los client_id tienen la misma longitud para que la longitud del
    # topico no introduzca una diferencia artificial de split.
    train_df = generate_benign_windows(
        [f"tr_{i:03d}" for i in range(train_clients)],
        sessions=4, messages_per_session=1500, seed=4200)
    val_df = generate_benign_windows(
        [f"va_{i:03d}" for i in range(8)],
        sessions=4, messages_per_session=1000, seed=4300)
    test_df = generate_benign_windows(
        [f"te_{i:03d}" for i in range(12)],
        sessions=4, messages_per_session=1500, seed=4400)
    # OOD cercano: clientes/sesiones nuevos con la misma poblacion benigna.
    ood_near_df = generate_benign_windows(
        [f"on_{i:03d}" for i in range(16)],
        sessions=4, messages_per_session=2500, seed=4500, ood=False)
    # OOD con deriva: nuevos patrones (payload, QoS, topicos, pausas).
    ood_shift_df = generate_benign_windows(
        [f"os_{i:03d}" for i in range(16)],
        sessions=4, messages_per_session=2500, seed=4500, ood=True)
    attack_df = generate_attack_windows(
        [f"at_{i:03d}" for i in range(attack_clients)],
        families=["flood", "compromised", "mimic_l1"],
        sessions=1, messages_per_session=300, seed=4600, stride=1)

    splits = {"train": train_df, "val": val_df, "test_id": test_df,
              "ood_near": ood_near_df, "ood_shift": ood_shift_df,
              "attack_dev": attack_df}
    split_summary = {
        name: {
            "windows": int(len(df)),
            "clients": int(df["client_id"].nunique()),
            "attack_windows": int((df["label"] == 1).sum()),
            "attack_families": sorted(df.loc[df["label"] == 1, "attack_family"].unique().tolist()),
        }
        for name, df in splits.items()
    }
    (out / "e2_split_summary.json").write_text(
        json.dumps(split_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    metric_rows: list[dict] = []
    placebo_rows: list[dict] = []
    for seed in SEEDS:
        for fs_name, features in FEATURE_SETS.items():
            Xtr = train_df[features].to_numpy(dtype=float)
            Xva = val_df[features].to_numpy(dtype=float)
            Xte = test_df[features].to_numpy(dtype=float)
            Xood_near = ood_near_df[features].to_numpy(dtype=float)
            Xood_shift = ood_shift_df[features].to_numpy(dtype=float)
            Xatt = attack_df[features].to_numpy(dtype=float)
            att_families = attack_df["attack_family"].to_numpy()

            mean, std = _scaler_fit(Xtr)
            Ztr = (Xtr - mean) / std
            Zva = (Xva - mean) / std
            Zte = (Xte - mean) / std
            Zood_near = (Xood_near - mean) / std
            Zood_shift = (Xood_shift - mean) / std
            Zatt = (Xatt - mean) / std

            print(f"entrenando {fs_name} seed={seed} ...", flush=True)
            model = train_ae(Ztr, Zva, seed)
            s_va = _score(model, Zva)
            s_te = _score(model, Zte)
            s_ood_near = _score(model, Zood_near)
            s_ood_shift = _score(model, Zood_shift)
            s_att = _score(model, Zatt)

            for policy, pct in (("p95", 95.0), ("p99", 99.0)):
                thr = float(np.percentile(s_va, pct))
                m = {
                    "model": fs_name, "seed": seed, "threshold_policy": policy,
                    "threshold": thr,
                    "n_train": int(len(Ztr)), "n_val": int(len(Zva)),
                    "n_test_id": int(len(Zte)),
                    "n_ood_near": int(len(Zood_near)),
                    "n_ood_shift": int(len(Zood_shift)),
                    "n_attack_dev": int(len(Zatt)),
                    "fpr_test_id": float((s_te >= thr).mean()),
                    "fpr_ood_near": float((s_ood_near >= thr).mean()),
                    "fpr_ood_shift": float((s_ood_shift >= thr).mean()),
                    "recall_attack_dev": float((s_att >= thr).mean()),
                    "auc_attack_dev_vs_id": float(roc_auc_score(
                        np.r_[np.zeros(len(s_te)), np.ones(len(s_att))],
                        np.r_[s_te, s_att])) if len(s_att) else float("nan"),
                }
                for fam in ("flood", "compromised", "mimic_l1"):
                    fm = att_families == fam
                    m[f"recall_dev_{fam}"] = (
                        float((s_att[fm] >= thr).mean()) if fm.sum() else float("nan"))
                metric_rows.append(m)

            aucs = placebo_aucs(s_te, test_df["client_id"].to_numpy(), seed)
            placebo_rows.append({
                "model": fs_name, "seed": seed, "draws": len(aucs),
                "auc_placebo_mean": float(np.mean(aucs)),
                "auc_placebo_std": float(np.std(aucs)),
                "auc_placebo_min": float(np.min(aucs)),
                "auc_placebo_max": float(np.max(aucs)),
                "frac_draws_in_045_055": float(np.mean(
                    [0.45 <= a <= 0.55 for a in aucs])),
            })

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(out / "e2_metrics.csv", index=False)
    placebo = pd.DataFrame(placebo_rows)
    placebo.to_csv(out / "e2_placebo.csv", index=False)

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
    plac = placebo.groupby("model").agg(
        auc_placebo_mean=("auc_placebo_mean", "mean"),
        auc_placebo_min=("auc_placebo_mean", "min"),
        auc_placebo_max=("auc_placebo_mean", "max"),
    ).reset_index()
    summary_table = agg.merge(plac, on="model", how="left")
    summary_table.to_csv(out / "e2_summary.csv", index=False)

    p99 = summary_table[summary_table["threshold_policy"] == "p99"].set_index("model")
    primary = p99.loc["ae12"]
    secondary = p99.loc["ae11_nopayload"]
    summary = {
        "plan": "e2_dev_simulator",
        "note": "Resultado de DESARROLLO con episodios simulados; no es testbed ni resultado final E3/E4.",
        "splits": split_summary,
        "feature_sets": FEATURE_SETS,
        "seeds": SEEDS,
        "placebo_draws": PLACEBO_DRAWS,
        "summary": summary_table.to_dict(orient="records"),
        "gate_p99_ae12": {
            "placebo_mean": float(primary["auc_placebo_mean"]),
            "placebo_ok_045_055": bool(0.45 <= primary["auc_placebo_mean"] <= 0.55),
            "fpr_ood_near": float(primary["fpr_ood_near_mean"]),
            "ood_near_ok_le_2pct": bool(primary["fpr_ood_near_mean"] <= 0.02),
            "fpr_ood_shift": float(primary["fpr_ood_shift_mean"]),
            "ood_shift_ok_le_2pct": bool(primary["fpr_ood_shift_mean"] <= 0.02),
            "e2_dev_gate_ok": bool(
                0.45 <= primary["auc_placebo_mean"] <= 0.55
                and primary["fpr_ood_near_mean"] <= 0.02
                and primary["fpr_ood_shift_mean"] <= 0.02),
        },
        "gate_p99_ae11_nopayload": {
            "placebo_mean": float(secondary["auc_placebo_mean"]),
            "placebo_ok_045_055": bool(0.45 <= secondary["auc_placebo_mean"] <= 0.55),
            "fpr_ood_near": float(secondary["fpr_ood_near_mean"]),
            "ood_near_ok_le_2pct": bool(secondary["fpr_ood_near_mean"] <= 0.02),
            "fpr_ood_shift": float(secondary["fpr_ood_shift_mean"]),
            "ood_shift_ok_le_2pct": bool(secondary["fpr_ood_shift_mean"] <= 0.02),
            "e2_dev_gate_ok": bool(
                0.45 <= secondary["auc_placebo_mean"] <= 0.55
                and secondary["fpr_ood_near_mean"] <= 0.02
                and secondary["fpr_ood_shift_mean"] <= 0.02),
        },
    }
    (out / "e2_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="E2 desarrollo: placebo y benigno OOD")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--train-clients", type=int, default=24)
    parser.add_argument("--attack-clients", type=int, default=4)
    args = parser.parse_args()
    summary = run_e2(args.out, args.train_clients, args.attack_clients)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
