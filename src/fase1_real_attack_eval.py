"""Fase 1 - evaluacion real con ataque mixto (testbed 1884).

Entrena AE12 y AE11 solo con train benigno real y evalua:
- FPR en test/ood_near/ood_shift benignos reales.
- recall por familia, variante de mimetismo y estrato de fraccion de ataque en
  `attack_test` (captura mixta concurrente, 700 ventanas de ataque, 276
  benignas no solapadas).
- recall@FPR 1 % y 5 % usando umbral sobre benignos de test (tie-aware) y
  umbrales de despliegue val_p99 / cal_mix_p99.
- reglas max|z| 12 features y oraculo |z| payload_len_mean.
- bootstrap IC95 por cliente/episodio (1000 remuestreos) para recall.

Uso:
    .venv\\Scripts\\python.exe -m src.fase1_real_attack_eval
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd

from .baseline import SEEDS, _scaler_fit, train_ae
from .fase1_real_eval import (abs_z_feature, ae_score, load_partitions,
                              max_abs_z)
from .features import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]
CAPTURE = ROOT / "out" / "fase1_real_capture"
ATTACKS = ROOT / "out" / "fase1_real_attacks" / "attack_test" / "windows_stride50.csv"
DEFAULT_OUT = ROOT / "out" / "fase1_real_attack_eval"
FEATURE_SETS = {
    "ae12": list(FEATURE_NAMES),
    "ae11_nopayload": [f for f in FEATURE_NAMES if f != "payload_len_mean"],
}
EVAL_BLOCKS = ["test", "ood_near", "ood_shift"]
FAMILIES = ["flood", "compromised", "subscribe"]
VARIANTS = ["L0", "L1", "L2"]
STRATA = ["1", "2-5", "6-10", "11-25", "26-49", "50"]
POLICIES = ["val_p99", "cal_mix_p99", "recall_at_fpr1", "recall_at_fpr5"]


def threshold_at_fpr(benign_scores: np.ndarray, target_fpr: float) -> float:
    """Umbral tie-aware que garantiza FPR realizado <= target_fpr."""
    s = np.sort(np.asarray(benign_scores, dtype=float))[::-1]
    n = len(s)
    max_fp = int(np.floor(target_fpr * n))
    if max_fp >= n:
        return -np.inf
    if max_fp == 0:
        return float(np.nextafter(s[0], np.inf))
    return float(np.nextafter(s[max_fp], np.inf))


def bootstrap_recall(clients: np.ndarray, detected: np.ndarray, seed: int = 123,
                     n_boot: int = 1000) -> tuple[float, float]:
    uniq = np.unique(clients)
    by = {c: (clients == c) for c in uniq}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        sample = rng.choice(uniq, size=len(uniq), replace=True)
        mask = np.zeros(len(clients), dtype=bool)
        # ponderacion por cliente: incluir sus ventanas tantas veces como salga
        counts = {c: 0 for c in uniq}
        for c in sample:
            counts[c] += 1
        w = np.array([counts[c] for c in clients], dtype=float)
        vals.append(float(np.sum(w * detected) / np.sum(w)))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def evaluate_policy(model: str, seed: int, policy: str, thr: float,
                    S: dict[str, np.ndarray], att: pd.DataFrame) -> dict:
    row = {"model": model, "seed": seed, "threshold_policy": policy,
           "threshold": float(thr)}
    for b in EVAL_BLOCKS:
        s = S[b]
        row[f"fpr_{b}"] = float((s >= thr).mean())
        row[f"n_{b}"] = int(len(s))
    y = (att["label"].to_numpy() == 1)
    sa = S["attack_test"]
    detected = (sa >= thr)
    row["n_attack_windows"] = int(y.sum())
    row["n_benign_mixed"] = int((~y).sum())
    row["recall_attack"] = float(detected[y].mean()) if y.sum() else float("nan")
    if y.sum():
        lo, hi = bootstrap_recall(
            att.loc[y, "client_id"].to_numpy(), detected[y], seed=123, n_boot=1000)
        row["recall_ci95_lo"] = lo
        row["recall_ci95_hi"] = hi
    else:
        row["recall_ci95_lo"] = float("nan")
        row["recall_ci95_hi"] = float("nan")
    row["fpr_mixed_benign"] = (float(detected[~y].mean())
                               if (~y).sum() else float("nan"))
    for f in FAMILIES:
        m = y & (att["attack_family"].to_numpy() == f)
        row[f"n_{f}"] = int(m.sum())
        row[f"recall_{f}"] = float(detected[m].mean()) if m.sum() else float("nan")
    for v in VARIANTS:
        m = y & (att["mimetismo"].to_numpy() == v)
        row[f"n_variant_{v}"] = int(m.sum())
        row[f"recall_variant_{v}"] = float(detected[m].mean()) if m.sum() else float("nan")
    for st in STRATA:
        m = y & (att["stratum"].to_numpy().astype(str) == st)
        row[f"n_stratum_{st}"] = int(m.sum())
        row[f"recall_stratum_{st}"] = float(detected[m].mean()) if m.sum() else float("nan")
    return row


def run(capture: Path = CAPTURE, attack_csv: Path = ATTACKS,
        out_dir: Path = DEFAULT_OUT, seeds: list[int] | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = list(SEEDS if seeds is None else seeds)
    parts = load_partitions(capture)
    att = pd.read_csv(attack_csv)
    if int((att["label"] == 1).sum()) != 700:
        raise ValueError("se esperaban 700 ventanas de ataque en attack_test")
    parts["attack_test"] = att

    rows: list[dict] = []
    # AE12 y AE11
    for fs_name, features in FEATURE_SETS.items():
        X = {k: parts[k][features].to_numpy(dtype=float)
             for k in [*parts]}
        mean, std = _scaler_fit(X["train"])
        std = np.where(std < 1e-8, 1.0, std)
        Z = {k: (v - mean) / std for k, v in X.items()}
        for seed in seeds:
            print(f"entrenando {fs_name} seed={seed} ...", flush=True)
            model = train_ae(Z["train"], Z["val"], seed)
            S = {k: ae_score(model, Z[k]) for k in Z}
            thresholds = {
                "val_p99": float(np.percentile(S["val"], 99)),
                "cal_mix_p99": float(np.percentile(
                    np.r_[S["cal_near"], S["cal_shift"]], 99)),
                "recall_at_fpr1": threshold_at_fpr(S["test"], 0.01),
                "recall_at_fpr5": threshold_at_fpr(S["test"], 0.05),
            }
            for pol in POLICIES:
                rows.append(evaluate_policy(fs_name, seed, pol, thresholds[pol],
                                            S, att))

    # Reglas simples (sin entrenamiento)
    Xall = {k: parts[k][list(FEATURE_NAMES)].to_numpy(dtype=float) for k in parts}
    mean_all, std_all = _scaler_fit(Xall["train"])
    std_all = np.where(std_all < 1e-8, 1.0, std_all)
    rule_scores = {k: max_abs_z(v, mean_all, std_all) for k, v in Xall.items()}
    pidx = list(FEATURE_NAMES).index("payload_len_mean")
    mu_p, sd_p = float(mean_all[pidx]), float(std_all[pidx])
    oracle_scores = {k: abs_z_feature(v[:, pidx], mu_p, sd_p)
                     for k, v in Xall.items()}
    for name, S in [("max_abs_z_12", rule_scores),
                    ("oracle_abs_z_payload_mean", oracle_scores)]:
        thresholds = {
            "val_p99": float(np.percentile(S["val"], 99)),
            "cal_mix_p99": float(np.percentile(
                np.r_[S["cal_near"], S["cal_shift"]], 99)),
            "recall_at_fpr1": threshold_at_fpr(S["test"], 0.01),
            "recall_at_fpr5": threshold_at_fpr(S["test"], 0.05),
        }
        for pol in POLICIES:
            rows.append(evaluate_policy(name, 42, pol, thresholds[pol], S, att))

    metrics = pd.DataFrame(rows)
    metrics.to_csv(out_dir / "attack_eval_metrics.csv", index=False)

    num_cols = [c for c in metrics.columns if c.startswith(("fpr_", "recall_"))]
    agg = metrics.groupby(["model", "threshold_policy"]).agg(
        **{f"{c}_mean": (c, "mean") for c in num_cols},
        **{f"{c}_std": (c, "std") for c in num_cols},
        n_seeds=("seed", "nunique"),
    ).reset_index()
    agg.to_csv(out_dir / "attack_eval_summary.csv", index=False)

    key = metrics[metrics["threshold_policy"].isin(POLICIES)]
    summary = {
        "plan": "fase1_real_attack_eval",
        "capture": str(capture),
        "attack_test_csv": str(attack_csv),
        "seeds": seeds,
        "attack_test_counts": {
            "total_windows": int(len(att)),
            "attack_windows": int((att["label"] == 1).sum()),
            "benign_windows": int((att["label"] == 0).sum()),
            "by_family": {f: int(((att["label"] == 1) &
                                  (att["attack_family"] == f)).sum())
                          for f in FAMILIES},
            "by_variant": {v: int(((att["label"] == 1) &
                                   (att["mimetismo"] == v)).sum())
                           for v in VARIANTS},
            "by_stratum": {s: int(((att["label"] == 1) &
                                   (att["stratum"].astype(str) == s)).sum())
                           for s in STRATA},
        },
        "summary_rows": agg.to_dict(orient="records"),
        "notes": [
            "FPR en test/ood_near/ood_shift son bloques benignos reales separados.",
            "recall se mide en 700 ventanas de ataque de attack_test (captura mixta concurrente).",
            "recall_at_fpr1/5 usan umbral tie-aware sobre benignos de test; no son umbral de despliegue.",
            "IC95 de recall por bootstrap de clientes/episodios (1000 remuestreos, semilla 123).",
            "val_p99 y cal_mix_p99 son umbrales de despliegue calibrados sin test.",
            "Estratos 11-25 y 26-49 quedan vacios (0 ventanas) en esta captura; se reporta el vacio.",
        ],
    }
    (out_dir / "attack_eval_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    s = run()
    print(json.dumps({
        "attack_test_counts": s["attack_test_counts"],
        "summary": s["summary_rows"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
