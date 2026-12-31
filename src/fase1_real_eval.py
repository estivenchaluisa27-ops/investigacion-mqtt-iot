"""Fase 1 - evaluacion sobre dataset real benigno (testbed 1884).

Entrena AE-MQTT 12 features y AE-MQTT sin payload_len_mean SOLO con train
benigno real y mide FPR realizado en test, ood_near y ood_shift reales con
umbrales de val/cal. Incluye la regla simple max|z| sobre las 12 features y
la regla oraculo |z| sobre payload_len_mean.

LIMITACION EXPLICITA: el dataset real capturado hasta ahora solo contiene
bloques benignos (label=0). No hay particion de ataques real, por lo que NO
se calcula recall ni AUC de ataque; el script lo declara en la salida.

Uso:
    .venv\\Scripts\\python.exe -m src.fase1_real_eval
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd

from .baseline import SEEDS, _scaler_fit, train_ae
from .features import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "out" / "fase1_real_capture"
DEFAULT_OUT = ROOT / "out" / "fase1_real_eval"
MODELS = ROOT / "models" / "fase1_real"

FEATURE_SETS = {
    "ae12": list(FEATURE_NAMES),
    "ae11_nopayload": [f for f in FEATURE_NAMES if f != "payload_len_mean"],
}
EVAL_BLOCKS = ["test", "ood_near", "ood_shift"]
CAL_BLOCKS = ["val", "cal_near", "cal_shift"]
POLICIES = [
    ("val_p95", "val", 95.0),
    ("val_p99", "val", 99.0),
    ("cal_near_p99", "cal_near", 99.0),
    ("cal_shift_p99", "cal_shift", 99.0),
    ("cal_mix_p95", "cal_mix", 95.0),
    ("cal_mix_p99", "cal_mix", 99.0),
]


def load_partitions(data_dir: Path) -> dict[str, pd.DataFrame]:
    parts = {}
    for name in ["train", *CAL_BLOCKS, *EVAL_BLOCKS]:
        path = data_dir / name / "windows_stride50.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        df = pd.read_csv(path)
        if "label" not in df.columns or int((df["label"] != 0).sum()) != 0:
            raise ValueError(f"{name}: se esperaban solo ventanas benignas label=0")
        parts[name] = df
    return parts


def ae_score(model, Z):
    return np.mean((Z - model.predict(Z, verbose=0)) ** 2, axis=1)


def max_abs_z(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return np.max(np.abs((X - mean) / std), axis=1)


def abs_z_feature(x: np.ndarray, mean: float, std: float) -> np.ndarray:
    return np.abs((np.asarray(x, dtype=float) - float(mean)) / float(std))


def threshold_from_policy(scores: dict[str, np.ndarray], policy: str, pct: float) -> float:
    if policy == "cal_mix":
        vals = np.r_[scores["cal_near"], scores["cal_shift"]]
    else:
        vals = scores[policy]
    return float(np.percentile(vals, pct))


def fpr_rows(model: str, seed: int, scores_eval: dict[str, np.ndarray],
             scores_cal: dict[str, np.ndarray]) -> list[dict]:
    rows = []
    for policy, source, pct in POLICIES:
        if policy in ("cal_mix_p95", "cal_mix_p99"):
            vals = np.r_[scores_cal["cal_near"], scores_cal["cal_shift"]]
        else:
            vals = scores_cal[source]
        thr = float(np.percentile(vals, pct))
        row = {
            "model": model,
            "seed": seed,
            "threshold_policy": policy,
            "percentile": pct,
            "threshold": thr,
        }
        for block in EVAL_BLOCKS:
            s = scores_eval[block]
            row[f"fpr_{block}"] = float((s >= thr).mean())
            row[f"n_{block}"] = int(len(s))
            row[f"fp_{block}"] = int((s >= thr).sum())
        rows.append(row)
    return rows


def run(data_dir: Path = DEFAULT_DATA, out_dir: Path = DEFAULT_OUT,
        seeds: list[int] | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    seeds = list(SEEDS if seeds is None else seeds)
    parts = load_partitions(data_dir)
    counts = {k: {"windows": int(len(v)), "clients": int(v["client_id"].nunique())}
              for k, v in parts.items()}

    rows: list[dict] = []
    score_stats: list[dict] = []
    for fs_name, features in FEATURE_SETS.items():
        X = {k: parts[k][features].to_numpy(dtype=float) for k in parts}
        mean, std = _scaler_fit(X["train"])
        std = np.where(std < 1e-8, 1.0, std)
        Z = {k: (v - mean) / std for k, v in X.items()}
        for seed in seeds:
            print(f"entrenando {fs_name} seed={seed} ...", flush=True)
            save_path = None
            if seed == seeds[0]:
                save_path = MODELS / f"AE_MQTT_{fs_name}_seed{seed}.keras"
            model = train_ae(Z["train"], Z["val"], seed, save_path=save_path)
            if seed == seeds[0]:
                (MODELS / f"AE_MQTT_{fs_name}_scaler.json").write_text(json.dumps({
                    "features": features,
                    "mean": mean.tolist(),
                    "std": std.tolist(),
                    "train_partition": str(data_dir / "train" / "windows_stride50.csv"),
                    "architecture": f"{len(features)}-32-16-8-16-32-{len(features)} relu/linear",
                }, indent=2), encoding="utf-8")
            S = {k: ae_score(model, Z[k]) for k in Z}
            rows.extend(fpr_rows(fs_name, seed, S, S))
            for block in ["train", "val", "test", "ood_near", "ood_shift",
                          "cal_near", "cal_shift"]:
                score_stats.append({
                    "model": fs_name, "seed": seed, "block": block,
                    "n": int(len(S[block])),
                    "median": float(np.median(S[block])),
                    "p95": float(np.percentile(S[block], 95)),
                    "p99": float(np.percentile(S[block], 99)),
                    "max": float(np.max(S[block])),
                })

    # Regla simple max|z| sobre las 12 features y regla oraculo payload_len_mean.
    Xall = {k: parts[k][list(FEATURE_NAMES)].to_numpy(dtype=float) for k in parts}
    mean_all, std_all = _scaler_fit(Xall["train"])
    std_all = np.where(std_all < 1e-8, 1.0, std_all)
    rule_scores = {k: max_abs_z(v, mean_all, std_all) for k, v in Xall.items()}
    for seed in seeds:  # la regla no entrena; se repite por semilla para el mismo formato
        rows.extend(fpr_rows("max_abs_z_12", seed, rule_scores, rule_scores))
    pidx = list(FEATURE_NAMES).index("payload_len_mean")
    mu_p, sd_p = float(mean_all[pidx]), float(std_all[pidx])
    oracle_scores = {k: abs_z_feature(v[:, pidx], mu_p, sd_p)
                     for k, v in Xall.items()}
    for seed in seeds:
        rows.extend(fpr_rows("oracle_abs_z_payload_mean", seed,
                             oracle_scores, oracle_scores))

    metrics = pd.DataFrame(rows)
    metrics.to_csv(out_dir / "real_eval_metrics.csv", index=False)
    pd.DataFrame(score_stats).to_csv(out_dir / "real_eval_score_quantiles.csv",
                                     index=False)
    agg = metrics.groupby(["model", "threshold_policy"]).agg(
        fpr_test_mean=("fpr_test", "mean"),
        fpr_test_std=("fpr_test", "std"),
        fp_test_mean=("fp_test", "mean"),
        fpr_ood_near_mean=("fpr_ood_near", "mean"),
        fpr_ood_near_std=("fpr_ood_near", "std"),
        fp_ood_near_mean=("fp_ood_near", "mean"),
        fpr_ood_shift_mean=("fpr_ood_shift", "mean"),
        fpr_ood_shift_std=("fpr_ood_shift", "std"),
        fp_ood_shift_mean=("fp_ood_shift", "mean"),
        threshold_mean=("threshold", "mean"),
        n_seeds=("seed", "count"),
    ).reset_index()
    agg.to_csv(out_dir / "real_eval_summary.csv", index=False)

    p99 = agg[agg["threshold_policy"] == "cal_mix_p99"].set_index("model")
    summary = {
        "plan": "fase1_real_eval_benign_only",
        "data_dir": str(data_dir),
        "seeds": seeds,
        "partition_counts": counts,
        "evaluation_blocks": EVAL_BLOCKS,
        "threshold_policies": [p[0] for p in POLICIES],
        "attack_recall_available": False,
        "limitation": (
            "Las particiones reales capturadas son solo benignas (label=0). "
            "No existe aun bloque real de ataques; no se reportan recall ni "
            "AUC de ataque. Cualquier recall previo es de simulacion de desarrollo."
        ),
        "cal_mix_p99": {
            m: {
                "fpr_test_mean": float(r["fpr_test_mean"]),
                "fpr_ood_near_mean": float(r["fpr_ood_near_mean"]),
                "fpr_ood_shift_mean": float(r["fpr_ood_shift_mean"]),
                "fpr_ood_near_ok_le_2pct": bool(r["fpr_ood_near_mean"] <= 0.02),
                "fpr_ood_shift_ok_le_2pct": bool(r["fpr_ood_shift_mean"] <= 0.02),
                "e2_fpr_gate_ok": bool(r["fpr_ood_near_mean"] <= 0.02 and
                                       r["fpr_ood_shift_mean"] <= 0.02),
            }
            for m, r in p99.iterrows()
        },
        "e2_gate_scope": (
            "Solo cubre FPR benigno OOD del gate E2; placebo y recall de ataque "
            "requieren bloques reales aun no capturados."
        ),
    }
    (out_dir / "real_eval_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    print(json.dumps(run(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
