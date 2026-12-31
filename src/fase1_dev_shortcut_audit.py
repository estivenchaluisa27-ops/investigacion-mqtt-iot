"""Auditoria de desarrollo: atajo de subscribe y comparacion pareada AE11 vs max|z|.

Se ejecuta SOLO sobre development (`attack_test` actual) y las particiones
benignas reales existentes. No es evaluacion final.

Calcula:
1. Recall@FPR1 global y sin familia subscribe (solo flood+compromised) para
   AE12, AE11 y max|z|, por semilla y media.
2. Regla simple `subscribe_rate > 0`: recall por familia/estrato y FPR en
   bloques benignos (donde la captura actual no tiene SUBSCRIBE benignos).
3. Bootstrap pareado por cliente/episodio del delta
   AE11 - max|z| global (flood+compromised) y en variante L2.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd

from .baseline import _scaler_fit, train_ae
from .fase1_real_attack_eval import (ATTACKS, CAPTURE, FEATURE_SETS,
                                     bootstrap_recall, threshold_at_fpr)
from .fase1_real_eval import (EVAL_BLOCKS, load_partitions, max_abs_z)
from .features import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "fase1_dev_shortcut_audit"
SEEDS = [42, 43, 44]


def score_sets(parts: dict[str, pd.DataFrame], seeds=SEEDS):
    out = {}
    for fs_name, features in FEATURE_SETS.items():
        X = {k: parts[k][features].to_numpy(dtype=float) for k in parts}
        mean, std = _scaler_fit(X["train"])
        std = np.where(std < 1e-8, 1.0, std)
        Z = {k: (v - mean) / std for k, v in X.items()}
        for seed in seeds:
            model = train_ae(Z["train"], Z["val"], seed)
            out[(fs_name, seed)] = {
                k: np.mean((Z[k] - model.predict(Z[k], verbose=0)) ** 2, axis=1)
                for k in Z
            }
    Xall = {k: parts[k][list(FEATURE_NAMES)].to_numpy(dtype=float) for k in parts}
    mean_all, std_all = _scaler_fit(Xall["train"])
    std_all = np.where(std_all < 1e-8, 1.0, std_all)
    for seed in seeds:
        out[("max_abs_z_12", seed)] = {
            k: max_abs_z(v, mean_all, std_all) for k, v in Xall.items()
        }
    return out


def paired_bootstrap(clients: np.ndarray, det_a: np.ndarray, det_b: np.ndarray,
                     seed: int = 123, n_boot: int = 2000):
    """IC95 del delta (a-b) remuestreando clientes/episodios en parejas."""
    uniq = np.unique(clients)
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        sample = rng.choice(uniq, size=len(uniq), replace=True)
        counts = {c: 0 for c in uniq}
        for c in sample:
            counts[c] += 1
        w = np.array([counts[c] for c in clients], dtype=float)
        vals[b] = (np.sum(w * (det_a - det_b)) / np.sum(w))
    return {
        "mean_delta": float(np.mean(det_a - det_b)),
        "ci95_lo": float(np.percentile(vals, 2.5)),
        "ci95_hi": float(np.percentile(vals, 97.5)),
    }


def run(out_dir: Path = OUT) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = load_partitions(CAPTURE)
    att = pd.read_csv(ATTACKS)
    parts["attack_test"] = att
    y = att["label"].to_numpy() == 1
    fam = att["attack_family"].to_numpy()
    var = att["mimetismo"].to_numpy()
    clients = att.loc[y, "client_id"].to_numpy()

    scores = score_sets(parts)
    rows = []
    preds: dict[tuple[str, int], np.ndarray] = {}
    for (model, seed), S in scores.items():
        thr = threshold_at_fpr(S["test"], 0.01)
        det = S["attack_test"] >= thr
        preds[(model, seed)] = det
        r = {
            "model": model, "seed": seed, "threshold": float(thr),
            "fpr_test": float((S["test"] >= thr).mean()),
            "recall_all": float(det[y].mean()),
            "recall_no_subscribe": float(det[y & (fam != "subscribe")].mean()),
            "recall_flood": float(det[y & (fam == "flood")].mean()),
            "recall_compromised": float(det[y & (fam == "compromised")].mean()),
            "recall_subscribe": float(det[y & (fam == "subscribe")].mean()),
            "recall_L2": float(det[y & (var == "L2")].mean()),
            "n_no_subscribe": int((y & (fam != "subscribe")).sum()),
            "n_L2": int((y & (var == "L2")).sum()),
        }
        rows.append(r)
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(out_dir / "shortcut_per_seed.csv", index=False)
    agg_cols = ["fpr_test", "recall_all", "recall_no_subscribe", "recall_flood",
                "recall_compromised", "recall_subscribe", "recall_L2"]
    agg = per_seed.groupby("model")[agg_cols].agg(["mean", "std"]).reset_index()
    agg.columns = ["_".join([c for c in col if c]) for col in agg.columns]
    agg.to_csv(out_dir / "shortcut_summary.csv", index=False)

    # Regla subscribe_rate > 0 (solo funciona si benigno no se suscribe)
    sr = att["subscribe_rate"].to_numpy(dtype=float)
    rule = {
        "rule": "subscribe_rate > 0",
        "recall_subscribe_family": float((sr[y & (fam == "subscribe")] > 0).mean()),
        "recall_flood_family": float((sr[y & (fam == "flood")] > 0).mean()),
        "recall_compromised_family": float((sr[y & (fam == "compromised")] > 0).mean()),
        "fpr_benign_mixed": float((sr[~y] > 0).mean()),
        "fpr_test_benign": float((parts["test"]["subscribe_rate"].to_numpy() > 0).mean()),
        "fpr_ood_near_benign": float((parts["ood_near"]["subscribe_rate"].to_numpy() > 0).mean()),
        "fpr_ood_shift_benign": float((parts["ood_shift"]["subscribe_rate"].to_numpy() > 0).mean()),
        "n_subscribe_attack_windows": int((y & (fam == "subscribe")).sum()),
        "n_benign_windows_test": int(len(parts["test"])),
    }
    (out_dir / "subscribe_rule.json").write_text(
        json.dumps(rule, indent=2, ensure_ascii=False), encoding="utf-8")

    # Bootstrap pareado AE11 vs max|z| en flood+compromised y L2
    paired_rows = []
    masks = {
        "flood+compromised": y & (fam != "subscribe"),
        "L2": y & (var == "L2"),
        "all": y,
    }
    for name, mask in masks.items():
        cls = att.loc[mask, "client_id"].to_numpy()
        for seed in SEEDS:
            a = preds[("ae11_nopayload", seed)][mask]
            b = preds[("max_abs_z_12", seed)][mask]
            c = preds[("ae12", seed)][mask]
            d_ab = paired_bootstrap(cls, a.astype(float), b.astype(float))
            d_ac = paired_bootstrap(cls, a.astype(float), c.astype(float))
            paired_rows.append({
                "subset": name, "seed": seed, "n_windows": int(mask.sum()),
                "recall_ae11": float(a.mean()), "recall_max_z": float(b.mean()),
                "recall_ae12": float(c.mean()),
                **{f"ae11_minus_maxz_{k}": v for k, v in d_ab.items()},
                **{f"ae11_minus_ae12_{k}": v for k, v in d_ac.items()},
            })
    # Delta con deteccion promediada sobre las 3 semillas (pareado por ventana)
    for name, mask in masks.items():
        cls = att.loc[mask, "client_id"].to_numpy()
        a_avg = np.mean([preds[("ae11_nopayload", s)][mask].astype(float)
                         for s in SEEDS], axis=0)
        b_avg = np.mean([preds[("max_abs_z_12", s)][mask].astype(float)
                         for s in SEEDS], axis=0)
        c_avg = np.mean([preds[("ae12", s)][mask].astype(float)
                         for s in SEEDS], axis=0)
        d_ab = paired_bootstrap(cls, a_avg, b_avg)
        d_ac = paired_bootstrap(cls, a_avg, c_avg)
        paired_rows.append({
            "subset": name, "seed": "avg3", "n_windows": int(mask.sum()),
            "recall_ae11": float(a_avg.mean()), "recall_max_z": float(b_avg.mean()),
            "recall_ae12": float(c_avg.mean()),
            **{f"ae11_minus_maxz_{k}": v for k, v in d_ab.items()},
            **{f"ae11_minus_ae12_{k}": v for k, v in d_ac.items()},
        })
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(out_dir / "paired_delta.csv", index=False)
    paired_agg = paired[paired["seed"].astype(str) != "avg3"].groupby("subset").agg(
        mean_delta_ae11_maxz=("ae11_minus_maxz_mean_delta", "mean"),
        min_delta_ae11_maxz=("ae11_minus_maxz_mean_delta", "min"),
        max_delta_ae11_maxz=("ae11_minus_maxz_mean_delta", "max"),
        mean_delta_ae11_ae12=("ae11_minus_ae12_mean_delta", "mean"),
        n_seeds=("seed", "count"),
    ).reset_index()
    paired_agg.to_csv(out_dir / "paired_delta_summary.csv", index=False)
    paired_avg = paired[paired["seed"].astype(str) == "avg3"].copy()
    paired_avg.to_csv(out_dir / "paired_delta_avg3.csv", index=False)
    paired_agg.to_csv(out_dir / "paired_delta_summary.csv", index=False)

    summary = {
        "plan": "fase1_dev_shortcut_audit",
        "scope": "DESARROLLO (attack_test actual); no es evaluacion final",
        "per_model_mean": per_seed.groupby("model")[agg_cols].mean().reset_index().to_dict(orient="records"),
        "subscribe_rule": rule,
        "paired_delta_summary": paired_agg.to_dict(orient="records"),
        "paired_delta_per_seed": paired_rows,
        "n_attack_windows": int(y.sum()),
        "n_subscribe_windows": int((y & (fam == "subscribe")).sum()),
        "n_no_subscribe_windows": int((y & (fam != "subscribe")).sum()),
        "n_L2_windows": int((y & (var == "L2")).sum()),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    s = run()
    print(json.dumps({
        "per_model_mean": s["per_model_mean"],
        "subscribe_rule": s["subscribe_rule"],
        "paired_delta_summary": s["paired_delta_summary"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
