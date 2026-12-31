"""Diagnostico de desarrollo de vae_elbo (Enmienda 23, exploratorio).

Lee los modelos v3 congelados y el bloque `attack_val4`, ya quemado como
evaluacion confirmatoria. Aqui se usa SOLO como desarrollo para localizar
por que `vae_elbo` detecta L1_sub y falla en L2. No entrena, no recalibra y
no produce una afirmacion confirmatoria: cualquier mejora elegida con este
analisis debe evaluarse en una captura nueva.

Salidas:
- component_summary.csv: MSE, KL y ELBO por semilla/grupo, con AUC vs benigno.
- latent_kl.csv: KL por dimension latente (diagnostico de colapso).
- feature_error.csv: error de reconstruccion por feature estandarizada.
- per_client_detection.csv: deteccion por cliente/semilla con tau congelado.
- score_by_stratum.csv: score y deteccion por estrato de ataque.
- diagnosis_summary.json: metadatos y lectura automatica de hallazgos.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd

from .features import FEATURE_NAMES
from .fase1_v2_capture import DEFAULT_OUT
from .fase1_v3_data import read_block_windows
from .fase1_v3_models import SEEDS
from .fase1_v3_eval import (
    load_models,
    load_primary_thresholds,
    load_scalers,
)
from .fase1_v3_train import VAE_BETA, apply_scaler, vae_scores

ROOT = Path(__file__).resolve().parents[1]
TRAIN_OUT = ROOT / "out" / "fase1_v3_train"
OUT = ROOT / "out" / "fase1_v3_diagnose"
ATTACK_DIR = ROOT / "out" / "fase1_v3_attack_val4" / "final_test"
PRIMARY_METHOD = "vae_elbo"
SUBSETS = ("benign", "compromise_L2", "compromise_L1_sub", "attack_all")


def rank_auc(scores: np.ndarray, positive: np.ndarray) -> float:
    """AUC por Mann-Whitney con empates (average ranks), sin sklearn."""
    scores = np.asarray(scores, dtype=float)
    positive = np.asarray(positive, dtype=bool)
    n_pos = int(positive.sum())
    n_neg = int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(scores).rank(method="average").to_numpy(float)
    rank_sum = float(ranks[positive].sum())
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def vae_components(z: np.ndarray, recon: np.ndarray, mu: np.ndarray,
                   logvar: np.ndarray, beta: float = VAE_BETA
                   ) -> dict[str, np.ndarray]:
    """Devuelve MSE, KL, ELBO y KL por dimension latente."""
    z = np.asarray(z, dtype=float)
    recon = np.asarray(recon, dtype=float)
    mu = np.asarray(mu, dtype=float)
    logvar = np.asarray(logvar, dtype=float)
    elbo, mse = vae_scores(z, recon, mu, logvar, beta=beta)
    kl_dims = -0.5 * (1.0 + logvar - mu ** 2 - np.exp(logvar))
    return {
        "mse": np.asarray(mse, dtype=float),
        "kl": np.asarray(kl_dims.sum(axis=1), dtype=float),
        "elbo": np.asarray(elbo, dtype=float),
        "kl_dims": kl_dims,
    }


def _quantiles(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "q50": float(np.quantile(values, 0.50)),
        "q95": float(np.quantile(values, 0.95)),
        "q99": float(np.quantile(values, 0.99)),
        "max": float(np.max(values)),
    }


def component_summary(scores_by_subset: dict[str, dict[str, np.ndarray]],
                      benign: np.ndarray) -> pd.DataFrame:
    """Resumen por componente/grupo con AUC one-vs-benign."""
    rows = []
    for subset, comps in scores_by_subset.items():
        for name, values in comps.items():
            if name == "kl_dims":
                continue
            pos = np.zeros(len(values), dtype=bool) if subset == "benign" else None
            auc = float("nan")
            if subset != "benign":
                # AUC: score del subconjunto frente a scores benignos.
                combined = np.concatenate([values, benign[name]])
                labels = np.concatenate([
                    np.ones(len(values), dtype=bool),
                    np.zeros(len(benign[name]), dtype=bool),
                ])
                auc = rank_auc(combined, labels)
            row = {"subset": subset, "component": name,
                   "n": int(len(values)), **(_quantiles(values)),
                   "auc_vs_benign": auc}
            rows.append(row)
    return pd.DataFrame(rows)


def latent_kl_table(kl_dims_by_subset: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for subset, dims in kl_dims_by_subset.items():
        dims = np.asarray(dims, dtype=float)
        for dim in range(dims.shape[1]):
            rows.append({
                "subset": subset,
                "latent_dim": dim,
                "mean_kl": float(np.mean(dims[:, dim])),
                "std_kl": float(np.std(dims[:, dim])),
            })
    return pd.DataFrame(rows)


def feature_error_table(z: np.ndarray, recon: np.ndarray,
                        labels_by_subset: dict[str, np.ndarray]) -> pd.DataFrame:
    """Error cuadratico medio por feature estandarizada."""
    sq = (np.asarray(z, dtype=float) - np.asarray(recon, dtype=float)) ** 2
    rows = []
    for subset, mask in labels_by_subset.items():
        err = sq[mask].mean(axis=0)
        zmean = np.asarray(z, dtype=float)[mask].mean(axis=0)
        for idx, feature in enumerate(FEATURE_NAMES):
            rows.append({
                "subset": subset,
                "feature": feature,
                "mean_sq_error": float(err[idx]),
                "mean_z": float(zmean[idx]),
            })
    return pd.DataFrame(rows)


def per_client_detection(df: pd.DataFrame, scores: np.ndarray,
                         threshold: float, seed: int) -> pd.DataFrame:
    tmp = df.copy()
    tmp["score"] = scores
    tmp["detected"] = tmp["score"].to_numpy() >= threshold
    rows = []
    for (client_id, kind), group in tmp.groupby(
            ["client_id", "final_kind"], dropna=False):
        attack = group["label"].to_numpy() == 1
        n_attack = int(attack.sum())
        rows.append({
            "seed": int(seed),
            "client_id": str(client_id),
            "final_kind": str(kind),
            "n_windows": int(len(group)),
            "n_attack_windows": n_attack,
            "detected_windows": int(group["detected"].sum()),
            "detected_attack_windows": int(group.loc[attack, "detected"].sum()),
            "recall": (float(group.loc[attack, "detected"].mean())
                       if n_attack else float("nan")),
            "score_mean": float(group["score"].mean()),
            "score_max": float(group["score"].max()),
            "threshold": float(threshold),
        })
    return pd.DataFrame(rows)


def score_by_stratum(df: pd.DataFrame, scores: np.ndarray,
                     threshold: float, seed: int) -> pd.DataFrame:
    tmp = df.copy()
    tmp["score"] = scores
    tmp["detected"] = tmp["score"] >= threshold
    rows = []
    for (kind, stratum), group in tmp.groupby(
            ["final_kind", "stratum"], dropna=False):
        attack = group["label"].to_numpy() == 1
        rows.append({
            "seed": int(seed),
            "final_kind": str(kind),
            "stratum": str(stratum),
            "n_windows": int(len(group)),
            "n_attack": int(attack.sum()),
            "score_mean": float(group["score"].mean()),
            "score_q95": float(group["score"].quantile(0.95)),
            "detected": int(group["detected"].sum()),
            "recall": (float(group.loc[attack, "detected"].mean())
                       if attack.any() else float("nan")),
        })
    return pd.DataFrame(rows)


def support_audit(data_root: Path,
                  attack_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audita si L2/L1_sub salen del soporte benigno en distinct_topics.

    Si el ataque usa 4 topics y el perfil benigno near nunca supera 3, una
    regla trivial `distinct_topics >= 4` detecta L2/L1_sub sin falsas alarmas
    en near: es un atajo del banco, no una capacidad del detector.
    """
    blocks = ("train", "val", "cal_near", "cal_shift",
              "holdout_near", "holdout_shift", "val2_near", "val2_shift",
              "val3_near", "val3_shift", "val4_near", "val4_shift")
    rows = []
    for block in blocks:
        try:
            df = read_block_windows(block, data_root)
        except FileNotFoundError:
            continue
        values = df["distinct_topics"].to_numpy(float)
        rows.append({
            "block": block,
            "n_windows": int(len(values)),
            "distinct_topics_max": float(np.max(values)),
            "n_ge4": int((values >= 4).sum()),
            "frac_ge4": float((values >= 4).mean()),
        })
    support = pd.DataFrame(rows)

    y = attack_df["label"].to_numpy() == 1
    kind = attack_df["final_kind"].astype(str).to_numpy()
    rule = attack_df["distinct_topics"].to_numpy(float) >= 4.0
    benign = ~y
    rule_metrics = {
        "threshold": "distinct_topics >= 4",
        "val4_attack_benign_false_alarms": int(rule[benign].sum()),
        "val4_attack_benign_windows": int(benign.sum()),
        "recall_L2": float(rule[y & (kind == "compromise_L2")].mean()),
        "recall_L1_sub": float(rule[y & (kind == "compromise_L1_sub")].mean()),
        "attack_windows_dt_ge4_frac_L2": float(
            (attack_df.loc[y & (kind == "compromise_L2"), "distinct_topics"] >= 4).mean()),
        "attack_windows_dt_ge4_frac_L1_sub": float(
            (attack_df.loc[y & (kind == "compromise_L1_sub"), "distinct_topics"] >= 4).mean()),
        "near_benign_max": float(support.loc[
            support["block"].str.endswith("_near"), "distinct_topics_max"].max()),
        "shift_benign_max": float(support.loc[
            support["block"].str.endswith("_shift"), "distinct_topics_max"].max()),
    }
    return support, rule_metrics


def run(out_dir: Path = OUT, train_out: Path = TRAIN_OUT,
        attack_dir: Path = ATTACK_DIR, data_root: Path = DEFAULT_OUT,
        seeds=SEEDS) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    attack_csv = Path(attack_dir) / "windows_stride50.csv"
    df = pd.read_csv(attack_csv)
    required = {"client_id", "label", "final_kind", "stratum", *FEATURE_NAMES}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"faltan columnas en attack_val4: {missing}")

    scalers = load_scalers(train_out)
    models = load_models(train_out, seeds=seeds)
    thresholds = load_primary_thresholds(
        Path(train_out) / "tau_thresholds_per_seed.csv", seeds=seeds)
    raw = scalers["raw12"]
    X12 = df[list(FEATURE_NAMES)].to_numpy(float)
    z = apply_scaler(X12, raw["mean"], raw["std"])

    labels = df["label"].to_numpy() == 1
    kind = df["final_kind"].astype(str).to_numpy()
    masks = {
        "benign": ~labels,
        "compromise_L2": labels & (kind == "compromise_L2"),
        "compromise_L1_sub": labels & (kind == "compromise_L1_sub"),
        "attack_all": labels,
    }

    summary_rows: list[pd.DataFrame] = []
    latent_rows: list[pd.DataFrame] = []
    feature_rows: list[pd.DataFrame] = []
    client_rows: list[pd.DataFrame] = []
    stratum_rows: list[pd.DataFrame] = []
    for seed in seeds:
        recon, mu, logvar = models[int(seed)]["vae"].predict(z, verbose=0)
        comps = vae_components(z, recon, mu, logvar, beta=VAE_BETA)
        by_subset = {name: {k: v[mask] for k, v in comps.items()}
                     for name, mask in masks.items()}
        comp_summary = component_summary(by_subset, by_subset["benign"])
        comp_summary.insert(0, "seed", int(seed))
        summary_rows.append(comp_summary)
        latent = latent_kl_table({name: comps["kl_dims"][mask]
                                  for name, mask in masks.items()})
        latent.insert(0, "seed", int(seed))
        latent_rows.append(latent)
        feature = feature_error_table(z, recon,
                                      {name: masks[name] for name in masks})
        feature.insert(0, "seed", int(seed))
        feature_rows.append(feature)
        thr = float(thresholds[(PRIMARY_METHOD, "near", int(seed))])
        client_rows.append(per_client_detection(
            df, comps["elbo"], thr, int(seed)))
        stratum_rows.append(score_by_stratum(
            df, comps["elbo"], thr, int(seed)))

    component_df = pd.concat(summary_rows, ignore_index=True)
    latent_df = pd.concat(latent_rows, ignore_index=True)
    feature_df = pd.concat(feature_rows, ignore_index=True)
    client_df = pd.concat(client_rows, ignore_index=True)
    stratum_df = pd.concat(stratum_rows, ignore_index=True)

    component_df.to_csv(out_dir / "component_summary.csv", index=False)
    latent_df.to_csv(out_dir / "latent_kl.csv", index=False)
    feature_df.to_csv(out_dir / "feature_error.csv", index=False)
    client_df.to_csv(out_dir / "per_client_detection.csv", index=False)
    stratum_df.to_csv(out_dir / "score_by_stratum.csv", index=False)

    # Lectura automatica: media de 3 semillas por grupo/componente.
    agg = component_df.groupby(["subset", "component"], as_index=False).agg(
        mean=("mean", "mean"), q95=("q95", "mean"),
        auc_vs_benign=("auc_vs_benign", "mean"))
    findings = {
        "elbo_auc_L1_sub": float(agg[(agg["subset"] == "compromise_L1_sub")
                                     & (agg["component"] == "elbo")]["auc_vs_benign"].iloc[0]),
        "elbo_auc_L2": float(agg[(agg["subset"] == "compromise_L2")
                                 & (agg["component"] == "elbo")]["auc_vs_benign"].iloc[0]),
        "mse_auc_L1_sub": float(agg[(agg["subset"] == "compromise_L1_sub")
                                    & (agg["component"] == "mse")]["auc_vs_benign"].iloc[0]),
        "mse_auc_L2": float(agg[(agg["subset"] == "compromise_L2")
                                & (agg["component"] == "mse")]["auc_vs_benign"].iloc[0]),
        "kl_auc_L1_sub": float(agg[(agg["subset"] == "compromise_L1_sub")
                                   & (agg["component"] == "kl")]["auc_vs_benign"].iloc[0]),
        "kl_auc_L2": float(agg[(agg["subset"] == "compromise_L2")
                               & (agg["component"] == "kl")]["auc_vs_benign"].iloc[0]),
    }
    # Top features por error de reconstruccion en cada ataque.
    top_features = {}
    for subset in ("compromise_L2", "compromise_L1_sub"):
        sub = feature_df[feature_df["subset"] == subset].groupby(
            "feature", as_index=False)["mean_sq_error"].mean()
        sub = sub.sort_values("mean_sq_error", ascending=False).head(5)
        top_features[subset] = sub.to_dict(orient="records")

    support, rule_metrics = support_audit(Path(data_root), df)
    support.to_csv(out_dir / "support_audit.csv", index=False)
    (out_dir / "l2_support_audit.json").write_text(
        json.dumps(rule_metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    metadata = {
        "plan": "fase1_v3_diagnose",
        "scope": ("diagnostico exploratorio sobre attack_val4 quemado; "
                  "no confirmatorio, no entrena, no recalibra"),
        "enmienda": 23,
        "attack_csv": str(attack_csv),
        "n_windows": int(len(df)),
        "n_attack": int(labels.sum()),
        "n_benign": int((~labels).sum()),
        "seeds": [int(s) for s in seeds],
        "vae_beta": float(VAE_BETA),
        "threshold_profile": "near",
        "threshold_target_fa_per_hour": 1.0,
        "component_means": agg.to_dict(orient="records"),
        "findings": findings,
        "top_features": top_features,
        "l2_support_audit": rule_metrics,
    }
    (out_dir / "diagnosis_summary.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[v3-diag] escrito en {out_dir}", flush=True)
    return metadata


def main() -> None:
    ap = argparse.ArgumentParser(description="Diagnostico v3 vae_elbo")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--train-out", type=Path, default=TRAIN_OUT)
    ap.add_argument("--attack-dir", type=Path, default=ATTACK_DIR)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    run(out_dir=args.out_dir, train_out=args.train_out,
        attack_dir=args.attack_dir, data_root=args.data_root)


if __name__ == "__main__":
    main()
