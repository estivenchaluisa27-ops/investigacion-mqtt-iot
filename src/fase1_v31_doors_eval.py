"""Cierre de Puertas 1 y 2 de Fase 1 (Enmienda 30, preregistrada).

Evalua una sola vez el bloque reservado `final_test` v2 con:
- candidato congelado `vae_elbo_b03` (tau near congelado);
- `max_abs_z_12` (tau near congelado);
- comparadores nuevos: PCA, Mahalanobis y reglas simples/features.

Los comparadores nuevos se ajustan SOLO con train benigno y se calibran SOLO
con los pools benignos fijos de Enmienda 20 (cluster bootstrap, 1 FA/h).
No se reentrena, no se recalibra con `final_test` y no se reajusta el
candidato. La decision sigue el texto de Enmienda 30 en
`docs/FASE1_PROTOCOLO.md`.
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
from sklearn.decomposition import PCA

from .features import FEATURE_NAMES
from .fase1_dev_shortcut_audit import paired_bootstrap
from .fase1_real_eval import max_abs_z
from .fase1_tau_protocol import (
    count_fa,
    exposure_hours,
    threshold_cluster_bootstrap,
)
from .fase1_v2_capture import DEFAULT_OUT
from .fase1_v3_data import CAL_BLOCKS, read_block_windows
from .fase1_v3_eval import load_models, load_scalers
from .fase1_v3_models import SEEDS
from .fase1_v3_train import VAE_BETA, apply_scaler, vae_scores
from .fase1_v31_eval import (
    load_freeze_thresholds,
    load_maxz_thresholds,
)

ROOT = Path(__file__).resolve().parents[1]
TRAIN_OUT = ROOT / "out" / "fase1_v3_train"
FREEZE_OUT = ROOT / "out" / "fase1_v31_freeze"
FINAL_DIR = ROOT / "out" / "fase1_v2_final_test" / "final_test"
OUT = ROOT / "out" / "fase1_v31_doors_eval"

TARGET = 1.0
N_BOOT_CAL = 400
N_BOOT = 2000
SIMPLE_METHODS = (
    "subscribe_rate",
    "subscribe_presence",
    "distinct_topics",
    "topic_entropy",
    "abs_z_payload_len_mean",
    "abs_z_payload_len_std",
)
UNSUPERVISED_METHODS = ("max_abs_z_12", "pca_recon", "mahalanobis_12")
COMPARATORS = UNSUPERVISED_METHODS + SIMPLE_METHODS
METHODS = ("vae_elbo_b03",) + COMPARATORS


def _features(df: pd.DataFrame) -> np.ndarray:
    return df[list(FEATURE_NAMES)].to_numpy(float)


def _scaled(df: pd.DataFrame, raw: dict[str, Any]) -> np.ndarray:
    return apply_scaler(_features(df), raw["mean"], raw["std"])


def load_pool(profile: str, data_root: Path = DEFAULT_OUT) -> pd.DataFrame:
    frames = []
    for block in CAL_BLOCKS[profile]:
        df = read_block_windows(block, data_root).copy()
        df["block"] = block
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def candidate_score(model, scalers: dict[str, Any], df: pd.DataFrame) -> np.ndarray:
    raw = scalers["raw12"]
    z = _scaled(df, raw)
    recon, mu, logvar = model.predict(z, verbose=0)
    _, mse = vae_scores(z, recon, mu, logvar, beta=VAE_BETA)
    kl = -0.5 * np.sum(1.0 + logvar - mu ** 2 - np.exp(logvar), axis=1)
    return np.asarray(mse + 0.3 * kl, dtype=float)


def fit_pca(train_df: pd.DataFrame, scalers: dict[str, Any]) -> PCA:
    z = _scaled(train_df, scalers["raw12"])
    return PCA(n_components=0.95, svd_solver="full").fit(z)


def pca_scores(pca: PCA, df: pd.DataFrame, scalers: dict[str, Any]) -> np.ndarray:
    z = _scaled(df, scalers["raw12"])
    recon = pca.inverse_transform(pca.transform(z))
    return np.mean((z - recon) ** 2, axis=1)


def fit_mahalanobis(train_df: pd.DataFrame,
                    scalers: dict[str, Any]) -> np.ndarray:
    z = _scaled(train_df, scalers["raw12"])
    cov = np.cov(z, rowvar=False)
    cov = cov + 1e-3 * np.eye(cov.shape[0])
    return np.linalg.pinv(cov)


def mahalanobis_scores(inv_cov: np.ndarray, df: pd.DataFrame,
                       scalers: dict[str, Any]) -> np.ndarray:
    z = _scaled(df, scalers["raw12"])
    return np.einsum("ij,jk,ik->i", z, inv_cov, z)


def simple_scores(df: pd.DataFrame, raw: dict[str, Any]) -> dict[str, np.ndarray]:
    x = _features(df)
    idx = {name: list(FEATURE_NAMES).index(name) for name in FEATURE_NAMES}
    mean = np.asarray(raw["mean"], dtype=float)
    std = np.asarray(raw["std"], dtype=float)
    return {
        "subscribe_rate": x[:, idx["subscribe_rate"]],
        "subscribe_presence": (x[:, idx["subscribe_rate"]] > 0).astype(float),
        "distinct_topics": x[:, idx["distinct_topics"]],
        "topic_entropy": x[:, idx["topic_entropy"]],
        "abs_z_payload_len_mean": np.abs((x[:, idx["payload_len_mean"]] - mean[idx["payload_len_mean"]])
                                         / std[idx["payload_len_mean"]]),
        "abs_z_payload_len_std": np.abs((x[:, idx["payload_len_std"]] - mean[idx["payload_len_std"]])
                                        / std[idx["payload_len_std"]]),
    }


def calibrate_new_comparators(pool: pd.DataFrame, train_df: pd.DataFrame,
                              scalers: dict[str, Any], raw: dict[str, Any],
                              pca: PCA, inv_cov: np.ndarray,
                              profile: str, seed: int = 0) -> dict[str, float]:
    """Calibra PCA, Mahalanobis y reglas simples con el pool benigno fijo."""
    scores: dict[str, np.ndarray] = {
        "pca_recon": pca_scores(pca, pool, scalers),
        "mahalanobis_12": mahalanobis_scores(inv_cov, pool, scalers),
        **simple_scores(pool, raw),
    }
    out: dict[str, float] = {}
    for method, s in scores.items():
        out[method] = float(threshold_cluster_bootstrap(
            pool, s, TARGET, alpha=0.95, n_boot=N_BOOT_CAL, seed=seed))
    return out


def decide_doors(paired: pd.DataFrame, fa_control_ok: bool) -> dict[str, Any]:
    """Aplica la regla de decision preregistrada de Enmienda 30.

    `paired` contiene filas agregadas (seed=-1) por contraste
    `vae_elbo_b03-<comparador>` y subset `global`.
    """
    g = paired[(paired["subset"] == "global") & (paired["seed"] == -1)].copy()
    simple = g[g["contrast"].isin([f"vae_elbo_b03-{m}" for m in SIMPLE_METHODS])]
    door1_triggered = any(
        (float(r.mean_delta) <= 0.0) or (float(r.ci95_lo) <= 0.0)
        for r in simple.itertuples(index=False)
    ) if len(simple) else True
    all_positive = bool(
        fa_control_ok
        and len(g) == len(COMPARATORS)
        and all(float(r.mean_delta) >= 0.05 and float(r.ci95_lo) > 0.0
                for r in g.itertuples(index=False))
    )
    if all_positive and not door1_triggered:
        verdict = "puertas_cerradas_positivo"
    else:
        verdict = "puertas_cerradas_negativo_sin_superioridad"
    best = None
    if len(g):
        row = g.loc[g["recall_b"].astype(float).idxmax()]
        best = {"comparator": str(row["contrast"]).replace("vae_elbo_b03-", ""),
                "recall_b": float(row["recall_b"])}
    return {
        "fa_control_ok": bool(fa_control_ok),
        "door1_triggered": bool(door1_triggered),
        "door2_positive_superiority": bool(all_positive),
        "verdict": verdict,
        "best_comparator_by_recall": best,
    }


def run(out_dir: Path = OUT, train_out: Path = TRAIN_OUT,
        freeze_out: Path = FREEZE_OUT, data_root: Path = DEFAULT_OUT,
        final_dir: Path = FINAL_DIR, seeds=SEEDS) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scalers = load_scalers(train_out)
    raw = scalers["raw12"]
    models = load_models(train_out, seeds=seeds)
    train_df = read_block_windows("train", data_root)

    thr_vae = load_freeze_thresholds(
        freeze_out / "tau_selected_per_seed.csv", seeds=seeds)
    thr_maxz = load_maxz_thresholds(
        train_out / "tau_thresholds_per_seed.csv", seeds=seeds)

    pca = fit_pca(train_df, scalers)
    inv_cov = fit_mahalanobis(train_df, scalers)
    pools = {p: load_pool(p, data_root) for p in ("near", "shift")}
    new_thr = {
        profile: calibrate_new_comparators(
            pools[profile], train_df, scalers, raw, pca, inv_cov,
            profile, seed=0)
        for profile in ("near", "shift")
    }

    thresholds: dict[tuple[str, str, int], float] = {}
    thr_rows: list[dict[str, Any]] = []
    for profile in ("near", "shift"):
        pool = pools[profile]
        pool_hours = float(exposure_hours(pool))
        for seed in seeds:
            thresholds[("vae_elbo_b03", profile, int(seed))] = float(
                thr_vae[("vae_elbo_b03", profile, int(seed))])
            thresholds[("max_abs_z_12", profile, int(seed))] = float(
                thr_maxz[("max_abs_z_12", profile, int(seed))])
            for method, thr in new_thr[profile].items():
                thresholds[(method, profile, int(seed))] = float(thr)
        for method in METHODS:
            # Para los nuevos el umbral no depende de la semilla; se replica.
            for seed in seeds:
                thr = thresholds[(method, profile, int(seed))]
                # FA en calibracion para metodos nuevos; para congelados se
                # deja NaN para no recalibrar.
                if method in ("vae_elbo_b03", "max_abs_z_12"):
                    cal_fa = np.nan
                else:
                    scores = {
                        "pca_recon": pca_scores(pca, pool, scalers),
                        "mahalanobis_12": mahalanobis_scores(inv_cov, pool, scalers),
                        **simple_scores(pool, raw),
                    }[method]
                    cal_fa = count_fa(scores, thr)
                thr_rows.append({
                    "method": method, "profile": profile, "seed": int(seed),
                    "threshold": float(thr), "cal_windows": int(len(pool)),
                    "cal_hours": pool_hours,
                    "cal_false_alarms": (float(cal_fa) if np.isfinite(cal_fa) else np.nan),
                    "cal_fa_per_hour": (float(cal_fa / pool_hours)
                                        if np.isfinite(cal_fa) and pool_hours else np.nan),
                    "calibration": ("frozen" if method in ("vae_elbo_b03",
                                                           "max_abs_z_12")
                                    else "cluster_bootstrap_pool"),
                })
    pd.DataFrame(thr_rows).to_csv(out_dir / "thresholds.csv", index=False)

    final_path = Path(final_dir) / "windows_stride50.csv"
    attack = pd.read_csv(final_path)
    y = attack["label"].to_numpy() == 1
    benign = ~y
    kind = attack["final_kind"].astype(str).to_numpy()
    bhours = float(exposure_hours(attack.loc[benign]))
    clients = attack["client_id"].to_numpy()

    score_by_seed: dict[int, dict[str, np.ndarray]] = {}
    base = {
        "pca_recon": pca_scores(pca, attack, scalers),
        "mahalanobis_12": mahalanobis_scores(inv_cov, attack, scalers),
        **simple_scores(attack, raw),
    }
    for seed in seeds:
        by = dict(base)
        by["vae_elbo_b03"] = candidate_score(models[int(seed)]["vae"], scalers, attack)
        by["max_abs_z_12"] = max_abs_z(_features(attack), raw["mean"], raw["std"])
        score_by_seed[int(seed)] = by

    det_store: dict[tuple[str, int], np.ndarray] = {}
    attack_rows: list[dict[str, Any]] = []
    for seed in seeds:
        for method in METHODS:
            thr = thresholds[(method, "near", int(seed))]
            det = score_by_seed[int(seed)][method] >= thr
            det_store[(method, int(seed))] = det
            fa = int(det[benign].sum())
            attack_rows.append({
                "method": method, "seed": int(seed), "threshold": float(thr),
                "false_alarms": fa, "benign_windows": int(benign.sum()),
                "benign_hours": bhours,
                "fa_per_hour": float(fa / bhours) if bhours else float("nan"),
                "recall_global": float(det[y].mean()),
                "recall_L2": float(det[y & (kind == "compromise_L2")].mean()),
                "recall_L1_sub": float(det[y & (kind == "compromise_L1_sub")].mean()),
                "n_L2": int((y & (kind == "compromise_L2")).sum()),
                "n_L1_sub": int((y & (kind == "compromise_L1_sub")).sum()),
            })
    attack_df = pd.DataFrame(attack_rows)
    attack_df.to_csv(out_dir / "attack_per_seed.csv", index=False)

    summary = attack_df.groupby("method", sort=False).agg(
        false_alarms_mean=("false_alarms", "mean"),
        fa_per_hour_mean=("fa_per_hour", "mean"),
        recall_global=("recall_global", "mean"),
        recall_L2=("recall_L2", "mean"),
        recall_L1_sub=("recall_L1_sub", "mean"),
        n_seeds=("seed", "nunique"),
    ).reset_index()
    summary.to_csv(out_dir / "summary.csv", index=False)

    paired_rows: list[dict[str, Any]] = []
    for method in COMPARATORS:
        for subset, mask in (("global", y),
                             ("L2", y & (kind == "compromise_L2")),
                             ("L1_sub", y & (kind == "compromise_L1_sub"))):
            cls = clients[mask]
            for seed in seeds:
                a = det_store[("vae_elbo_b03", int(seed))][mask].astype(float)
                b = det_store[(method, int(seed))][mask].astype(float)
                d = paired_bootstrap(cls, a, b, seed=123, n_boot=N_BOOT)
                paired_rows.append({
                    "subset": subset, "contrast": f"vae_elbo_b03-{method}",
                    "seed": int(seed), "n": int(mask.sum()),
                    "recall_a": float(a.mean()), "recall_b": float(b.mean()),
                    **d,
                })
            a_avg = np.mean([det_store[("vae_elbo_b03", int(s))][mask].astype(float)
                             for s in seeds], axis=0)
            b_avg = np.mean([det_store[(method, int(s))][mask].astype(float)
                             for s in seeds], axis=0)
            d = paired_bootstrap(cls, a_avg, b_avg, seed=123, n_boot=N_BOOT)
            paired_rows.append({
                "subset": subset, "contrast": f"vae_elbo_b03-{method}",
                "seed": -1, "n": int(mask.sum()),
                "recall_a": float(a_avg.mean()), "recall_b": float(b_avg.mean()),
                **d,
            })
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(out_dir / "paired_delta.csv", index=False)

    cand_rows = attack_df[attack_df["method"] == "vae_elbo_b03"]
    fa_control_ok = bool(
        float(cand_rows["fa_per_hour"].mean()) <= TARGET
        and bool((cand_rows["fa_per_hour"] <= TARGET).all())
    )
    decision = decide_doors(paired_df, fa_control_ok)

    l2_topics = attack.loc[y & (kind == "compromise_L2"), "distinct_topics"].to_numpy(float)
    meta = {
        "plan": "fase1_v31_doors_eval",
        "enmienda": 30,
        "final_test": str(final_path),
        "seeds": [int(s) for s in seeds],
        "target_fa_per_hour": TARGET,
        "paired_bootstrap_resamples": N_BOOT,
        "calibration_bootstrap_resamples": N_BOOT_CAL,
        "n_attack": int(y.sum()),
        "n_benign": int(benign.sum()),
        "n_L2": int((y & (kind == "compromise_L2")).sum()),
        "n_L1_sub": int((y & (kind == "compromise_L1_sub")).sum()),
        "benign_hours": bhours,
        "l2_distinct_topics_max": float(l2_topics.max()) if len(l2_topics) else None,
        "l2_frac_distinct_topics_ge4": float((l2_topics >= 4).mean()) if len(l2_topics) else None,
        "pca": {
            "n_components": int(pca.n_components_),
            "explained_variance_ratio_sum": float(np.sum(pca.explained_variance_ratio_)),
        },
        "summary": summary.to_dict(orient="records"),
        "decision": decision,
        "scope": ("final_test v2; L2 puede estar fuera del soporte near; "
                  "cierre global/L1_sub en banco controlado, sin validez externa"),
    }
    (out_dir / "doors_eval_summary.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[v31-doors] escrito en {out_dir}; verdict={decision['verdict']}", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Cierre Puertas 1/2 Enmienda 30")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--train-out", type=Path, default=TRAIN_OUT)
    ap.add_argument("--freeze-out", type=Path, default=FREEZE_OUT)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--final-dir", type=Path, default=FINAL_DIR)
    args = ap.parse_args()
    run(out_dir=args.out_dir, train_out=args.train_out,
        freeze_out=args.freeze_out, data_root=args.data_root,
        final_dir=args.final_dir)


if __name__ == "__main__":
    main()
