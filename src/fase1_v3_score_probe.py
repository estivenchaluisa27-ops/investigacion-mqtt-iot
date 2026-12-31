"""Sonda de scores derivados de vae_elbo (Enmienda 23, desarrollo).

Usa los modelos v3 congelados (beta=0.1) y evalua variantes de score sin
reentrenar: cambios de beta en inferencia, MSE/KL por separado y errores
localizados por feature (max/top3). Calibra tau en los pools benignos fijos
near/shift y mide FA/h en val4_* y recall en attack_val4.

attack_val4 esta quemado: esta sonda es desarrollo, no confirmatoria. El
score elegido exigira captura nueva y preregistro antes de afirmar nada.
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
from .fase1_tau_protocol import count_fa, exposure_hours, threshold_cluster_bootstrap
from .fase1_v2_capture import DEFAULT_OUT
from .fase1_v3_data import CAL_BLOCKS, read_block_windows
from .fase1_v3_eval import load_models, load_scalers
from .fase1_v3_models import SEEDS
from .fase1_v3_train import VAE_BETA, apply_scaler

ROOT = Path(__file__).resolve().parents[1]
TRAIN_OUT = ROOT / "out" / "fase1_v3_train"
OUT = ROOT / "out" / "fase1_v3_score_probe"
ATTACK_DIR = ROOT / "out" / "fase1_v3_attack_val4" / "final_test"
BETA_GRID = (0.01, 0.03, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0)
TARGET = 1.0
N_BOOT = 400


def load_pool_windows(profile: str, data_root: Path = DEFAULT_OUT) -> pd.DataFrame:
    frames = []
    for block in CAL_BLOCKS[profile]:
        df = read_block_windows(block, data_root)
        df = df.copy()
        df["block"] = block
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def score_candidates(recon: np.ndarray, mu: np.ndarray, logvar: np.ndarray,
                     z: np.ndarray,
                     feature_scale: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Genera scores derivados de las salidas del VAE."""
    z = np.asarray(z, dtype=float)
    recon = np.asarray(recon, dtype=float)
    mu = np.asarray(mu, dtype=float)
    logvar = np.asarray(logvar, dtype=float)
    sq = (z - recon) ** 2
    mse = sq.mean(axis=1)
    kl = -0.5 * np.sum(1.0 + logvar - mu ** 2 - np.exp(logvar), axis=1)
    scores: dict[str, np.ndarray] = {
        "mse": mse,
        "kl": kl,
        "max_feat_sq": sq.max(axis=1),
        "top3_feat_sq": np.sort(sq, axis=1)[:, -3:].mean(axis=1),
        "max_feat_plus_kl": sq.max(axis=1) + VAE_BETA * kl,
        "top3_plus_kl": np.sort(sq, axis=1)[:, -3:].mean(axis=1) + VAE_BETA * kl,
    }
    if feature_scale is not None:
        norm_sq = sq / np.asarray(feature_scale, dtype=float)[None, :]
        scores.update({
            "feat_norm_mean": norm_sq.mean(axis=1),
            "feat_norm_max": norm_sq.max(axis=1),
            "feat_norm_top3": np.sort(norm_sq, axis=1)[:, -3:].mean(axis=1),
            "feat_norm_top3_kl": (np.sort(norm_sq, axis=1)[:, -3:].mean(axis=1)
                                    + VAE_BETA * kl),
        })
    for beta in BETA_GRID:
        scores[f"elbo_b{str(beta).replace('.', '')}"] = mse + beta * kl
    return scores


def _attack_metrics(df: pd.DataFrame, score: np.ndarray,
                    threshold: float) -> dict[str, float]:
    y = df["label"].to_numpy() == 1
    kind = df["final_kind"].astype(str).to_numpy()
    benign = ~y
    bhours = float(exposure_hours(df.loc[benign]))
    det = score >= threshold
    fa = int(det[benign].sum())
    return {
        "false_alarms": fa,
        "fa_per_hour": fa / bhours if bhours else float("nan"),
        "recall_global": float(det[y].mean()),
        "recall_L2": float(det[y & (kind == "compromise_L2")].mean()),
        "recall_L1_sub": float(det[y & (kind == "compromise_L1_sub")].mean()),
        "threshold": float(threshold),
    }


def run(out_dir: Path = OUT, train_out: Path = TRAIN_OUT,
        data_root: Path = DEFAULT_OUT, attack_dir: Path = ATTACK_DIR,
        seeds=SEEDS, n_boot: int = N_BOOT) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scalers = load_scalers(train_out)
    raw = scalers["raw12"]
    models = load_models(train_out, seeds=seeds)

    pools = {p: load_pool_windows(p, data_root) for p in ("near", "shift")}
    train = read_block_windows("train", data_root)
    val_near = read_block_windows("val4_near", data_root)
    val_shift = read_block_windows("val4_shift", data_root)
    attack = pd.read_csv(Path(attack_dir) / "windows_stride50.csv")

    def scaled(df: pd.DataFrame) -> np.ndarray:
        X = df[list(FEATURE_NAMES)].to_numpy(float)
        return apply_scaler(X, raw["mean"], raw["std"])

    frames = {"near": pools["near"], "shift": pools["shift"],
              "train": train,
              "val_near": val_near, "val_shift": val_shift,
              "attack": attack}
    Z = {name: scaled(df) for name, df in frames.items()}
    rows = []
    for seed in seeds:
        model = models[int(seed)]["vae"]
        # Escala por feature aprendida solo con reconstruccion benigna train.
        train_sq = (Z["train"] - model.predict(Z["train"], verbose=0)[0]) ** 2
        feature_scale = np.maximum(train_sq.mean(axis=0), 1e-6)
        per_frame_scores: dict[str, dict[str, np.ndarray]] = {}
        for name, z in Z.items():
            recon, mu, logvar = model.predict(z, verbose=0)
            if name == "train":
                continue
            per_frame_scores[name] = score_candidates(
                recon, mu, logvar, z, feature_scale=feature_scale)
        for score_name in per_frame_scores["near"]:
            for profile in ("near", "shift"):
                pool_name = "near" if profile == "near" else "shift"
                pool_df = pools[pool_name]
                pool_scores = per_frame_scores[pool_name][score_name]
                thr = threshold_cluster_bootstrap(
                    pool_df, pool_scores, TARGET, alpha=0.95,
                    n_boot=n_boot, seed=int(seed))
                # Benigno del perfil correspondiente.
                val_name = f"val_{profile}"
                val_scores = per_frame_scores[val_name][score_name]
                val_hours = float(exposure_hours(frames[val_name]))
                val_fa = int(count_fa(val_scores, thr))
                # Envenenamiento siempre con tau near (perfil del ataque).
                if profile == "near":
                    attack_metrics = _attack_metrics(
                        attack, per_frame_scores["attack"][score_name], thr)
                    rows.append({
                        "seed": int(seed), "score": score_name,
                        "threshold_near": float(thr),
                        "fa_h_val4_near": val_fa / val_hours if val_hours else float("nan"),
                        **attack_metrics,
                    })
                else:
                    rows.append({
                        "seed": int(seed), "score": score_name,
                        "threshold_shift": float(thr),
                        "fa_h_val4_shift": val_fa / val_hours if val_hours else float("nan"),
                    })
    raw_df = pd.DataFrame(rows)
    raw_df.to_csv(out_dir / "score_probe_per_seed.csv", index=False)

    # Agregar por score.
    agg = raw_df.groupby("score", as_index=False).agg(
        threshold_near=("threshold_near", "mean"),
        fa_h_val4_near=("fa_h_val4_near", "mean"),
        threshold_shift=("threshold_shift", "mean"),
        fa_h_val4_shift=("fa_h_val4_shift", "mean"),
        false_alarms=("false_alarms", "mean"),
        fa_per_hour=("fa_per_hour", "mean"),
        recall_global=("recall_global", "mean"),
        recall_L2=("recall_L2", "mean"),
        recall_L1_sub=("recall_L1_sub", "mean"),
    )
    agg.to_csv(out_dir / "score_probe_summary.csv", index=False)
    meta = {
        "plan": "fase1_v3_score_probe",
        "enmienda": 23,
        "scope": ("desarrollo sobre attack_val4 quemado; no confirmatorio; "
                  "tau calibrado solo con pools benignos near/shift"),
        "seeds": [int(s) for s in seeds],
        "beta_grid": list(BETA_GRID),
        "target_fa_per_hour": TARGET,
        "n_boot": int(n_boot),
        "summary": agg.to_dict(orient="records"),
    }
    (out_dir / "score_probe_summary.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[v3-probe] escrito en {out_dir}", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Sonda de scores vae_elbo")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--train-out", type=Path, default=TRAIN_OUT)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--attack-dir", type=Path, default=ATTACK_DIR)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()
    run(out_dir=args.out_dir, train_out=args.train_out,
        data_root=args.data_root, attack_dir=args.attack_dir,
        n_boot=args.n_boot)


if __name__ == "__main__":
    main()
