"""Entrenamiento v3.1 de variantes VAE (Enmienda 24, desarrollo).

Hipotesis de mejora derivadas del diagnostico v3:
- `vae_elbo` con beta=0.1 detecta L1_sub pero pierde L2 por su cola benigna;
- subir beta en el score (0.3) mejoro el recall en ataque_val4 quemado;
- los errores utiles para L2 se concentran en pocas features (distinct_topics),
  por lo que se prueban latentes 4/8/16 y beta 0.3/0.5.

Este script entrena variantes con el mismo train benigno y val benigno,
calibra tau benigno (mismo pool y bootstrap) y evalua SOLO como desarrollo
en val4_* y attack_val4, que ya estan quemados. La confirmacion exige una
captura nueva y preregistro; no se afirma superioridad con este script.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd

from .features import FEATURE_NAMES
from .fase1_tau_protocol import count_fa, exposure_hours, threshold_cluster_bootstrap
from .fase1_v2_capture import DEFAULT_OUT
from .fase1_v3_data import CAL_BLOCKS, read_block_windows
from .fase1_v3_models import SEEDS, build_vae_inference, build_vae_training, copy_weights_by_name
from .fase1_v3_train import (
    _compile_fit,
    _history_rows,
    _history_stats,
    apply_scaler,
    fit_scaler,
    vae_scores,
)

ROOT = Path(__file__).resolve().parents[1]
TRAIN_OUT = ROOT / "out" / "fase1_v31_train"
VAE_MODELS = ROOT / "out" / "fase1_v3_train"
ATTACK_DIR = ROOT / "out" / "fase1_v3_attack_val4" / "final_test"
TARGETS = (0.1, 0.5, 1.0, 2.0)
PRIMARY_TARGET = 1.0
BOOTSTRAP_ALPHA = 0.95
BOOTSTRAP_RESAMPLES = 400

VARIANTS: dict[str, dict[str, Any]] = {
    "vae_b03_l8": {"beta": 0.3, "latent_dim": 8,
                   "rationale": "beta 0.3 en score/entrenamiento, latente 8"},
    "vae_b05_l8": {"beta": 0.5, "latent_dim": 8,
                   "rationale": "beta mas alto, latente 8"},
    "vae_b03_l4": {"beta": 0.3, "latent_dim": 4,
                   "rationale": "cuello mas estrecho, beta 0.3"},
    "vae_b03_l16": {"beta": 0.3, "latent_dim": 16,
                    "rationale": "latente mas ancho, beta 0.3"},
    "vae_b01_l16": {"beta": 0.1, "latent_dim": 16,
                    "rationale": "control de latente 16 con beta original"},
}


def _vae_packed_loss_generic(beta: float, latent_dim: int):
    import keras

    def loss(y_true, y_pred):
        y_true = keras.ops.cast(y_true, y_pred.dtype)
        recon = y_pred[:, :12]
        mu = y_pred[:, 12:12 + latent_dim]
        logvar = y_pred[:, 12 + latent_dim:]
        mse = keras.ops.mean(
            keras.ops.square(y_true[:, :12] - recon), axis=-1)
        kl = -0.5 * keras.ops.sum(
            1.0 + logvar - keras.ops.square(mu) - keras.ops.exp(logvar),
            axis=-1)
        return keras.ops.mean(mse + beta * kl)

    return loss


def load_pool_windows(profile: str, data_root: Path = DEFAULT_OUT) -> pd.DataFrame:
    frames = []
    for block in CAL_BLOCKS[profile]:
        df = read_block_windows(block, data_root)
        df = df.copy()
        df["block"] = block
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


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
    }


def run(out_dir: Path = TRAIN_OUT, data_root: Path = DEFAULT_OUT,
        attack_dir: Path = ATTACK_DIR, seeds=SEEDS,
        targets=TARGETS, n_boot: int = BOOTSTRAP_RESAMPLES) -> dict[str, Any]:
    out_dir = Path(out_dir)
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    train_df = read_block_windows("train", data_root)
    val_df = read_block_windows("val", data_root)
    Xtr = train_df[list(FEATURE_NAMES)].to_numpy(float)
    Xva = val_df[list(FEATURE_NAMES)].to_numpy(float)
    mean, std = fit_scaler(Xtr)
    Ztr = apply_scaler(Xtr, mean, std).astype(np.float32)
    Zva = apply_scaler(Xva, mean, std).astype(np.float32)
    scalers_json = {
        "raw12": {"features": list(FEATURE_NAMES),
                  "mean": mean.tolist(), "std": std.tolist()}
    }
    (out_dir / "scalers.json").write_text(
        json.dumps(scalers_json, indent=2, ensure_ascii=False), encoding="utf-8")

    pools = {p: load_pool_windows(p, data_root) for p in ("near", "shift")}
    pool_scores: dict[str, np.ndarray] = {
        p: apply_scaler(df[list(FEATURE_NAMES)].to_numpy(float), mean, std)
        for p, df in pools.items()
    }
    val4 = {b: read_block_windows(b, data_root)
            for b in ("val4_near", "val4_shift")}
    attack = pd.read_csv(Path(attack_dir) / "windows_stride50.csv")
    Xval4 = {b: apply_scaler(df[list(FEATURE_NAMES)].to_numpy(float),
                            mean, std) for b, df in val4.items()}
    Xattack = apply_scaler(attack[list(FEATURE_NAMES)].to_numpy(float),
                           mean, std).astype(np.float32)

    training_rows: list[dict] = []
    history_rows: list[dict] = []
    threshold_rows: list[dict] = []
    dev_rows: list[dict] = []

    for seed in seeds:
        for variant, spec in VARIANTS.items():
            beta = float(spec["beta"])
            latent = int(spec["latent_dim"])
            t0 = time.perf_counter()
            train_model = build_vae_training(latent_dim=latent)
            ytr = np.concatenate(
                [Ztr, np.zeros((len(Ztr), 2 * latent), dtype=np.float32)], axis=1)
            yva = np.concatenate(
                [Zva, np.zeros((len(Zva), 2 * latent), dtype=np.float32)], axis=1)
            hist = _compile_fit(
                train_model, Ztr, Zva, ytr, yva,
                loss=_vae_packed_loss_generic(beta, latent),
                epochs=100, batch_size=256, patience=10)
            inf = build_vae_inference(latent_dim=latent)
            copy_weights_by_name(train_model, inf)
            path = models_dir / f"{variant}_seed{seed}.keras"
            inf.save(path)
            epochs_ran, best_epoch, best_val_loss = _history_stats(hist)
            recon, mu, logvar = inf.predict(Zva, verbose=0)
            val_score, _ = vae_scores(Zva, recon, mu, logvar, beta=beta)
            training_rows.append({
                "variant": variant, "beta": beta, "latent_dim": latent,
                "seed": int(seed), "params": int(inf.count_params()),
                "epochs_ran": int(epochs_ran), "best_epoch": int(best_epoch),
                "best_val_loss": float(best_val_loss),
                "val_score_mean": float(np.mean(val_score)),
                "train_seconds": float(time.perf_counter() - t0),
            })
            hrows = _history_rows(variant, int(seed), hist)
            history_rows.extend(hrows)
            print(f"[v31] seed {seed} {variant}: val_score={float(np.mean(val_score)):.6g} "
                  f"epochs={epochs_ran}", flush=True)

            # Tau por perfil y target sobre el pool benigno fijo.
            for profile in ("near", "shift"):
                recon_p, mu_p, logvar_p = inf.predict(
                    pool_scores[profile], verbose=0)
                elbo_p, _ = vae_scores(
                    pool_scores[profile], recon_p, mu_p, logvar_p, beta=beta)
                dfp = pools[profile]
                for target in targets:
                    thr = threshold_cluster_bootstrap(
                        dfp, elbo_p, float(target), alpha=BOOTSTRAP_ALPHA,
                        n_boot=n_boot, seed=int(seed))
                    threshold_rows.append({
                        "method": variant, "model": variant,
                        "seed": int(seed), "calibration_profile": profile,
                        "target_fa_per_hour": float(target),
                        "threshold": float(thr),
                        "cal_false_alarms": int(count_fa(elbo_p, thr)),
                    })

            # Evaluacion de desarrollo (val4/attack_val4 quemados).
            for block, profile in (("val4_near", "near"),
                                   ("val4_shift", "shift")):
                z = Xval4[block]
                recon_v, mu_v, logvar_v = inf.predict(z, verbose=0)
                elbo_v, _ = vae_scores(z, recon_v, mu_v, logvar_v, beta=beta)
                thr_rows = [r for r in threshold_rows
                            if r["method"] == variant and r["seed"] == seed
                            and r["calibration_profile"] == profile
                            and r["target_fa_per_hour"] == PRIMARY_TARGET]
                thr = float(thr_rows[-1]["threshold"])
                hours = float(exposure_hours(val4[block]))
                fa = int(count_fa(elbo_v, thr))
                dev_rows.append({
                    "kind": "benign", "variant": variant, "seed": int(seed),
                    "block": block, "profile": profile, "threshold": thr,
                    "false_alarms": fa,
                    "fa_per_hour": fa / hours if hours else float("nan"),
                    "recall_global": float("nan"),
                    "recall_L2": float("nan"),
                    "recall_L1_sub": float("nan"),
                })
            recon_a, mu_a, logvar_a = inf.predict(Xattack, verbose=0)
            elbo_a, _ = vae_scores(Xattack, recon_a, mu_a, logvar_a, beta=beta)
            thr_near = float([r for r in threshold_rows
                              if r["method"] == variant and r["seed"] == seed
                              and r["calibration_profile"] == "near"
                              and r["target_fa_per_hour"] == PRIMARY_TARGET][-1]["threshold"])
            m = _attack_metrics(attack, elbo_a, thr_near)
            dev_rows.append({
                "kind": "attack", "variant": variant, "seed": int(seed),
                "block": "attack_val4", "profile": "near",
                "threshold": thr_near, **m,
            })

    training_df = pd.DataFrame(training_rows)
    history_df = pd.DataFrame(history_rows)
    thresholds_df = pd.DataFrame(threshold_rows)
    dev_df = pd.DataFrame(dev_rows)
    training_df.to_csv(out_dir / "training_summary.csv", index=False)
    history_df.to_csv(out_dir / "training_history.csv", index=False)
    thresholds_df.to_csv(out_dir / "tau_thresholds_per_seed.csv", index=False)
    dev_df.to_csv(out_dir / "dev_eval_per_seed.csv", index=False)

    dev_attack = dev_df[dev_df["kind"] == "attack"]
    dev_benign = dev_df[dev_df["kind"] == "benign"]
    agg = dev_attack.groupby("variant", as_index=False).agg(
        attack_false_alarms_mean=("false_alarms", "mean"),
        attack_fa_per_hour_mean=("fa_per_hour", "mean"),
        recall_global=("recall_global", "mean"),
        recall_L2=("recall_L2", "mean"),
        recall_L1_sub=("recall_L1_sub", "mean"),
    )
    benign_agg = dev_benign.groupby(["variant", "block"], as_index=False).agg(
        fa_per_hour_mean=("fa_per_hour", "mean"),
    ).pivot(index="variant", columns="block", values="fa_per_hour_mean").reset_index()
    agg = agg.merge(benign_agg, on="variant", how="left")
    agg.to_csv(out_dir / "dev_eval_summary.csv", index=False)

    meta = {
        "plan": "fase1_v31_train",
        "enmienda": 24,
        "scope": ("desarrollo; entrena variantes VAE con train/val benignos y "
                  "calibra tau benigno; evalua en val4/attack_val4 quemados; "
                  "no confirmatorio"),
        "variants": VARIANTS,
        "seeds": [int(s) for s in seeds],
        "targets_fa_per_hour": [float(t) for t in targets],
        "bootstrap_alpha": BOOTSTRAP_ALPHA,
        "bootstrap_resamples": int(n_boot),
        "dev_eval_summary": agg.to_dict(orient="records"),
        "notes": [
            "mismo train (3200) y val (256) benignos v2; scaler solo train",
            "tau calibrado con pools benignos near/shift de la Enmienda 20",
            "ataque_val4 esta quemado: solo se usa como desarrollo",
        ],
    }
    (out_dir / "v31_train_summary.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[v31] escrito en {out_dir}", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Entrenamiento VAE v3.1 (desarrollo)")
    ap.add_argument("--out-dir", type=Path, default=TRAIN_OUT)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--attack-dir", type=Path, default=ATTACK_DIR)
    ap.add_argument("--bootstrap-resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    args = ap.parse_args()
    run(out_dir=args.out_dir, data_root=args.data_root,
        attack_dir=args.attack_dir, n_boot=args.bootstrap_resamples)


if __name__ == "__main__":
    main()
