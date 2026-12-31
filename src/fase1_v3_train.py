"""Entrenamiento v3 (Enmienda 20) y calibracion benigna de tau.

Congela y entrena sobre `train` benigno v2 (3200 ventanas) y para early
stopping en `val` benigno (256); nunca usa ataques, `final_test`,
`attack_val3`, `holdout_*` como validacion ni `MQTTset`. Despues calibra tau
sobre el pool benigno fijo de la Enmienda 20 (`cal+holdout+val2+val3`) para
near y shift con `threshold_cluster_bootstrap` (B=400, alpha=0.95, tie-aware),
objetivo primario 1 FA/h y sensibilidad 0.1/0.5/2.0 FA/h.

El script no evalua ataques ni afirma superioridad: solo deja modelos,
escaladores, historial de entrenamiento y umbrales congelados para una
captura/evaluacion posterior (val4_near, val4_shift, attack_val4).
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

from .baseline import _scaler_fit, train_ae
from .features import FEATURE_NAMES
from .fase1_real_eval import max_abs_z
from .fase1_tau_protocol import (
    count_fa,
    exposure_hours,
    threshold_cluster_bootstrap,
)
from .fase1_v2_capture import DEFAULT_OUT
from .fase1_v3_data import (
    CAL_BLOCKS,
    load_calibration_pool,
    load_sequence_matrix,
    read_block_windows,
)
from .fase1_v3_models import (
    SEEDS,
    build_candidate,
    build_dae,
    build_dae_training,
    build_flat60_ae,
    build_vae_inference,
    build_vae_training,
    copy_weights_by_name,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "fase1_v3_train"
TARGETS_FA_PER_HOUR = (0.1, 0.5, 1.0, 2.0)
PRIMARY_TARGET = 1.0
BOOTSTRAP_ALPHA = 0.95
BOOTSTRAP_RESAMPLES = 400
VAE_BETA = 0.1

AE11_FEATURES = [f for f in FEATURE_NAMES if f != "payload_len_mean"]
AE11_MASK = np.array([f != "payload_len_mean" for f in FEATURE_NAMES])

MODEL_NAMES = (
    "ae12",
    "ae11_nopayload",
    "ae_flat60",
    "dae",
    "vae",
    "conv1d",
    "gru",
)
METHOD_SPECS: dict[str, dict[str, Any]] = {
    "ae12": {"model": "ae12", "kind": "mse12", "role": "control_actual"},
    "ae11_nopayload": {"model": "ae11_nopayload", "kind": "mse11",
                       "role": "control_actual"},
    "max_abs_z_12": {"model": None, "kind": "maxz12", "role": "control"},
    "ae_flat60": {"model": "ae_flat60", "kind": "mse60",
                  "role": "control_denso_secuencial"},
    "max_abs_z_60": {"model": None, "kind": "maxz60", "role": "control_secuencial"},
    "dae": {"model": "dae", "kind": "mse12", "role": "candidato"},
    "vae_elbo": {"model": "vae", "kind": "vae_elbo", "role": "candidato_primario"},
    "vae_mse": {"model": "vae", "kind": "vae_mse", "role": "candidato_sensibilidad"},
    "conv1d": {"model": "conv1d", "kind": "mse_seq", "role": "candidato"},
    "gru": {"model": "gru", "kind": "mse_seq", "role": "referencia_pc"},
}
METHOD_ORDER = tuple(METHOD_SPECS)
PRIMARY_SCORE_FOR_MODEL = {
    "ae12": "ae12",
    "ae11_nopayload": "ae11_nopayload",
    "ae_flat60": "ae_flat60",
    "dae": "dae",
    "vae": "vae_elbo",
    "conv1d": "conv1d",
    "gru": "gru",
}


def fit_scaler(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean, std = _scaler_fit(np.asarray(X, dtype=float))
    std = np.where(std < 1e-8, 1.0, std)
    return np.asarray(mean, dtype=float), np.asarray(std, dtype=float)


def apply_scaler(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (np.asarray(X, dtype=float) - mean) / std


def mse_flat(actual: np.ndarray, recon: np.ndarray) -> np.ndarray:
    return np.mean((np.asarray(actual, dtype=float)
                    - np.asarray(recon, dtype=float)) ** 2, axis=1)


def vae_scores(actual: np.ndarray, recon: np.ndarray, mu: np.ndarray,
               logvar: np.ndarray, beta: float = VAE_BETA) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve (score ELBO-loss, MSE de reconstruccion) por muestra."""
    actual = np.asarray(actual, dtype=float)
    recon = np.asarray(recon, dtype=float)
    mu = np.asarray(mu, dtype=float)
    logvar = np.asarray(logvar, dtype=float)
    mse = np.mean((actual - recon) ** 2, axis=1)
    kl = -0.5 * np.sum(1.0 + logvar - mu ** 2 - np.exp(logvar), axis=1)
    return mse + beta * kl, mse


def vae_packed_loss(beta: float = VAE_BETA):
    """Loss empaquetada para `build_vae_training` (salida recon,mu,logvar)."""
    import keras

    def loss(y_true, y_pred):
        y_true = keras.ops.cast(y_true, y_pred.dtype)
        recon = y_pred[:, :12]
        mu = y_pred[:, 12:20]
        logvar = y_pred[:, 20:28]
        mse = keras.ops.mean(
            keras.ops.square(y_true[:, :12] - recon), axis=-1)
        kl = -0.5 * keras.ops.sum(
            1.0 + logvar - keras.ops.square(mu) - keras.ops.exp(logvar),
            axis=-1)
        return keras.ops.mean(mse + beta * kl)

    return loss


def method_scores(method: str, models: dict[str, Any], X12: np.ndarray,
                  Xseq: np.ndarray, scalers: dict[str, dict[str, np.ndarray]]
                  ) -> np.ndarray:
    """Puntua un metodo sobre ventanas benignas (X12 y Xseq alineadas)."""
    spec = METHOD_SPECS[method]
    kind = spec["kind"]
    raw12 = scalers["raw12"]
    if kind == "maxz12":
        return max_abs_z(np.asarray(X12, dtype=float), raw12["mean"], raw12["std"])
    if kind == "maxz60":
        seq_scaler = scalers["seq"]
        z = apply_scaler(Xseq, seq_scaler["mean"], seq_scaler["std"])
        return np.max(np.abs(z.reshape(len(z), -1)), axis=1)
    if kind == "mse12":
        z = apply_scaler(X12, raw12["mean"], raw12["std"])
        recon = models[spec["model"]].predict(z, verbose=0)
        return mse_flat(z, recon)
    if kind == "mse11":
        sc = scalers["ae11_nopayload"]
        z = apply_scaler(np.asarray(X12, dtype=float)[:, AE11_MASK],
                         sc["mean"], sc["std"])
        recon = models[spec["model"]].predict(z, verbose=0)
        return mse_flat(z, recon)
    if kind == "mse60":
        seq_scaler = scalers["seq"]
        z = apply_scaler(Xseq, seq_scaler["mean"], seq_scaler["std"])
        zf = z.reshape(len(z), -1)
        recon = models[spec["model"]].predict(zf, verbose=0)
        return mse_flat(zf, recon)
    if kind in {"mse_seq"}:
        seq_scaler = scalers["seq"]
        z = apply_scaler(Xseq, seq_scaler["mean"], seq_scaler["std"])
        recon = models[spec["model"]].predict(z, verbose=0)
        return np.mean((z - recon) ** 2, axis=(1, 2))
    if kind in {"vae_elbo", "vae_mse"}:
        z = apply_scaler(X12, raw12["mean"], raw12["std"])
        recon, mu, logvar = models[spec["model"]].predict(z, verbose=0)
        elbo, mse = vae_scores(z, recon, mu, logvar, beta=VAE_BETA)
        return elbo if kind == "vae_elbo" else mse
    raise ValueError(f"score kind desconocido: {kind!r}")


def _early_stop(patience: int):
    import keras
    return keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=patience, restore_best_weights=True)


def _compile_fit(model, Xtr: np.ndarray, Xva: np.ndarray,
                 ytr: np.ndarray | None = None, yva: np.ndarray | None = None,
                 *, loss="mse", epochs: int, batch_size: int, patience: int):
    import keras
    ytr = Xtr if ytr is None else ytr
    yva = Xva if yva is None else yva
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss=loss)
    hist = model.fit(
        Xtr, ytr, validation_data=(Xva, yva),
        epochs=epochs, batch_size=batch_size, verbose=0,
        callbacks=[_early_stop(patience)],
    )
    return hist


def _history_rows(model_name: str, seed: int, hist) -> list[dict]:
    rows = []
    for epoch, (loss, val_loss) in enumerate(
            zip(hist.history.get("loss", []), hist.history.get("val_loss", [])),
            start=1):
        rows.append({
            "model": model_name, "seed": seed, "epoch": epoch,
            "loss": float(loss), "val_loss": float(val_loss),
        })
    return rows


def _history_stats(hist) -> tuple[int, int, float]:
    val = list(hist.history.get("val_loss", []))
    if not val:
        return 0, 0, float("nan")
    best_epoch = int(np.argmin(val)) + 1
    return len(val), best_epoch, float(min(val))


def _save_model(model, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)


def _training_row(model_name: str, seed: int, model, path: Path, out_dir: Path,
                  hist, train_seconds: float, val_score_mean: float,
                  val_recon_mse_mean: float) -> dict:
    epochs_ran, best_epoch, best_val_loss = _history_stats(hist)
    return {
        "model": model_name,
        "seed": seed,
        "model_file": str(path.relative_to(out_dir)),
        "params": int(model.count_params()),
        "epochs_ran": epochs_ran,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "val_score_mean": float(val_score_mean),
        "val_recon_mse_mean": float(val_recon_mse_mean),
        "train_seconds": float(train_seconds),
    }


def _val_scores_for_model(model_name: str, model, Xva12: np.ndarray,
                          Xva_seq: np.ndarray,
                          scalers: dict[str, dict[str, np.ndarray]]) -> tuple[float, float]:
    primary = PRIMARY_SCORE_FOR_MODEL[model_name]
    models = {model_name: model}
    score = method_scores(primary, models, Xva12, Xva_seq, scalers)
    val_score_mean = float(np.mean(score))
    if model_name == "vae":
        z = apply_scaler(Xva12, scalers["raw12"]["mean"], scalers["raw12"]["std"])
        recon, _, _ = model.predict(z, verbose=0)
        val_recon_mse = float(np.mean(mse_flat(z, recon)))
    else:
        val_recon_mse = val_score_mean
    return val_score_mean, val_recon_mse


def run(out_dir: Path = OUT, seeds=SEEDS, targets=TARGETS_FA_PER_HOUR,
        bootstrap_alpha: float = BOOTSTRAP_ALPHA,
        bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
        root: Path = DEFAULT_OUT) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    train_df = read_block_windows("train", root)
    val_df = read_block_windows("val", root)
    Xtr12 = train_df[list(FEATURE_NAMES)].to_numpy(float)
    Xva12 = val_df[list(FEATURE_NAMES)].to_numpy(float)
    Xtr_seq, parity_train = load_sequence_matrix("train", root)
    Xva_seq, parity_val = load_sequence_matrix("val", root)
    if len(Xtr_seq) != len(train_df) or len(Xva_seq) != len(val_df):
        raise ValueError("desalineacion de longitud secuencia/windows")

    mean12, std12 = fit_scaler(Xtr12)
    mean11, std11 = fit_scaler(Xtr12[:, AE11_MASK])
    seq_mean, seq_std = fit_scaler(Xtr_seq.reshape(-1, len(FEATURE_NAMES)))
    scalers = {
        "raw12": {"mean": mean12, "std": std12},
        "ae11_nopayload": {"mean": mean11, "std": std11},
        "seq": {"mean": seq_mean, "std": seq_std},
    }
    scalers_json = {
        "raw12": {
            "features": list(FEATURE_NAMES),
            "mean": mean12.tolist(), "std": std12.tolist(),
        },
        "ae11_nopayload": {
            "features": AE11_FEATURES,
            "mean": mean11.tolist(), "std": std11.tolist(),
        },
        "seq": {
            "subwindows": 5,
            "subwindow_size": 10,
            "window_size": 50,
            "features": list(FEATURE_NAMES),
            "mean": seq_mean.tolist(), "std": seq_std.tolist(),
        },
    }
    (out_dir / "scalers.json").write_text(
        json.dumps(scalers_json, indent=2, ensure_ascii=False), encoding="utf-8")

    pools: dict[str, dict[str, Any]] = {}
    for profile in ("near", "shift"):
        pool = load_calibration_pool(profile, root)
        dfp = pool["windows"]
        pools[profile] = {
            "df": dfp,
            "seq": pool["seq"],
            "X12": dfp[list(FEATURE_NAMES)].to_numpy(float),
            "hours": exposure_hours(dfp),
            "windows": int(len(dfp)),
            "clients": int(dfp["client_id"].nunique()),
            "blocks": pool["blocks"],
            "max_parity": float(pool["max_parity"]),
            "block_hours": {
                b: float(exposure_hours(read_block_windows(b, root)))
                for b in CAL_BLOCKS[profile]
            },
        }

    training_rows: list[dict] = []
    history_rows: list[dict] = []
    threshold_rows: list[dict] = []

    def record(model_name: str, seed: int, model, path: Path,
               hist, seconds: float, models_dict: dict[str, Any]) -> None:
        val_score, val_mse = _val_scores_for_model(
            model_name, model, Xva12, Xva_seq, scalers)
        training_rows.append(_training_row(
            model_name, seed, model, path, out_dir, hist, seconds,
            val_score, val_mse))
        history_rows.extend(_history_rows(model_name, seed, hist))
        models_dict[model_name] = model
        print(f"[v3] seed {seed} {model_name}: {path.name} "
              f"val_score={val_score:.6g} val_mse={val_mse:.6g}", flush=True)

    for seed in seeds:
        seed_models: dict[str, Any] = {}
        print(f"[v3] seed {seed}: inicio entrenamiento", flush=True)

        # Controles actuales congelados: AE12 y AE11 (mismo train_ae de Fase 1).
        for name, mask, sc_key, features_desc in (
            ("ae12", np.ones(len(FEATURE_NAMES), dtype=bool), "raw12", "12"),
            ("ae11_nopayload", AE11_MASK, "ae11_nopayload", "11"),
        ):
            sc = scalers[sc_key]
            Ztr = apply_scaler(Xtr12[:, mask], sc["mean"], sc["std"])
            Zva = apply_scaler(Xva12[:, mask], sc["mean"], sc["std"])
            path = models_dir / f"{name}_seed{seed}.keras"
            t0 = time.perf_counter()
            model, hist = train_ae(
                Ztr, Zva, seed, save_path=path, return_history=True)
            record(name, seed, model, path, hist,
                   time.perf_counter() - t0, seed_models)

        # DAE con ruido gaussiano sigma=0.05; inferencia sin ruido.
        Ztr = apply_scaler(Xtr12, mean12, std12)
        Zva = apply_scaler(Xva12, mean12, std12)
        t0 = time.perf_counter()
        train_model = build_dae_training(noise_sigma=0.05)
        hist = _compile_fit(train_model, Ztr, Zva, Ztr, Zva,
                            loss="mse", epochs=100, batch_size=256, patience=10)
        inf = build_dae()
        copy_weights_by_name(train_model, inf)
        path = models_dir / f"dae_seed{seed}.keras"
        _save_model(inf, path)
        record("dae", seed, inf, path, hist,
               time.perf_counter() - t0, seed_models)

        # VAE: MSE + beta*KL (beta=0.1), inferencia con z=mu.
        t0 = time.perf_counter()
        train_model = build_vae_training()
        zeros_tr = np.zeros((len(Ztr), 16), dtype=np.float32)
        zeros_va = np.zeros((len(Zva), 16), dtype=np.float32)
        ytr = np.concatenate([Ztr, zeros_tr], axis=1).astype(np.float32)
        yva = np.concatenate([Zva, zeros_va], axis=1).astype(np.float32)
        hist = _compile_fit(
            train_model, Ztr, Zva, ytr, yva,
            loss=vae_packed_loss(VAE_BETA), epochs=100, batch_size=256, patience=10)
        vae_inf = build_vae_inference()
        copy_weights_by_name(train_model, vae_inf)
        path = models_dir / f"vae_seed{seed}.keras"
        _save_model(vae_inf, path)
        record("vae", seed, vae_inf, path, hist,
               time.perf_counter() - t0, seed_models)

        # Control denso sobre las 60 celdas aplanadas.
        Ztr_seq = apply_scaler(Xtr_seq, seq_mean, seq_std)
        Zva_seq = apply_scaler(Xva_seq, seq_mean, seq_std)
        Ztr_flat = Ztr_seq.reshape(len(Ztr_seq), -1)
        Zva_flat = Zva_seq.reshape(len(Zva_seq), -1)
        t0 = time.perf_counter()
        flat_model = build_flat60_ae()
        hist = _compile_fit(flat_model, Ztr_flat, Zva_flat, Ztr_flat, Zva_flat,
                            loss="mse", epochs=100, batch_size=256, patience=10)
        path = models_dir / f"ae_flat60_seed{seed}.keras"
        _save_model(flat_model, path)
        record("ae_flat60", seed, flat_model, path, hist,
               time.perf_counter() - t0, seed_models)

        # Conv1D y GRU sobre secuencia 5x12.
        for name, epochs, batch_size, patience in (
            ("conv1d", 150, 128, 15),
            ("gru", 150, 128, 15),
        ):
            t0 = time.perf_counter()
            model = build_candidate(name)
            hist = _compile_fit(model, Ztr_seq, Zva_seq, Ztr_seq, Zva_seq,
                                loss="mse", epochs=epochs, batch_size=batch_size,
                                patience=patience)
            path = models_dir / f"{name}_seed{seed}.keras"
            _save_model(model, path)
            record(name, seed, model, path, hist,
                   time.perf_counter() - t0, seed_models)

        print(f"[v3] seed {seed}: calibracion de tau sobre pools benignos", flush=True)
        for profile in ("near", "shift"):
            pool = pools[profile]
            dfp = pool["df"]
            hours = pool["hours"]
            for method in METHOD_ORDER:
                scores = method_scores(method, seed_models, pool["X12"],
                                       pool["seq"], scalers)
                for target in targets:
                    thr = threshold_cluster_bootstrap(
                        dfp, scores, float(target),
                        alpha=bootstrap_alpha, n_boot=bootstrap_resamples,
                        seed=seed)
                    fa = count_fa(scores, thr)
                    min_hours = 10.0 / float(target) if target > 0 else float("inf")
                    threshold_rows.append({
                        "method": method,
                        "model": METHOD_SPECS[method]["model"] or "",
                        "role": METHOD_SPECS[method]["role"],
                        "kind": METHOD_SPECS[method]["kind"],
                        "seed": int(seed),
                        "calibration_profile": profile,
                        "blocks": "+".join(pool["blocks"]),
                        "target_fa_per_hour": float(target),
                        "calibration_method": "cluster_bootstrap",
                        "bootstrap_alpha": float(bootstrap_alpha),
                        "bootstrap_resamples": int(bootstrap_resamples),
                        "threshold": float(thr),
                        "cal_windows": int(pool["windows"]),
                        "cal_clients": int(pool["clients"]),
                        "cal_hours": float(hours),
                        "max_fp_allowed": int(np.floor(float(target) * hours)),
                        "cal_false_alarms": int(fa),
                        "cal_fa_per_hour": float(fa / hours) if hours else float("nan"),
                        "min_hours_for_10_expected_fa": float(min_hours),
                        "calibration_length_adequate": bool(hours >= min_hours),
                    })
            print(f"[v3] seed {seed} profile {profile}: umbrales listos", flush=True)
        del seed_models

    training_df = pd.DataFrame(training_rows)
    history_df = pd.DataFrame(history_rows)
    thresholds_df = pd.DataFrame(threshold_rows)
    summary_df = thresholds_df.groupby(
        ["method", "model", "role", "kind", "calibration_profile",
         "target_fa_per_hour", "calibration_method", "bootstrap_alpha",
         "bootstrap_resamples", "blocks"], dropna=False
    ).agg(
        threshold_mean=("threshold", "mean"),
        threshold_std=("threshold", "std"),
        threshold_min=("threshold", "min"),
        threshold_max=("threshold", "max"),
        cal_windows=("cal_windows", "first"),
        cal_clients=("cal_clients", "first"),
        cal_hours=("cal_hours", "first"),
        cal_false_alarms_mean=("cal_false_alarms", "mean"),
        cal_fa_per_hour_mean=("cal_fa_per_hour", "mean"),
        calibration_length_adequate=("calibration_length_adequate", "first"),
        n_seeds=("seed", "nunique"),
    ).reset_index()

    training_df.to_csv(out_dir / "training_summary.csv", index=False)
    history_df.to_csv(out_dir / "training_history.csv", index=False)
    thresholds_df.to_csv(out_dir / "tau_thresholds_per_seed.csv", index=False)
    summary_df.to_csv(out_dir / "tau_thresholds_summary.csv", index=False)
    primary_df = summary_df[summary_df["target_fa_per_hour"] == PRIMARY_TARGET].copy()
    primary_df.to_csv(out_dir / "tau_primary_1fa_h.csv", index=False)

    metadata = {
        "plan": "fase1_v3_train",
        "enmienda": 20,
        "scope": ("entrenamiento benigno v2 y calibracion benigna de tau; "
                  "sin ataques, sin final_test, sin MQTTset; no afirma superioridad"),
        "seeds": [int(s) for s in seeds],
        "targets_fa_per_hour": [float(t) for t in targets],
        "primary_target_fa_per_hour": PRIMARY_TARGET,
        "bootstrap_alpha": float(bootstrap_alpha),
        "bootstrap_resamples": int(bootstrap_resamples),
        "vae_beta": VAE_BETA,
        "train_windows": int(len(train_df)),
        "val_windows": int(len(val_df)),
        "sequence_parity": {"train": float(parity_train), "val": float(parity_val)},
        "train_hours_approx": float(exposure_hours(train_df)),
        "val_hours_approx": float(exposure_hours(val_df)),
        "calibration_pools": {
            prof: {
                "blocks": p["blocks"],
                "windows": p["windows"],
                "clients": p["clients"],
                "hours": float(p["hours"]),
                "block_hours": p["block_hours"],
                "max_sequence_parity": p["max_parity"],
            }
            for prof, p in pools.items()
        },
        "model_names": list(MODEL_NAMES),
        "method_specs": METHOD_SPECS,
        "training_summary": training_df.to_dict(orient="records"),
        "primary_1fa_h": primary_df.to_dict(orient="records"),
        "notes": [
            "umbrales tie-aware por threshold_cluster_bootstrap; no se evaluo ningun ataque",
            "pool near = cal_near+holdout_near+val2_near+val3_near",
            "pool shift = cal_shift+holdout_shift+val2_shift+val3_shift",
            "val solo se usa para early stopping; scaler ajustado solo con train",
            "ae_flat60 y max_abs_z_60 son controles para Conv1D/GRU",
            "gru es referencia PC; su despliegue TinyML no esta aprobado",
        ],
    }
    (out_dir / "v3_train_summary.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[v3] escrito en {out_dir}", flush=True)
    return metadata


def main() -> None:
    ap = argparse.ArgumentParser(description="Entrenamiento v3 Enmienda 20")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--bootstrap-alpha", type=float, default=BOOTSTRAP_ALPHA)
    ap.add_argument("--bootstrap-resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    args = ap.parse_args()
    run(out_dir=args.out_dir, root=args.data_root,
        bootstrap_alpha=args.bootstrap_alpha,
        bootstrap_resamples=args.bootstrap_resamples)


if __name__ == "__main__":
    main()
