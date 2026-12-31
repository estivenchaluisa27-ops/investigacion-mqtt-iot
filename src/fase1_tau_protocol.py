"""Fase 1 - protocolo de calibracion local de tau por presupuesto de FA/h.

Objetivo: cerrar una regla operativa de umbral que se pueda implementar por
sitio/perfil benigno sin mirar el test final. El umbral se elige SOLO con un
bloque benigno de calibracion (`cal_near`, `cal_shift` o `cal_mix`) para un
presupuesto de falsas alarmas por hora; despues se reporta su FPR/FAh realizado
en bloques benignos. En el banco v2 solo existen bloques benignos con
suscripciones en train/val/cal_near/cal_shift/final_test; `test`/`ood_*` v2
no se recapturaron con suscripciones. Por eso este script no usa `test`/`ood_*`
v1 (no comparables) ni `final_test` (quemado). La validacion independiente se
deja preparada con `--external-csv`: un bloque benigno nuevo, con las mismas
features, que no se use para elegir el umbral.

No hay ataques en estos bloques, asi que este script mide control de FA/h, no
recall. El coste de recall de un tau conservador debe reportarse en la
evaluacion de despliegue con ataques externos.

Uso:
    .venv\\Scripts\\python.exe -m src.fase1_tau_protocol
    .venv\\Scripts\\python.exe -m src.fase1_tau_protocol --external-csv ruta\\ventanas.csv
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd

from .baseline import _scaler_fit, train_ae
from .fase1_real_eval import max_abs_z
from .fase1_v2_capture import DEFAULT_OUT
from .features import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "fase1_tau_protocol"
SEEDS = [42, 43, 44]
TARGETS_FA_PER_HOUR = [0.1, 0.5, 1.0, 2.0]
PRIMARY_TARGET = 1.0
CAL_SOURCES = ["cal_near", "cal_shift", "cal_mix"]


def exposure_hours(df: pd.DataFrame) -> float:
    dur_ms = (df["window_end_ms"] - df["window_start_ms"]).clip(lower=0).to_numpy(float)
    return float(dur_ms.sum() / 1000.0 / 3600.0)


def threshold_at_fa_per_hour(benign_scores: np.ndarray, hours: float,
                             target_hour: float) -> float:
    """Umbral tie-aware para <= target_hour falsas alarmas por hora."""
    n = len(benign_scores)
    max_fp = int(np.floor(target_hour * hours))
    s = np.sort(benign_scores)[::-1]
    if max_fp >= n:
        return -np.inf
    if max_fp <= 0:
        return float(np.nextafter(s[0], np.inf))
    return float(np.nextafter(s[max_fp], np.inf))


def count_fa(scores: np.ndarray, threshold: float) -> int:
    return int(np.sum(np.asarray(scores, dtype=float) >= threshold))


def threshold_cluster_bootstrap(df: pd.DataFrame, scores: np.ndarray,
                                target_hour: float, alpha: float = 0.95,
                                n_boot: int = 400, seed: int = 0) -> float:
    """Umbral conservador por bootstrap de clientes (cluster bootstrap).

    Cada cliente benigno es un cluster; se remuestrean clientes con reemplazo
    y se exige que el cuantil ``alpha`` de la tasa FA/h bootstrap sea
    <= ``target_hour``. Asi se penaliza la heterogeneidad entre clientes, que
    es el mecanismo que rompio la portabilidad de tau en holdout_*.
    """
    df = df[["client_id", "window_start_ms", "window_end_ms"]].copy()
    df["score"] = np.asarray(scores, dtype=float)
    if n_boot <= 0 or not (0.0 < alpha < 1.0):
        raise ValueError("n_boot debe ser >0 y alpha en (0, 1)")
    clients = sorted(df["client_id"].unique())
    if not clients:
        raise ValueError("sin clientes para calibrar")
    per_client = [np.sort(df.loc[df["client_id"] == c, "score"].to_numpy(float))
                  for c in clients]
    per_hours = np.array([
        exposure_hours(df[df["client_id"] == c]) for c in clients
    ], dtype=float)
    if np.any(per_hours <= 0):
        raise ValueError("horas de exposicion no positivas en calibracion")
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, len(clients), size=(int(n_boot), len(clients)))
    candidates = np.unique(df["score"].to_numpy(float))
    rates = np.empty((int(n_boot), len(candidates)), dtype=float)
    for b, idx in enumerate(boot_idx):
        sample = np.sort(np.concatenate([per_client[i] for i in idx]))
        hours = float(per_hours[idx].sum())
        fa = len(sample) - np.searchsorted(sample, candidates, side="left")
        rates[b] = fa / hours
    upper = np.quantile(rates, alpha, axis=0)
    ok = np.flatnonzero(upper <= target_hour)
    if len(ok):
        return float(candidates[ok[0]])
    return float(np.nextafter(candidates[-1], np.inf))


def _method_scores(parts: dict[str, pd.DataFrame], seed: int) -> dict[str, np.ndarray]:
    """Scores de AE12, AE11 y max|z|; scaler y AE solo con train/val."""
    out: dict[str, np.ndarray] = {}
    train = parts["train"]
    val = parts["val"]
    for fs_name, features in [
        ("ae12", list(FEATURE_NAMES)),
        ("ae11_nopayload", [f for f in FEATURE_NAMES if f != "payload_len_mean"]),
    ]:
        Xtr = train[features].to_numpy(float)
        Xva = val[features].to_numpy(float)
        mean, std = _scaler_fit(Xtr)
        std = np.where(std < 1e-8, 1.0, std)
        Ztr = (Xtr - mean) / std
        Zva = (Xva - mean) / std
        model = train_ae(Ztr, Zva, seed)
        for name, df in parts.items():
            X = df[features].to_numpy(float)
            Z = (X - mean) / std
            out.setdefault(fs_name, {})[name] = np.mean(
                (Z - model.predict(Z, verbose=0)) ** 2, axis=1)
    Xtr = train[list(FEATURE_NAMES)].to_numpy(float)
    mean, std = _scaler_fit(Xtr)
    std = np.where(std < 1e-8, 1.0, std)
    for name, df in parts.items():
        X = df[list(FEATURE_NAMES)].to_numpy(float)
        out.setdefault("max_abs_z_12", {})[name] = max_abs_z(X, mean, std)
    return out


def pool_calibration(cal_df: pd.DataFrame, extra_df: pd.DataFrame) -> pd.DataFrame:
    """Concatena un bloque de calibracion con un holdout benigno ya quemado."""
    if "label" in extra_df.columns and int((extra_df["label"] != 0).any()) > 0:
        raise ValueError("el bloque extra de calibracion debe ser benigno (label=0)")
    return pd.concat([cal_df, extra_df], ignore_index=True)


def run(seed_list=SEEDS, targets=TARGETS_FA_PER_HOUR, out_dir: Path = OUT,
        external_csv: Path | None = None, calibration_method: str = "point",
        bootstrap_alpha: float = 0.95, bootstrap_resamples: int = 400,
        pool_val2_calibration: bool = False) -> dict:
    if calibration_method not in {"point", "cluster_bootstrap"}:
        raise ValueError(f"calibration_method invalido: {calibration_method!r}")
    out_dir.mkdir(parents=True, exist_ok=True)
    names = ["train", "val", "cal_near", "cal_shift"]
    parts = {n: pd.read_csv(DEFAULT_OUT / n / "windows_stride50.csv") for n in names}
    if pool_val2_calibration:
        for profile in ("near", "shift"):
            extra = pd.read_csv(DEFAULT_OUT / f"val2_{profile}" / "windows_stride50.csv")
            parts[f"cal_{profile}"] = pool_calibration(parts[f"cal_{profile}"], extra)
    eval_blocks = ["cal_near", "cal_shift"]
    if external_csv is not None:
        ext = pd.read_csv(external_csv)
        missing = [c for c in ["client_id", "window_start_ms", "window_end_ms",
                               *FEATURE_NAMES] if c not in ext.columns]
        if missing:
            raise ValueError(f"external_csv sin columnas: {missing}")
        if "label" in ext.columns and int((ext["label"] != 0).sum()) > 0:
            raise ValueError("external_csv debe ser benigno (label=0)")
        parts["external"] = ext
        eval_blocks.append("external")
    hours = {n: exposure_hours(df) for n, df in parts.items()}
    hours["cal_mix"] = hours["cal_near"] + hours["cal_shift"]

    rows: list[dict] = []
    thresholds: list[dict] = []
    for seed in seed_list:
        scores = _method_scores(parts, seed)
        for method, per_block in scores.items():
            for cal_source in CAL_SOURCES:
                if cal_source == "cal_mix":
                    cal_scores = np.r_[per_block["cal_near"], per_block["cal_shift"]]
                    cal_df = pd.concat([parts["cal_near"], parts["cal_shift"]],
                                       ignore_index=True)
                else:
                    cal_scores = per_block[cal_source]
                    cal_df = parts[cal_source]
                cal_hours = hours[cal_source]
                for target in targets:
                    if calibration_method == "cluster_bootstrap":
                        thr = threshold_cluster_bootstrap(
                            cal_df, cal_scores, target,
                            alpha=bootstrap_alpha, n_boot=bootstrap_resamples,
                            seed=seed)
                    else:
                        thr = threshold_at_fa_per_hour(cal_scores, cal_hours, target)
                    max_fp = int(np.floor(target * cal_hours))
                    min_hours = (10.0 / target) if target > 0 else float("inf")
                    thresholds.append({
                        "method": method, "seed": seed, "cal_source": cal_source,
                        "target_fa_per_hour": target,
                        "calibration_method": calibration_method,
                        "bootstrap_alpha": bootstrap_alpha,
                        "bootstrap_resamples": bootstrap_resamples,
                        "threshold": float(thr),
                        "cal_windows": int(len(cal_scores)),
                        "cal_hours": float(cal_hours),
                        "max_fp_allowed": max_fp,
                        "cal_fa": count_fa(cal_scores, thr),
                        "cal_fa_per_hour": float(count_fa(cal_scores, thr) / cal_hours)
                        if cal_hours else float("nan"),
                        "min_hours_for_10_expected_fa": float(min_hours),
                        "calibration_length_adequate": bool(cal_hours >= min_hours),
                    })
                    for block in eval_blocks:
                        s = per_block[block]
                        fa = count_fa(s, thr)
                        h = hours[block]
                        if block == "external":
                            relation = "external"
                        elif cal_source == "cal_mix" or cal_source == block:
                            relation = "in_sample"
                        else:
                            relation = "cross_profile"
                        rows.append({
                            "method": method, "seed": seed,
                            "cal_source": cal_source,
                            "target_fa_per_hour": target,
                            "eval_block": block,
                            "eval_relation": relation,
                            "threshold": float(thr),
                            "eval_windows": int(len(s)),
                            "eval_hours": float(h),
                            "false_alarms": fa,
                            "fpr_window": float(fa / len(s)),
                            "realized_fa_per_hour": float(fa / h) if h else float("nan"),
                        })

    per_seed = pd.DataFrame(rows)
    thresholds_df = pd.DataFrame(thresholds)
    per_seed.to_csv(out_dir / "tau_eval_per_seed.csv", index=False)
    thresholds_df.to_csv(out_dir / "tau_thresholds_per_seed.csv", index=False)

    summary = per_seed.groupby(
        ["method", "cal_source", "target_fa_per_hour", "eval_block", "eval_relation"]
    ).agg(
        threshold_mean=("threshold", "mean"),
        threshold_std=("threshold", "std"),
        fpr_window_mean=("fpr_window", "mean"),
        fpr_window_std=("fpr_window", "std"),
        realized_fa_per_hour_mean=("realized_fa_per_hour", "mean"),
        realized_fa_per_hour_std=("realized_fa_per_hour", "std"),
        n_seeds=("seed", "nunique"),
    ).reset_index()
    summary.to_csv(out_dir / "tau_eval_summary.csv", index=False)

    # Vista operativa: presupuesto primario 1 FA/h, media de semillas.
    primary = summary[summary["target_fa_per_hour"] == PRIMARY_TARGET].copy()
    primary.to_csv(out_dir / "tau_primary_1fa_h.csv", index=False)

    summary_json = {
        "plan": "fase1_tau_protocol",
        "scope": "calibracion benigna local; NO carga final_test; sin ataques: solo FA/h",
        "primary_target_fa_per_hour": PRIMARY_TARGET,
        "targets_fa_per_hour": list(targets),
        "seeds": list(seed_list),
        "cal_sources": CAL_SOURCES,
        "eval_blocks": eval_blocks,
        "external_csv": str(external_csv) if external_csv is not None else None,
        "calibration_method": calibration_method,
        "bootstrap_alpha": bootstrap_alpha,
        "bootstrap_resamples": bootstrap_resamples,
        "pool_val2_calibration": bool(pool_val2_calibration),
        "block_hours": hours,
        "block_windows": {n: int(len(parts[n])) for n in parts},
        "note": ("tau se elige solo con cal_source. cal_near/cal_shift evaluados con "
                 "su propio umbral son in_sample; el bloque opuesto es cross_profile; "
                 "--external-csv es la validacion independiente preparada. No se usa "
                 "final_test ni test/ood v1."),
        "primary_1fa_h": primary.to_dict(orient="records"),
        "thresholds_cal_mix_1fa_h": (
            thresholds_df[(thresholds_df["cal_source"] == "cal_mix") &
                          (thresholds_df["target_fa_per_hour"] == PRIMARY_TARGET)]
            .to_dict(orient="records")
        ),
    }
    (out_dir / "tau_protocol_summary.json").write_text(
        json.dumps(summary_json, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary_json


def main() -> None:
    ap = argparse.ArgumentParser(description="Protocolo tau por FA/h")
    ap.add_argument("--external-csv", type=Path, default=None,
                    help="bloque benigno externo (mismas features, label=0)")
    ap.add_argument("--out-dir", type=Path, default=OUT,
                    help="directorio de salida")
    ap.add_argument("--calibration-method", choices=["point", "cluster_bootstrap"],
                    default="point",
                    help="point: umbral empirico directo; cluster_bootstrap: "
                         "cuantil bootstrap por cliente")
    ap.add_argument("--bootstrap-alpha", type=float, default=0.95)
    ap.add_argument("--bootstrap-resamples", type=int, default=400)
    ap.add_argument("--pool-val2-calibration", action="store_true",
                    help="calibra con cal_* + val2_* (val2 ya quemado como validacion)")
    args = ap.parse_args()
    print(json.dumps(run(out_dir=args.out_dir, external_csv=args.external_csv,
                          calibration_method=args.calibration_method,
                          bootstrap_alpha=args.bootstrap_alpha,
                          bootstrap_resamples=args.bootstrap_resamples,
                          pool_val2_calibration=args.pool_val2_calibration),
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
