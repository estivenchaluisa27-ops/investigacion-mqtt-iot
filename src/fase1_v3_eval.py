"""Evaluacion v3 con tau congelado (Enmienda 20): val4 y attack_val4.

Lee los modelos, escaladores y umbrales congelados de `out/fase1_v3_train/`
y evalua bloques benignos nuevos `val4_near`/`val4_shift` y el bloque de
ataque nuevo `attack_val4` sin recalibrar ningun umbral.

Criterios preregistrados (Enmienda 20):
- control de FA/h: media de 3 semillas <=1.00 FA/h en bloques benignos y en
  ventanas benignas del bloque de ataque;
- superioridad: >= +5 pp de recall global frente a `max|z|` con IC95 pareado
  por cliente (2000 remuestreos) que excluya 0 y sea consistente en la media
  de semillas;
- reportar recall global, L2 y L1_sub; si ningun candidato cumple, cerrar la
  linea como resultado negativo.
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

from .fase1_dev_shortcut_audit import paired_bootstrap
from .fase1_tau_protocol import count_fa, exposure_hours
from .fase1_v2_capture import DEFAULT_OUT
from .fase1_v3_data import (
    build_sequence_matrix,
    load_sequence_matrix,
    read_block_windows,
)
from .fase1_v3_models import SEEDS
from .fase1_v3_train import (
    METHOD_ORDER,
    METHOD_SPECS,
    PRIMARY_TARGET,
    apply_scaler,
    method_scores,
)

ROOT = Path(__file__).resolve().parents[1]
TRAIN_OUT = ROOT / "out" / "fase1_v3_train"
OUT = ROOT / "out" / "fase1_v3_eval"
VAL4_BLOCKS = ("val4_near", "val4_shift")
ATTACK_DIR = ROOT / "out" / "fase1_v3_attack_val4" / "final_test"
CANDIDATE_METHODS = ("dae", "vae_elbo", "vae_mse", "conv1d", "gru")
SUPERIORITY_PP = 0.05
N_BOOT = 2000


def load_primary_thresholds(path: Path, seeds=SEEDS,
                            target: float = PRIMARY_TARGET
                            ) -> dict[tuple[str, str, int], float]:
    """Devuelve (metodo, perfil_calibracion, semilla) -> tau congelado."""
    df = pd.read_csv(path)
    sel = df[(df["target_fa_per_hour"] == target)]
    out = {
        (str(r.method), str(r.calibration_profile), int(r.seed)):
        float(r.threshold)
        for r in sel.itertuples(index=False)
    }
    missing = [(m, p, s) for m in METHOD_ORDER
               for p in ("near", "shift") for s in seeds
               if (m, p, s) not in out]
    if missing:
        raise ValueError(f"faltan umbrales congelados: {missing[:10]}")
    return out


def load_models(train_out: Path, seeds=SEEDS) -> dict[int, dict[str, Any]]:
    """Carga modelos de inferencia guardados por `fase1_v3_train`."""
    import keras

    models: dict[int, dict[str, Any]] = {}
    for seed in seeds:
        by_model: dict[str, Any] = {}
        for model_name in ("ae12", "ae11_nopayload", "ae_flat60", "dae",
                           "vae", "conv1d", "gru"):
            path = train_out / "models" / f"{model_name}_seed{seed}.keras"
            if not path.exists():
                raise FileNotFoundError(path)
            by_model[model_name] = keras.models.load_model(path, compile=False)
        models[int(seed)] = by_model
    return models


def load_scalers(train_out: Path) -> dict[str, dict[str, np.ndarray]]:
    payload = json.loads(
        (train_out / "scalers.json").read_text(encoding="utf-8"))
    return {
        key: {
            "mean": np.asarray(value["mean"], dtype=float),
            "std": np.asarray(value["std"], dtype=float),
        }
        for key, value in payload.items()
    }


def block_arrays(df: pd.DataFrame, seq: np.ndarray
                 ) -> tuple[np.ndarray, np.ndarray]:
    from .features import FEATURE_NAMES

    return (df[list(FEATURE_NAMES)].to_numpy(float),
            np.asarray(seq, dtype=np.float32))


def score_all_methods(models: dict[str, Any],
                      X12: np.ndarray, Xseq: np.ndarray,
                      scalers: dict[str, dict[str, np.ndarray]],
                      methods=METHOD_ORDER) -> dict[str, np.ndarray]:
    return {
        method: method_scores(method, models, X12, Xseq, scalers)
        for method in methods
    }


def benign_eval(block_scores: dict[str, dict[str, np.ndarray]],
                block_df: pd.DataFrame,
                thresholds: dict[tuple[str, str, int], float],
                profile: str, seeds=SEEDS, target: float = PRIMARY_TARGET
                ) -> tuple[pd.DataFrame, pd.DataFrame]:
    hours = float(exposure_hours(block_df))
    rows = []
    for seed in seeds:
        for method, scores in block_scores[str(seed)].items():
            thr = float(thresholds[(method, profile, int(seed))])
            fa = int(count_fa(scores, thr))
            rows.append({
                "method": method,
                "seed": int(seed),
                "profile": profile,
                "n_windows": int(len(block_df)),
                "hours": hours,
                "threshold": thr,
                "false_alarms": fa,
                "fa_per_hour": float(fa / hours) if hours else float("nan"),
                "target_fa_per_hour": float(target),
                "criterion_ok": bool(float(fa / hours) <= target) if hours else False,
            })
    per_seed = pd.DataFrame(rows)
    summary = per_seed.groupby("method", sort=False).agg(
        threshold_mean=("threshold", "mean"),
        false_alarms_mean=("false_alarms", "mean"),
        fa_per_hour_mean=("fa_per_hour", "mean"),
        fa_per_hour_std=("fa_per_hour", "std"),
        n_windows=("n_windows", "first"),
        hours=("hours", "first"),
        criterion_ok_all_seeds=("criterion_ok", "all"),
        n_seeds=("seed", "nunique"),
    ).reset_index()
    return per_seed, summary


def attack_eval(attack_df: pd.DataFrame,
                score_by_seed: dict[int, dict[str, np.ndarray]],
                thresholds: dict[tuple[str, str, int], float],
                seeds=SEEDS, target: float = PRIMARY_TARGET,
                profile: str = "near") -> dict[str, Any]:
    y = attack_df["label"].to_numpy() == 1
    benign = ~y
    kind = attack_df["final_kind"].astype(str).to_numpy()
    benign_hours = float(exposure_hours(attack_df.loc[benign]))
    rows = []
    det_store: dict[tuple[str, int], np.ndarray] = {}
    methods = list(METHOD_ORDER)
    for seed in seeds:
        for method in methods:
            thr = float(thresholds[(method, profile, int(seed))])
            scores = score_by_seed[int(seed)][method]
            det = scores >= thr
            det_store[(method, int(seed))] = det
            fa = int(det[benign].sum())
            rows.append({
                "method": method,
                "seed": int(seed),
                "threshold": thr,
                "n_windows": int(len(attack_df)),
                "n_attack": int(y.sum()),
                "n_benign": int(benign.sum()),
                "benign_hours": benign_hours,
                "false_alarms": fa,
                "fpr_window": float(fa / max(1, benign.sum())),
                "fa_per_hour": float(fa / benign_hours) if benign_hours else float("nan"),
                "recall_global": float(det[y].mean()),
                "recall_L2": float(det[y & (kind == "compromise_L2")].mean()),
                "recall_L1_sub": float(det[y & (kind == "compromise_L1_sub")].mean()),
                "n_L2": int((y & (kind == "compromise_L2")).sum()),
                "n_L1_sub": int((y & (kind == "compromise_L1_sub")).sum()),
            })
    per_seed = pd.DataFrame(rows)
    summary = per_seed.groupby("method", sort=False).agg(
        threshold_mean=("threshold", "mean"),
        false_alarms_mean=("false_alarms", "mean"),
        fa_per_hour_mean=("fa_per_hour", "mean"),
        fpr_window_mean=("fpr_window", "mean"),
        recall_global_mean=("recall_global", "mean"),
        recall_global_std=("recall_global", "std"),
        recall_L2_mean=("recall_L2", "mean"),
        recall_L2_std=("recall_L2", "std"),
        recall_L1_sub_mean=("recall_L1_sub", "mean"),
        recall_L1_sub_std=("recall_L1_sub", "std"),
        n_seeds=("seed", "nunique"),
        benign_hours=("benign_hours", "first"),
        n_attack=("n_attack", "first"),
        n_benign=("n_benign", "first"),
    ).reset_index()

    clients = attack_df["client_id"].to_numpy()
    masks = {"global": y,
             "L2": y & (kind == "compromise_L2"),
             "L1_sub": y & (kind == "compromise_L1_sub")}
    paired_rows = []
    contrasts = [(m, "max_abs_z_12") for m in CANDIDATE_METHODS]
    contrasts += [("ae12", "max_abs_z_12"), ("ae11_nopayload", "max_abs_z_12"),
                  ("ae_flat60", "max_abs_z_60"), ("conv1d", "max_abs_z_60"),
                  ("gru", "max_abs_z_60")]
    for subset, mask in masks.items():
        cls = clients[mask]
        for a_name, b_name in contrasts:
            for seed in seeds:
                a = det_store[(a_name, int(seed))][mask].astype(float)
                b = det_store[(b_name, int(seed))][mask].astype(float)
                d = paired_bootstrap(cls, a, b, n_boot=N_BOOT)
                paired_rows.append({
                    "subset": subset, "contrast": f"{a_name}-{b_name}",
                    "seed": int(seed), "n_windows": int(mask.sum()),
                    "recall_a": float(a.mean()), "recall_b": float(b.mean()),
                    **d,
                })
            a_avg = np.mean([det_store[(a_name, s)][mask].astype(float)
                             for s in seeds], axis=0)
            b_avg = np.mean([det_store[(b_name, s)][mask].astype(float)
                             for s in seeds], axis=0)
            d = paired_bootstrap(cls, a_avg, b_avg, n_boot=N_BOOT)
            paired_rows.append({
                "subset": subset, "contrast": f"{a_name}-{b_name}",
                "seed": -1, "n_windows": int(mask.sum()),
                "recall_a": float(a_avg.mean()), "recall_b": float(b_avg.mean()),
                **d,
            })
    paired = pd.DataFrame(paired_rows)
    paired_seedavg = paired[paired["seed"] == -1].copy()

    fa_ok_by_method = {
        str(r.method): bool(r.fa_per_hour_mean <= target)
        for r in summary.itertuples(index=False)
    }
    superiority: dict[str, bool] = {}
    for a_name in CANDIDATE_METHODS:
        row = paired_seedavg[
            (paired_seedavg["subset"] == "global") &
            (paired_seedavg["contrast"] == f"{a_name}-max_abs_z_12")
        ].iloc[0]
        ok = bool(fa_ok_by_method[a_name] and
                  float(row["recall_a"] - row["recall_b"]) >= SUPERIORITY_PP and
                  float(row["ci95_lo"]) > 0.0)
        superiority[a_name] = ok

    # Multiplicidad de los 5 contrastes primarios: IC 99% (Bonferroni 0.05/5)
    # como analisis secundario, manteniendo IC95 como criterio preregistrado.
    mult_rows = []
    for subset, mask in masks.items():
        cls = clients[mask]
        for a_name in CANDIDATE_METHODS:
            a_avg = np.mean([det_store[(a_name, s)][mask].astype(float)
                             for s in seeds], axis=0)
            b_avg = np.mean([det_store[("max_abs_z_12", s)][mask].astype(float)
                             for s in seeds], axis=0)
            p99 = paired_bootstrap_ci(cls, a_avg, b_avg, n_boot=N_BOOT,
                                      alpha=0.01)
            mult_rows.append({
                "subset": subset,
                "contrast": f"{a_name}-max_abs_z_12",
                "recall_a": float(a_avg.mean()),
                "recall_b": float(b_avg.mean()),
                **p99,
                "bonferroni_ci_excludes_0": bool(p99["ci_lo"] > 0.0),
            })
    multiplicity = pd.DataFrame(mult_rows)

    return {
        "per_seed": per_seed,
        "summary": summary,
        "paired": paired,
        "paired_seedavg": paired_seedavg,
        "multiplicity": multiplicity,
        "criteria": {
            "fa_control_ok_by_method": fa_ok_by_method,
            "superiority_5pp_ci_excludes_0": superiority,
            "thresholds_frozen_profile": profile,
            "target_fa_per_hour": target,
            "paired_bootstrap_resamples": N_BOOT,
        },
        "meta": {
            "n_windows": int(len(attack_df)),
            "n_attack": int(y.sum()),
            "n_benign": int(benign.sum()),
            "attack_by_kind": {k: int((y & (kind == k)).sum())
                               for k in sorted(set(kind))},
            "benign_hours": benign_hours,
        },
    }


def paired_bootstrap_ci(clients: np.ndarray, det_a: np.ndarray,
                        det_b: np.ndarray, n_boot: int = N_BOOT,
                        seed: int = 123, alpha: float = 0.05
                        ) -> dict[str, float]:
    """Percentiles del delta pareado por cliente para un alfa dado."""
    uniq = np.unique(clients)
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        sample = rng.choice(uniq, size=len(uniq), replace=True)
        counts = {c: 0 for c in uniq}
        for c in sample:
            counts[c] += 1
        w = np.array([counts[c] for c in clients], dtype=float)
        vals[b] = np.sum(w * (det_a - det_b)) / np.sum(w)
    return {
        "mean_delta": float(np.mean(det_a - det_b)),
        "ci_lo": float(np.percentile(vals, 100 * alpha / 2)),
        "ci_hi": float(np.percentile(vals, 100 * (1 - alpha / 2))),
    }


def _load_attack_frames(attack_csv: Path, tap_path: Path
                        ) -> tuple[pd.DataFrame, np.ndarray, float]:
    df = pd.read_csv(attack_csv)
    seq, parity = build_sequence_matrix(tap_path, df)
    return df, seq, parity


def run(out_dir: Path = OUT, train_out: Path = TRAIN_OUT,
        data_dir: Path = DEFAULT_OUT, attack_dir: Path = ATTACK_DIR,
        seeds=SEEDS, target: float = PRIMARY_TARGET,
        thresholds_csv: Path | None = None) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    thresholds_csv = (Path(train_out) / "tau_thresholds_per_seed.csv"
                      if thresholds_csv is None else thresholds_csv)
    thresholds = load_primary_thresholds(thresholds_csv, seeds=seeds,
                                         target=target)
    scalers = load_scalers(train_out)
    models = load_models(train_out, seeds=seeds)

    # Bloques benignos nuevos val4_*.
    benign_payload: dict[str, Any] = {}
    benign_scores_for_attack: dict[str, Any] = {}
    for block in VAL4_BLOCKS:
        df = read_block_windows(block, data_dir)
        seq, parity = load_sequence_matrix(block, data_dir)
        X12, Xseq = block_arrays(df, seq)
        profile = "near" if block.endswith("_near") else "shift"
        by_seed = {
            str(seed): score_all_methods(models[int(seed)], X12, Xseq, scalers)
            for seed in seeds
        }
        per_seed, summary = benign_eval(
            by_seed, df, thresholds, profile=profile, seeds=seeds, target=target)
        per_seed.to_csv(out_dir / f"benign_{block}_per_seed.csv", index=False)
        summary.to_csv(out_dir / f"benign_{block}_summary.csv", index=False)
        benign_scores_for_attack[block] = {
            "n_windows": int(len(df)),
            "hours": float(exposure_hours(df)),
            "max_sequence_parity": float(parity),
            "summary": summary.to_dict(orient="records"),
        }

    # Bloque de ataque nuevo attack_val4.
    attack_csv = Path(attack_dir) / "windows_stride50.csv"
    tap_path = Path(attack_dir) / "tap_events.jsonl"
    attack_df, attack_seq, attack_parity = _load_attack_frames(
        attack_csv, tap_path)
    X12_attack, Xseq_attack = block_arrays(attack_df, attack_seq)
    attack_scores = {
        int(seed): score_all_methods(models[int(seed)], X12_attack,
                                     Xseq_attack, scalers)
        for seed in seeds
    }
    res = attack_eval(attack_df, attack_scores, thresholds,
                      seeds=seeds, target=target, profile="near")
    res["per_seed"].to_csv(out_dir / "attack_eval_per_seed.csv", index=False)
    res["summary"].to_csv(out_dir / "attack_eval_summary.csv", index=False)
    res["paired"].to_csv(out_dir / "attack_paired_delta.csv", index=False)
    res["paired_seedavg"].to_csv(
        out_dir / "attack_paired_delta_seedavg.csv", index=False)
    res["multiplicity"].to_csv(
        out_dir / "attack_paired_bonferroni.csv", index=False)

    # Criterio (a) completo por metodo: val4_near + val4_shift + benignos ataque.
    benign_by_block = {
        block: {str(r["method"]): r
                for r in benign_scores_for_attack[block]["summary"]}
        for block in VAL4_BLOCKS
    }
    attack_by_method = {
        str(r["method"]): r for r in res["summary"].to_dict(orient="records")
    }
    fa_ok_full = {}
    superiority_full = {}
    for method in METHOD_ORDER:
        ok_near = bool(benign_by_block["val4_near"][method]["criterion_ok_all_seeds"])
        ok_shift = bool(benign_by_block["val4_shift"][method]["criterion_ok_all_seeds"])
        ok_attack = bool(float(attack_by_method[method]["fa_per_hour_mean"]) <= target)
        fa_ok_full[method] = bool(ok_near and ok_shift and ok_attack)
    for a_name in CANDIDATE_METHODS:
        row = res["paired_seedavg"][
            (res["paired_seedavg"]["subset"] == "global") &
            (res["paired_seedavg"]["contrast"] == f"{a_name}-max_abs_z_12")
        ].iloc[0]
        superiority_full[a_name] = bool(
            fa_ok_full[a_name] and
            float(row["recall_a"] - row["recall_b"]) >= SUPERIORITY_PP and
            float(row["ci95_lo"]) > 0.0)
    criteria_full = {
        "fa_control_ok_by_method_all_blocks": fa_ok_full,
        "superiority_5pp_ci_excludes_0_all_blocks": superiority_full,
        "thresholds_frozen_profile": "near",
        "target_fa_per_hour": float(target),
        "paired_bootstrap_resamples": N_BOOT,
        "multiplicity_bonferroni": res["multiplicity"].to_dict(orient="records"),
    }

    payload = {
        "plan": "fase1_v3_eval",
        "enmienda": 20,
        "train_out": str(train_out),
        "thresholds_csv": str(thresholds_csv),
        "attack_csv": str(attack_csv),
        "seeds": [int(s) for s in seeds],
        "target_fa_per_hour": float(target),
        "attack_meta": {**res["meta"],
                        "max_sequence_parity": float(attack_parity)},
        "attack_criteria": res["criteria"],
        "criteria_full": criteria_full,
        "attack_summary": res["summary"].to_dict(orient="records"),
        "attack_paired_seedavg": res["paired_seedavg"].to_dict(orient="records"),
        "benign_blocks": benign_scores_for_attack,
    }
    (out_dir / "v3_eval_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluacion v3 con tau congelado")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--train-out", type=Path, default=TRAIN_OUT)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--attack-dir", type=Path, default=ATTACK_DIR)
    args = ap.parse_args()
    payload = run(out_dir=args.out_dir, train_out=args.train_out,
                  data_dir=args.data_root, attack_dir=args.attack_dir)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
