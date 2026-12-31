"""Evaluacion confirmatoria v3.1 con tau congelado (Enmienda 26).

Candidato congelado antes de capturar:
- `vae_elbo_b03`: VAE v3 (`out/fase1_v3_train/models/vae_seed*.keras`,
  beta entrenado 0.1, latente 8), score `MSE + 0.3*KL` con z=mu;
- tau congelado de `out/fase1_v31_freeze/tau_selected_per_seed.csv`;
- controles: `vae_elbo_b01` (score beta 0.1) y `max_abs_z_12`.

Lee bloques nuevos `val5_near`, `val5_shift`, `attack_val5` (L2 con 3
topics, dentro del soporte benigno near). Criterios: FA/h <=1.00 en los
tres bloques; superioridad global >= +5 pp vs `max_abs_z_12` con IC95
pareado por cliente >0 y consistente en la media de semillas.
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
from .fase1_real_eval import max_abs_z
from .fase1_tau_protocol import count_fa, exposure_hours
from .fase1_v2_capture import DEFAULT_OUT
from .fase1_v3_data import read_block_windows
from .fase1_v3_eval import load_models, load_scalers
from .fase1_v3_models import SEEDS
from .fase1_v3_train import VAE_BETA, apply_scaler, vae_scores

ROOT = Path(__file__).resolve().parents[1]
TRAIN_OUT = ROOT / "out" / "fase1_v3_train"
FREEZE_OUT = ROOT / "out" / "fase1_v31_freeze"
OUT = ROOT / "out" / "fase1_v31_eval"
ATTACK_DIR = ROOT / "out" / "fase1_v3_attack_val5" / "final_test"
TARGET = 1.0
N_BOOT = 2000
METHODS = ("vae_elbo_b03", "vae_elbo_b01", "max_abs_z_12")


def load_freeze_thresholds(path: Path, seeds=SEEDS) -> dict[tuple[str, str, int], float]:
    df = pd.read_csv(path)
    out = {}
    for r in df.itertuples(index=False):
        out[(str(r.method), str(r.calibration_profile), int(r.seed))] = float(r.threshold)
    missing = [(m, p, s) for m in ("vae_elbo_b03",)
               for p in ("near", "shift") for s in seeds if (m, p, s) not in out]
    if missing:
        raise ValueError(f"faltan tau congelados: {missing[:5]}")
    return out


def load_maxz_thresholds(path: Path, seeds=SEEDS) -> dict[tuple[str, str, int], float]:
    df = pd.read_csv(path)
    sel = df[(df["method"] == "max_abs_z_12")
             & (np.isclose(df["target_fa_per_hour"], TARGET))]
    out = {(str(r.method), str(r.calibration_profile), int(r.seed)): float(r.threshold)
           for r in sel.itertuples(index=False)}
    missing = [("max_abs_z_12", p, s) for p in ("near", "shift")
               for s in seeds if ("max_abs_z_12", p, s) not in out]
    if missing:
        raise ValueError(f"faltan tau maxz: {missing[:5]}")
    return out


def scores_for_seed(model, scalers, df: pd.DataFrame) -> dict[str, np.ndarray]:
    raw = scalers["raw12"]
    X = df[list(raw["features"])].to_numpy(float) if "features" in raw else df[
        [c for c in df.columns if c in (
            "publish_rate", "subscribe_rate", "inter_arrival_mean_ms",
            "inter_arrival_std_ms", "topic_len_mean", "topic_depth_mean",
            "distinct_topics", "topic_entropy", "qos_mean", "retain_ratio",
            "payload_len_mean", "payload_len_std")]].to_numpy(float)
    z = apply_scaler(X, raw["mean"], raw["std"])
    recon, mu, logvar = model.predict(z, verbose=0)
    old_elbo, _ = vae_scores(z, recon, mu, logvar, beta=VAE_BETA)
    _, mse = vae_scores(z, recon, mu, logvar, beta=VAE_BETA)
    kl = -0.5 * np.sum(1.0 + logvar - mu ** 2 - np.exp(logvar), axis=1)
    new_elbo = mse + 0.3 * kl
    maxz = max_abs_z(X, raw["mean"], raw["std"])
    return {
        "vae_elbo_b03": np.asarray(new_elbo, dtype=float),
        "vae_elbo_b01": np.asarray(old_elbo, dtype=float),
        "max_abs_z_12": np.asarray(maxz, dtype=float),
    }


def run(out_dir: Path = OUT, train_out: Path = TRAIN_OUT,
        freeze_out: Path = FREEZE_OUT, data_root: Path = DEFAULT_OUT,
        attack_dir: Path = ATTACK_DIR, seeds=SEEDS) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scalers = load_scalers(train_out)
    models = load_models(train_out, seeds=seeds)
    thr_freeze = load_freeze_thresholds(freeze_out / "tau_selected_per_seed.csv",
                                        seeds=seeds)
    thr_maxz = load_maxz_thresholds(train_out / "tau_thresholds_per_seed.csv",
                                    seeds=seeds)
    thresholds = {("vae_elbo_b03", p, s): thr_freeze[("vae_elbo_b03", p, s)]
                  for p in ("near", "shift") for s in seeds}
    thresholds.update(thr_maxz)
    # control beta 0.1: reutiliza tau de maxz? No: se recalibra en el script?
    # Usamos los tau de `out/fase1_v3_train/tau_thresholds_per_seed.csv` para
    # vae_elbo (mismo score beta 0.1 congelado en la Enmienda 21).
    v3t = pd.read_csv(train_out / "tau_thresholds_per_seed.csv")
    sel = v3t[(v3t["method"] == "vae_elbo")
              & (np.isclose(v3t["target_fa_per_hour"], TARGET))]
    for r in sel.itertuples(index=False):
        thresholds[("vae_elbo_b01", str(r.calibration_profile), int(r.seed))] = float(r.threshold)

    benign_blocks = ("val5_near", "val5_shift")
    benign_scores_by_block: dict[str, dict[int, dict[str, np.ndarray]]] = {}
    benign_rows = []
    for block in benign_blocks:
        df = read_block_windows(block, data_root)
        profile = "near" if block.endswith("_near") else "shift"
        by_seed = {int(s): scores_for_seed(models[int(s)]["vae"], scalers, df) for s in seeds}
        benign_scores_by_block[block] = by_seed
        hours = float(exposure_hours(df))
        for seed in seeds:
            for method in METHODS:
                thr = thresholds[(method, profile, int(seed))]
                fa = int(count_fa(by_seed[int(seed)][method], thr))
                benign_rows.append({
                    "block": block, "profile": profile, "method": method,
                    "seed": int(seed), "threshold": thr,
                    "false_alarms": fa, "hours": hours,
                    "fa_per_hour": fa / hours if hours else float("nan"),
                    "criterion_ok": bool(fa / hours <= TARGET) if hours else False,
                })
    benign_df = pd.DataFrame(benign_rows)
    benign_df.to_csv(out_dir / "benign_per_seed.csv", index=False)

    attack_path = Path(attack_dir) / "windows_stride50.csv"
    attack_df = pd.read_csv(attack_path)
    attack_scores = {int(s): scores_for_seed(models[int(s)]["vae"], scalers, attack_df)
                     for s in seeds}
    y = attack_df["label"].to_numpy() == 1
    kind = attack_df["final_kind"].astype(str).to_numpy()
    benign = ~y
    bhours = float(exposure_hours(attack_df.loc[benign]))
    attack_rows = []
    det_store: dict[tuple[str, int], np.ndarray] = {}
    for seed in seeds:
        for method in METHODS:
            thr = thresholds[(method, "near", int(seed))]
            det = attack_scores[int(seed)][method] >= thr
            det_store[(method, int(seed))] = det
            fa = int(det[benign].sum())
            attack_rows.append({
                "method": method, "seed": int(seed), "threshold": thr,
                "false_alarms": fa, "benign_hours": bhours,
                "fa_per_hour": fa / bhours if bhours else float("nan"),
                "recall_global": float(det[y].mean()),
                "recall_L2": float(det[y & (kind == "compromise_L2")].mean()),
                "recall_L1_sub": float(det[y & (kind == "compromise_L1_sub")].mean()),
                "n_L2": int((y & (kind == "compromise_L2")).sum()),
                "n_L1_sub": int((y & (kind == "compromise_L1_sub")).sum()),
            })
    attack_df_out = pd.DataFrame(attack_rows)
    attack_df_out.to_csv(out_dir / "attack_per_seed.csv", index=False)

    clients = attack_df["client_id"].to_numpy()
    paired_rows = []
    for method in ("vae_elbo_b03", "vae_elbo_b01"):
        for mask_name, mask in (("global", y),
                                ("L2", y & (kind == "compromise_L2")),
                                ("L1_sub", y & (kind == "compromise_L1_sub"))):
            cls = clients[mask]
            for seed in seeds:
                a = det_store[(method, int(seed))][mask].astype(float)
                b = det_store[("max_abs_z_12", int(seed))][mask].astype(float)
                d = paired_bootstrap(cls, a, b, n_boot=N_BOOT)
                paired_rows.append({"subset": mask_name, "contrast": f"{method}-max_abs_z_12",
                                    "seed": int(seed), "n": int(mask.sum()),
                                    "recall_a": float(a.mean()), "recall_b": float(b.mean()),
                                    **d})
            a_avg = np.mean([det_store[(method, s)][mask].astype(float) for s in seeds], axis=0)
            b_avg = np.mean([det_store[("max_abs_z_12", s)][mask].astype(float) for s in seeds], axis=0)
            d = paired_bootstrap(cls, a_avg, b_avg, n_boot=N_BOOT)
            paired_rows.append({"subset": mask_name, "contrast": f"{method}-max_abs_z_12",
                                "seed": -1, "n": int(mask.sum()),
                                "recall_a": float(a_avg.mean()), "recall_b": float(b_avg.mean()),
                                **d})
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(out_dir / "paired_delta.csv", index=False)

    benign_agg = benign_df.groupby(["method", "block"], as_index=False).agg(
        fa_per_hour_mean=("fa_per_hour", "mean"),
        criterion_ok_all=("criterion_ok", "all"),
    )
    attack_agg = attack_df_out.groupby("method", as_index=False).agg(
        false_alarms_mean=("false_alarms", "mean"),
        fa_per_hour_mean=("fa_per_hour", "mean"),
        recall_global=("recall_global", "mean"),
        recall_L2=("recall_L2", "mean"),
        recall_L1_sub=("recall_L1_sub", "mean"),
    )
    summary = attack_agg.merge(
        benign_agg.pivot(index="method", columns="block", values="fa_per_hour_mean").reset_index(),
        on="method", how="left")
    summary.to_csv(out_dir / "summary.csv", index=False)

    fa_ok = {}
    for method in METHODS:
        rows = benign_df[benign_df["method"] == method]
        attack_row = attack_df_out[attack_df_out["method"] == method]
        fa_ok[method] = bool(rows["criterion_ok"].all()
                             and float(attack_row["fa_per_hour"].mean()) <= TARGET)
    prim = paired_df[(paired_df["contrast"] == "vae_elbo_b03-max_abs_z_12")
                     & (paired_df["subset"] == "global") & (paired_df["seed"] == -1)].iloc[0]
    superiority = bool(fa_ok["vae_elbo_b03"]
                       and float(prim["recall_a"] - prim["recall_b"]) >= 0.05
                       and float(prim["ci95_lo"]) > 0.0)
    meta = {
        "plan": "fase1_v31_eval",
        "enmienda": 26,
        "attack_val5": str(attack_path),
        "seeds": [int(s) for s in seeds],
        "threshold_target_fa_per_hour": TARGET,
        "paired_bootstrap_resamples": N_BOOT,
        "fa_control_ok": fa_ok,
        "superiority_5pp_ci95_excludes_0": superiority,
        "summary": summary.to_dict(orient="records"),
        "paired_global_b03": prim.to_dict(),
        "n_attack": int(y.sum()),
        "n_benign": int(benign.sum()),
        "n_L2": int((y & (kind == "compromise_L2")).sum()),
        "n_L1_sub": int((y & (kind == "compromise_L1_sub")).sum()),
    }
    (out_dir / "v31_eval_summary.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[v31-eval] escrito en {out_dir}", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluacion confirmatoria v3.1")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--train-out", type=Path, default=TRAIN_OUT)
    ap.add_argument("--freeze-out", type=Path, default=FREEZE_OUT)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--attack-dir", type=Path, default=ATTACK_DIR)
    args = ap.parse_args()
    run(out_dir=args.out_dir, train_out=args.train_out,
        freeze_out=args.freeze_out, data_root=args.data_root,
        attack_dir=args.attack_dir)


if __name__ == "__main__":
    main()
