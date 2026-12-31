"""Fase 1 v2 - placebo de etiquetas sobre clientes benignos del test final.

El placebo responde a una pregunta de validez: si se etiqueta al azar un
cliente benigno como "atacante", el score del detector no debe separarlo del
resto. Un AUC medio ~0.5 indica que no hay fuga de etiqueta en el harness de
evaluacion. No es una metrica de deteccion ni se usa para ajustar el modelo.

Importante: solo se usan clientes realmente benignos (`final_kind == "benign"`),
no las ventanas benignas previas de los clientes que luego se comprometen.

Uso:
    .venv\\Scripts\\python.exe -m src.fase1_v2_placebo
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .baseline import _scaler_fit, train_ae
from .fase1_real_attack_eval import FEATURE_SETS
from .fase1_real_eval import max_abs_z
from .fase1_v2_capture import DEFAULT_OUT, FINAL_OUT
from .features import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "fase1_v2_placebo"
SEEDS = [42, 43, 44]
PLACEBO_DRAWS = 200


def placebo_aucs(scores: np.ndarray, clients: np.ndarray, seed: int,
                 draws: int = PLACEBO_DRAWS) -> list[float]:
    """AUC al etiquetar un cliente benigno al azar como pseudo-atacante."""
    rng = random.Random(seed)
    unique = sorted(set(clients.tolist()))
    if len(unique) < 2:
        return []
    out: list[float] = []
    for _ in range(draws):
        chosen = rng.choice(unique)
        y = (clients == chosen).astype(int)
        if y.sum() == 0 or y.sum() == len(y):
            continue
        out.append(float(roc_auc_score(y, scores)))
    return out


def _summary_rows(model: str, seed: int, aucs: list[float]) -> dict:
    a = np.asarray(aucs, dtype=float)
    return {
        "model": model,
        "seed": seed,
        "draws": int(len(a)),
        "auc_placebo_mean": float(a.mean()),
        "auc_placebo_std": float(a.std()),
        "auc_placebo_min": float(a.min()),
        "auc_placebo_max": float(a.max()),
        "auc_placebo_ci95_lo": float(np.percentile(a, 2.5)),
        "auc_placebo_ci95_hi": float(np.percentile(a, 97.5)),
        "frac_draws_in_045_055": float(np.mean((a >= 0.45) & (a <= 0.55))),
        "gate_ok_045_055": bool(0.45 <= a.mean() <= 0.55),
    }


def run(out_dir: Path = OUT) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(DEFAULT_OUT / "train" / "windows_stride50.csv")
    val = pd.read_csv(DEFAULT_OUT / "val" / "windows_stride50.csv")
    final = pd.read_csv(FINAL_OUT / "final_test" / "windows_stride50.csv")

    # Solo clientes que son benignos durante toda la captura. Las ventanas
    # benignas previas de un cliente comprometido no son un control valido.
    benign = final[(final["final_kind"] == "benign") & (final["label"] == 0)].copy()
    if benign.empty:
        raise ValueError("no hay ventanas de clientes benignos en final_test")
    if benign["client_id"].nunique() < 2:
        raise ValueError("el placebo necesita al menos dos clientes benignos")

    clients = benign["client_id"].to_numpy()
    rows: list[dict] = []
    draw_rows: list[dict] = []

    for seed in SEEDS:
        for fs_name, features in FEATURE_SETS.items():
            Xtr = train[features].to_numpy(dtype=float)
            Xva = val[features].to_numpy(dtype=float)
            Xbe = benign[features].to_numpy(dtype=float)
            mean, std = _scaler_fit(Xtr)
            std = np.where(std < 1e-8, 1.0, std)
            Ztr = (Xtr - mean) / std
            Zva = (Xva - mean) / std
            Zbe = (Xbe - mean) / std
            model = train_ae(Ztr, Zva, seed)
            scores = np.mean((Zbe - model.predict(Zbe, verbose=0)) ** 2, axis=1)
            aucs = placebo_aucs(scores, clients, seed)
            rows.append(_summary_rows(fs_name, seed, aucs))
            # Guardar solo el resumen por sorteo para no inflar el CSV con 200x6.
            for i, auc in enumerate(aucs):
                draw_rows.append({
                    "model": fs_name, "seed": seed, "draw": i,
                    "auc": float(auc),
                })

        # Regla max|z| con las 12 features; no entrena, se repite por semilla
        # para mantener el mismo formato que el resto de evaluaciones.
        Xtr = train[list(FEATURE_NAMES)].to_numpy(dtype=float)
        Xbe = benign[list(FEATURE_NAMES)].to_numpy(dtype=float)
        mean, std = _scaler_fit(Xtr)
        std = np.where(std < 1e-8, 1.0, std)
        scores = max_abs_z(Xbe, mean, std)
        aucs = placebo_aucs(scores, clients, seed)
        rows.append(_summary_rows("max_abs_z_12", seed, aucs))
        for i, auc in enumerate(aucs):
            draw_rows.append({
                "model": "max_abs_z_12", "seed": seed, "draw": i,
                "auc": float(auc),
            })

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(out_dir / "placebo_per_seed.csv", index=False)
    pd.DataFrame(draw_rows).to_csv(out_dir / "placebo_draws.csv", index=False)

    agg = per_seed.groupby("model").agg(
        auc_placebo_mean=("auc_placebo_mean", "mean"),
        auc_placebo_mean_min=("auc_placebo_mean", "min"),
        auc_placebo_mean_max=("auc_placebo_mean", "max"),
        auc_placebo_ci95_lo=("auc_placebo_ci95_lo", "min"),
        auc_placebo_ci95_hi=("auc_placebo_ci95_hi", "max"),
        frac_draws_in_045_055=("frac_draws_in_045_055", "mean"),
        gate_ok_045_055=("gate_ok_045_055", "all"),
        n_seeds=("seed", "count"),
    ).reset_index()
    agg.to_csv(out_dir / "placebo_summary.csv", index=False)

    summary = {
        "plan": "fase1_v2_placebo",
        "scope": "test final v2, solo clientes benignos (final_kind == benign)",
        "n_benign_windows": int(len(benign)),
        "n_benign_clients": int(benign["client_id"].nunique()),
        "draws_per_model_seed": PLACEBO_DRAWS,
        "seeds": SEEDS,
        "gate": "AUC placebo medio en [0.45, 0.55]",
        "summary": agg.to_dict(orient="records"),
        "per_seed": per_seed.to_dict(orient="records"),
    }
    (out_dir / "placebo_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    print(json.dumps(run(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
