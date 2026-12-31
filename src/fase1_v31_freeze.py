"""Congela el candidato v3.1 elegido en desarrollo: VAE v3 + score beta=0.3.

No reentrena. El modelo es el VAE v3 de `out/fase1_v3_train/models/vae_seed*.keras`
(trained beta=0.1, latent 8) y el score seleccionado es
`mse + 0.3*KL` con z=mu. Los umbrales se toman de la sonda de scores, que los
calibro en los pools benignos fijos; este script solo los congela en un CSV
compatible con la evaluacion.

Cualquier evaluacion posterior de este candidato debe ser en captura nueva:
`attack_val4` ya se uso para elegirlo y queda como desarrollo.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "out" / "fase1_v3_score_probe" / "score_probe_per_seed.csv"
OUT = ROOT / "out" / "fase1_v31_freeze"
SELECTED_SCORE = "elbo_b03"


def run(out_dir: Path = OUT, probe_csv: Path = PROBE) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(probe_csv)
    sel = df[df["score"] == SELECTED_SCORE].copy()
    if sel.empty:
        raise ValueError(f"no hay filas para {SELECTED_SCORE}")
    rows = []
    for r in sel.itertuples(index=False):
        near_thr = getattr(r, "threshold_near", float("nan"))
        shift_thr = getattr(r, "threshold_shift", float("nan"))
        if pd.notna(near_thr):
            rows.append({
                "method": "vae_elbo_b03", "model": "vae_v3_latent8",
                "seed": int(r.seed), "calibration_profile": "near",
                "target_fa_per_hour": 1.0, "threshold": float(near_thr),
            })
        if pd.notna(shift_thr):
            rows.append({
                "method": "vae_elbo_b03", "model": "vae_v3_latent8",
                "seed": int(r.seed), "calibration_profile": "shift",
                "target_fa_per_hour": 1.0, "threshold": float(shift_thr),
            })
    thresholds = pd.DataFrame(rows)
    thresholds.to_csv(out_dir / "tau_selected_per_seed.csv", index=False)
    meta = {
        "plan": "fase1_v31_freeze",
        "enmienda": 23,
        "candidate": {
            "name": "vae_elbo_b03",
            "model": "vae_v3_latent8 (out/fase1_v3_train/models/vae_seed*.keras)",
            "trained_beta": 0.1,
            "score": "MSE + 0.3*KL con z=mu",
            "selected_on": "attack_val4 quemado, solo desarrollo; requiere captura nueva",
        },
        "thresholds": thresholds.to_dict(orient="records"),
        "notes": [
            "no se reentrena ni se recalibra; umbrales de score_probe (pools benignos Enmienda 20)",
            "ataque_val4 y val4_* quedan como desarrollo, no confirmatorios",
        ],
    }
    (out_dir / "selected_candidate.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[v31-freeze] escrito en {out_dir}", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Congelar candidato VAE v3.1")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--probe-csv", type=Path, default=PROBE)
    args = ap.parse_args()
    run(out_dir=args.out_dir, probe_csv=args.probe_csv)


if __name__ == "__main__":
    main()
