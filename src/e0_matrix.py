"""Fase 1 — E0: matriz ataque x feature.

Verifica, antes de generar datos del testbed, que cada familia de ataque
mueve al menos una de las 12 features congeladas y documenta que ataques
planificados son observables por AE-MQTT (y cuales quedan fuera de su
alcance y deben cubrirse con ACL/reglas).

Criterio preregistrado (docs/FASE1_PROTOCOLO.md, seccion 8):
    una feature "se mueve" para una familia si
    |Cliff's delta| >= 0.33  O  >= 5 % de ventanas de ataque fuera del
    soporte benigno train p0.5-p99.5.

Uso:
    .venv\\Scripts\\python.exe -m src.e0_matrix
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from .baseline import ATTACK_TYPES, DATA, OUT, make_grouped_split
from .features import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]

SUPPORT_LOW_PCT = 0.5
SUPPORT_HIGH_PCT = 99.5
CLIFF_DELTA_MIN = 0.33
OUTSIDE_SUPPORT_MIN = 0.05

# Cobertura planificada de las familias del testbed por las 12 features.
# Se fija a partir del contrato de src/features.py (sin mirar resultados).
PLANNED_ATTACK_COVERAGE = [
    {
        "family": "flooding_publish",
        "description": "PUBLISH de alta tasa dentro de topicos permitidos",
        "features_expected": "publish_rate,inter_arrival_mean_ms,inter_arrival_std_ms",
        "ae_scope": "principal",
        "decision": "AE-MQTT (deteccion por timing/tasa), no asumir superioridad",
    },
    {
        "family": "compromised_device_mimic",
        "description": "Dispositivo comprometido publica dentro de su ACL con topico/payload/ritmo benignos",
        "features_expected": "publish_rate,inter_arrival_mean_ms,inter_arrival_std_ms,distinct_topics,topic_entropy,qos_mean,retain_ratio,payload_len_mean,payload_len_std",
        "ae_scope": "principal",
        "decision": "AE-MQTT (aprendizaje multivariable; mimetismo L1/L2)",
    },
    {
        "family": "unauthorized_subscribe_hijack",
        "description": "SUBSCRIBE a topicos ajenos o intento de secuestro de topico",
        "features_expected": "subscribe_rate",
        "ae_scope": "parcial",
        "decision": "AE-MQTT solo si subscribe_rate se mueve; si no, ACL/reglas",
    },
    {
        "family": "session_anomaly_auth",
        "description": "CONNECT/DISCONNECT repetidos, auth_fail, denegaciones ACL",
        "features_expected": "",
        "ae_scope": "no observable",
        "decision": "Fuera del AE: ACL/reglas + log del broker (arquitectura hibrida)",
    },
]


def cliff_delta(attack: np.ndarray, benign: np.ndarray) -> float:
    """Cliff's delta con signo (>0 si ataque tiende a valores mayores)."""
    attack = np.asarray(attack, dtype=float)
    benign = np.asarray(benign, dtype=float)
    if len(attack) == 0 or len(benign) == 0:
        return float("nan")
    u = mannwhitneyu(attack, benign, alternative="two-sided").statistic
    return float(2.0 * u / (len(attack) * len(benign)) - 1.0)


def outside_support_fraction(values: np.ndarray, low: float, high: float) -> float:
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return float("nan")
    return float(((values < low) | (values > high)).mean())


def feature_row(benign: np.ndarray, attack: np.ndarray, feature: str) -> dict:
    benign = np.asarray(benign, dtype=float)
    attack = np.asarray(attack, dtype=float)
    low = float(np.percentile(benign, SUPPORT_LOW_PCT))
    high = float(np.percentile(benign, SUPPORT_HIGH_PCT))
    outside = outside_support_fraction(attack, low, high)
    delta = cliff_delta(attack, benign)
    ben_std = float(np.std(benign))
    med_shift = (float(np.median(attack)) - float(np.median(benign))) / ben_std if ben_std > 0 else float("nan")
    moves = bool(abs(delta) >= CLIFF_DELTA_MIN or outside >= OUTSIDE_SUPPORT_MIN)
    return {
        "feature": feature,
        "n_benign": int(len(benign)),
        "n_attack": int(len(attack)),
        "benign_median": float(np.median(benign)),
        "benign_std": ben_std,
        "support_low_p0.5": low,
        "support_high_p99.5": high,
        "attack_median": float(np.median(attack)),
        "attack_p5": float(np.percentile(attack, 5)),
        "attack_p95": float(np.percentile(attack, 95)),
        "median_shift_std": med_shift,
        "cliff_delta": delta,
        "outside_support_frac": outside,
        "moves_feature": moves,
    }


def build_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    grouped, _ = make_grouped_split(df)
    benign = grouped[(grouped["split"] == "train") & (grouped["label"] == 0)]
    rows = []
    for family in ATTACK_TYPES:
        att = df[df["attack_type"] == family]
        for feature in FEATURE_NAMES:
            row = {"attack_type": family}
            row.update(feature_row(benign[feature], att[feature], feature))
            rows.append(row)
    matrix = pd.DataFrame(rows)

    summary_families = []
    for family in ATTACK_TYPES:
        m = matrix[matrix["attack_type"] == family]
        moved = m[m["moves_feature"]]["feature"].tolist()
        summary_families.append({
            "attack_type": family,
            "n_windows": int(m["n_attack"].iloc[0]),
            "n_features_moved": len(moved),
            "moved_features": moved,
            "moves_any_feature": len(moved) > 0,
            "single_feature_only": len(moved) == 1,
            "max_abs_cliff_delta": float(m["cliff_delta"].abs().max()),
            "max_outside_support_frac": float(m["outside_support_frac"].max()),
        })

    summary = {
        "reference": "grouped split train benigno (make_grouped_split)",
        "criterion": {
            "cliff_delta_min": CLIFF_DELTA_MIN,
            "outside_support_min": OUTSIDE_SUPPORT_MIN,
            "support_pct": [SUPPORT_LOW_PCT, SUPPORT_HIGH_PCT],
            "expression": "|Cliff's delta| >= 0.33 OR outside support frac >= 0.05",
        },
        "features": list(FEATURE_NAMES),
        "families": summary_families,
        "all_families_move_any_feature": all(f["moves_any_feature"] for f in summary_families),
        "planned_coverage": PLANNED_ATTACK_COVERAGE,
    }
    return matrix, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="E0: matriz ataque x feature")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    matrix, summary = build_matrix(df)
    args.out.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(args.out / "fase1_e0_attack_feature_matrix.csv", index=False)
    pd.DataFrame(PLANNED_ATTACK_COVERAGE).to_csv(
        args.out / "fase1_e0_planned_coverage.csv", index=False)
    (args.out / "fase1_e0_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    for f in summary["families"]:
        print(
            f"E0 {f['attack_type']}: n={f['n_windows']} "
            f"moves={f['n_features_moved']}/12 "
            f"max|delta|={f['max_abs_cliff_delta']:.3f} "
            f"max_outside={f['max_outside_support_frac']:.3f} "
            f"features={','.join(f['moved_features'])}")
    print("E0 todas las familias mueven >=1 feature:",
          summary["all_families_move_any_feature"])


if __name__ == "__main__":
    main()
