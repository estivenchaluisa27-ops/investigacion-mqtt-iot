"""Auditoria de factibilidad de validacion externa MQTTEEB-D (Enmienda 25).

Comprueba si el contrato de 12 features de MQTT-STF puede reproducirse
desde las columnas de MQTTEEB-D. Si no, documenta exactamente que features
faltan y por que no es valido un zero-shot ni una recalibracion de tau.
No entrena ni evalua ataques de forma encubierta.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .features import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = ROOT / "data" / "raw" / "mqtteeb_d" / "MQTTEEB-D_cleaned_data.csv"
OUT = ROOT / "out" / "fase1_v3_external_audit"

FEATURE_MAP: dict[str, dict[str, str]] = {
    "publish_rate": {
        "status": "missing",
        "reason": "no hay client_id ni tipo de paquete PUBLISH fiable por ventana",
    },
    "subscribe_rate": {
        "status": "missing",
        "reason": "no hay columna de SUBSCRIBE/topics; mqtt_hdrflags no es un contrato estable",
    },
    "inter_arrival_mean_ms": {
        "status": "derivable",
        "reason": "diferencias de timestamp; tcp_time_delta duplica timestamp absoluto",
    },
    "inter_arrival_std_ms": {
        "status": "derivable",
        "reason": "diferencias de timestamp",
    },
    "topic_len_mean": {"status": "missing", "reason": "no existe columna topic"},
    "topic_depth_mean": {"status": "missing", "reason": "no existe columna topic"},
    "distinct_topics": {"status": "missing", "reason": "no existe columna topic"},
    "topic_entropy": {"status": "missing", "reason": "no existe columna topic"},
    "qos_mean": {"status": "present", "reason": "columna mqtt_qos"},
    "retain_ratio": {"status": "missing", "reason": "sin columna retain fiable"},
    "payload_len_mean": {
        "status": "missing",
        "reason": "tcp_len incluye cabeceras; mqtt_msg es un entero sin longitud de payload",
    },
    "payload_len_std": {
        "status": "missing",
        "reason": "mismo problema que payload_len_mean",
    },
}


def audit(csv_path: Path = DEFAULT_CSV) -> tuple[dict[str, Any], pd.DataFrame]:
    df = pd.read_csv(csv_path, low_memory=False)
    labels = df["label"].astype(str).value_counts().to_dict()
    columns = list(df.columns)
    mapping_rows = []
    for feature in FEATURE_NAMES:
        info = FEATURE_MAP[feature]
        mapping_rows.append({"feature": feature, **info})
    mapping = pd.DataFrame(mapping_rows)

    t = df["timestamp"].to_numpy(float)
    dt = df["tcp_time_delta"].to_numpy(float)
    finite = np.isfinite(t) & np.isfinite(dt)
    exact_equal = float(np.mean(np.isclose(t[finite], dt[finite],
                                            rtol=0.0, atol=1e-12))) if finite.any() else float("nan")
    corr = float(np.corrcoef(t[finite], dt[finite])[0, 1]) if finite.sum() > 1 else float("nan")

    counts = mapping["status"].value_counts().to_dict()
    metadata = {
        "plan": "fase1_v3_external_audit",
        "enmienda": 25,
        "dataset": "MQTTEEB-D",
        "source": "https://data.mendeley.com/datasets/jfttfjn6tr/1",
        "doi": "10.17632/jfttfjn6tr.1",
        "license": "CC BY 4.0",
        "csv": str(csv_path),
        "rows": int(len(df)),
        "columns": columns,
        "label_distribution": {str(k): int(v) for k, v in labels.items()},
        "n_features_required": len(FEATURE_NAMES),
        "feature_status_counts": {str(k): int(v) for k, v in counts.items()},
        "feature_map": mapping_rows,
        "tcp_time_delta_equals_timestamp_frac": exact_equal,
        "tcp_time_delta_timestamp_corr": corr,
        "zero_shot_valid": False,
        "tau_recalibration_valid": False,
        "verdict": (
            "No es posible reproducir el contrato de 12 features: faltan topic, "
            "client_id, tipo PUBLISH/SUBSCRIBE y retain; solo qos_mean esta "
            "presente y dos features de inter-arribo son derivables. Un zero-shot "
            "o recalibrar tau sobre features imputadas no seria una validacion "
            "externa valida del modelo desplegado."
        ),
        "what_would_be_needed": [
            "captura externa con tap MQTT que emita el sobre de 7 campos del contrato",
            "o un adaptador de features explicitamente nuevo, con reentrenamiento y "
            "preregistro, que no equivaldria al mismo modelo",
        ],
    }
    return metadata, mapping


def run(out_dir: Path = OUT, csv_path: Path = DEFAULT_CSV) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata, mapping = audit(csv_path)
    mapping.to_csv(out_dir / "feature_map.csv", index=False)
    (out_dir / "mqtteeb_d_audit.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[external-audit] escrito en {out_dir}", flush=True)
    return metadata


def main() -> None:
    ap = argparse.ArgumentParser(description="Auditoria MQTTEEB-D")
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args()
    run(out_dir=args.out_dir, csv_path=args.csv)


if __name__ == "__main__":
    main()
