"""Fase 1 v3.4 - evaluacion de bloques nuevos de Enmienda 34.

Usa el modelo Mahalanobis/CUSUM y los umbrales CONGELADOS de Enmienda 33
(near 206.8743, shift 190111.7815; seed 42, target 1 FA/h). No recalibra con
val7_near/val7_shift/attack_val6. Reporta CUSUM solo, regla ACL sola, hibrido
OR, y regla simple distinct_topics >= 4 a igualdad de datos.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from .fase1_tau_protocol import exposure_hours
from .fase1_v2_capture import DEFAULT_OUT as V2_ROOT
from .fase1_v3_data import read_block_windows
from .fase1_v33_hybrid_cusum import (
    OUT as V33_OUT,
    evaluate_hybrid,
    evaluate_scores,
    fit_mahalanobis_model,
    load_tap_events,
    rule_alarms_from_events,
    score_cusum,
)

ROOT = Path(__file__).resolve().parents[1]
CAPTURE_ROOT = ROOT / "out" / "fase1_v34_capture"
OUT = ROOT / "out" / "fase1_v34_eval"
FROZEN_FALLBACK = {"near": 206.8743, "shift": 190111.7815}
PRIMARY_TARGET = 1.0
TOPIC_RULE_THRESHOLD = 4


def frozen_thresholds() -> dict[str, float]:
    path = V33_OUT / "thresholds.csv"
    if path.exists():
        df = pd.read_csv(path)
        sel = df[(df["target_fa_per_hour"] == PRIMARY_TARGET)
                 & (df["bootstrap_seed"] == 42)]
        got = {str(r["profile"]): float(r["threshold"])
               for _, r in sel.iterrows()}
        if {"near", "shift"} <= set(got):
            return {p: got[p] for p in ("near", "shift")}
    return dict(FROZEN_FALLBACK)


def topic_rule_alarms(df: pd.DataFrame,
                      threshold: int = TOPIC_RULE_THRESHOLD) -> pd.Series:
    return df["distinct_topics"].astype(float) >= float(threshold)


def _fa_per_hour(metrics: dict[str, Any], benign_hours: float) -> float:
    return (float(metrics["false_alarms"]) / benign_hours
            if benign_hours > 0 else float("nan"))


def evaluate_block(df: pd.DataFrame, model: dict[str, Any], threshold: float,
                   tap_path: Path | None = None) -> dict[str, Any]:
    labels = df["label"].to_numpy() == 0
    benign_hours = exposure_hours(df.loc[labels]) if labels.any() else 0.0
    cusum = score_cusum(df, model)
    rule = None
    if tap_path is not None and Path(tap_path).exists():
        rule = rule_alarms_from_events(load_tap_events(Path(tap_path)), df)
    methods: dict[str, Any] = {}
    hyb = evaluate_hybrid(df, cusum, threshold, rule)
    for name, res in hyb.items():
        res["fa_per_hour"] = _fa_per_hour(res, benign_hours)
        methods[name] = res
    topic_alarm = topic_rule_alarms(df).to_numpy()
    topic_res = evaluate_scores(df, topic_alarm.astype(float), 0.5)
    topic_res["fa_per_hour"] = _fa_per_hour(topic_res, benign_hours)
    methods["distinct_topics_ge4"] = topic_res
    return {
        "threshold": float(threshold),
        "benign_hours": float(benign_hours),
        "windows": int(len(df)),
        "benign_windows": int(labels.sum()),
        "attack_windows": int((~labels).sum()),
        "methods": methods,
    }


def run(out_dir: Path = OUT, capture_root: Path = CAPTURE_ROOT) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train = read_block_windows("train", V2_ROOT)
    model = fit_mahalanobis_model(train)
    thrs = frozen_thresholds()
    blocks: dict[str, Any] = {}
    for block, profile in (("val7_near", "near"), ("val7_shift", "shift")):
        df = read_block_windows(block, capture_root)
        blocks[block] = evaluate_block(df, model, thrs[profile],
                                       capture_root / block / "tap_events.jsonl")
    attack_root = capture_root / "attack_val6"
    attack = pd.read_csv(attack_root / "windows_stride50.csv")
    blocks["attack_val6"] = evaluate_block(
        attack, model, thrs["near"], attack_root / "tap_events.jsonl")
    blocks["attack_val6_shift_threshold"] = evaluate_block(
        attack, model, thrs["shift"], attack_root / "tap_events.jsonl")
    summary = {
        "plan": "fase1_v34_eval",
        "enmienda": 34,
        "thresholds_frozen_from_enmienda33": thrs,
        "topic_rule": f"distinct_topics >= {TOPIC_RULE_THRESHOLD}",
        "blocks": blocks,
        "note": ("Evaluacion congelada de bloques nuevos; no se usa attack_val4, "
                 "attack_val5 ni val5_*; sin reajuste de umbral."),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[v34-eval] escrito en {out_dir}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluacion Enmienda 34")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--capture-root", type=Path, default=CAPTURE_ROOT)
    args = ap.parse_args()
    run(out_dir=args.out_dir, capture_root=args.capture_root)


if __name__ == "__main__":
    main()
