"""Sonda exploratoria de features v2 derivadas del tap crudo (Enmienda 32).

No sustituye el contrato de 12 features ni se usa para afirmar nada: sirve
para medir si las features por topico anaden senal sobre el banco quemado
`attack_val5`. La referencia de topics por cliente se toma de la primera
ventana (warmup), de modo que `novel_topic_share` mide topics no vistos.

Hallazgo esperado y documentado en el protocolo: en este generador benigno
`lambda=0` (ningun cliente benigno cambia de topics), asi que las features de
novedad separan L2/L1 de forma trivial y no son defendibles como detector
general; las features por topico estaticas apenas mueven el resultado. Se
requiere una captura v4 con churn benigno real antes de preregistrar nada.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_NAMES, WINDOW_SIZE, compute_features, parse_envelope
from .fase1_pilot import tap_to_envelopes
from .fase1_v2_capture import DEFAULT_OUT

ROOT = Path(__file__).resolve().parents[1]
ATTACK4 = ROOT / "out" / "fase1_v3_attack_val4" / "final_test"
ATTACK5 = ROOT / "out" / "fase1_v3_attack_val5" / "final_test"
OUT = ROOT / "out" / "fase1_v32_features_v2"

V2_FEATURES: tuple[str, ...] = (
    "dominant_topic_share",
    "topic_switch_rate",
    "topic_run_mean",
    "payload_std_within_topics",
    "qos_std_within_topics",
    "per_topic_rate_max",
    "per_topic_rate_std",
    "novel_topic_share",
    "subscribe_novel_share",
)
STATIC_V2 = V2_FEATURES[:7]
NOVELTY_V2 = V2_FEATURES[7:]
TARGET_FPRS = (0.0, 0.005)


def _mean_std_within(groups: dict[str, list[float]]) -> float:
    vals = [float(np.std(v)) for v in groups.values() if len(v) >= 2]
    return float(np.mean(vals)) if vals else 0.0


def window_v2_features(win: list[dict], ref_topics: set[str]) -> np.ndarray:
    """Calcula las 9 features v2 de una ventana de 50 sobres."""
    pubs = [e for e in win if e.get("session_event") == "publish"]
    subs = [e for e in win if e.get("session_event") == "subscribe"]
    n = len(pubs)
    if n == 0:
        return np.zeros(len(V2_FEATURES), dtype=float)
    topics = [str(e["topic"]) for e in pubs]
    counts = Counter(topics)
    values = list(counts.values())
    dominant = max(values) / n
    runs = 1
    for a, b in zip(topics[:-1], topics[1:]):
        if a != b:
            runs += 1
    switch = (runs - 1) / (n - 1) if n > 1 else 0.0
    run_mean = n / runs

    payload_by: dict[str, list[float]] = {}
    qos_by: dict[str, list[float]] = {}
    for e in pubs:
        topic = str(e["topic"])
        payload_by.setdefault(topic, []).append(float(e["payload_len"]))
        qos_by.setdefault(topic, []).append(float(e["qos"]))
    span_ms = max(float(win[-1]["ts"]) - float(win[0]["ts"]), 1.0)
    duration_s = span_ms / 1000.0
    rates = [c / duration_s for c in values]
    novel_share = (sum(1 for t in topics if t not in ref_topics) / n)
    sub_novel = (
        sum(1 for e in subs if str(e["topic"]) not in ref_topics) / len(subs)
        if subs else 0.0
    )
    return np.asarray([
        dominant,
        switch,
        run_mean,
        _mean_std_within(payload_by),
        _mean_std_within(qos_by),
        max(rates),
        float(np.std(rates)),
        novel_share,
        sub_novel,
    ], dtype=float)


def _load_tap(path: Path) -> list[dict]:
    events: list[dict] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                events.append(json.loads(line))
    if not events:
        raise ValueError(f"tap vacio: {path}")
    return events


def load_block_v2(block_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Lee tap+windows y devuelve las features v2 con paridad de las 12 base."""
    block_dir = Path(block_dir)
    windows = pd.read_csv(block_dir / "windows_stride50.csv").reset_index(drop=True)
    envelopes = tap_to_envelopes(_load_tap(block_dir / "tap_events.jsonl"))
    by_client: dict[str, list[dict]] = {}
    for env in envelopes:
        by_client.setdefault(str(env["source_client"]), []).append(env)
    expected = [
        (str(r.client_id), int(r.window_start_ms), int(r.window_end_ms))
        for r in windows.itertuples(index=False)
    ]
    if len(set(expected)) != len(expected):
        raise ValueError("claves de ventana duplicadas")
    built: dict[tuple[str, int, int], tuple[list[dict], np.ndarray]] = {}
    for cid, envs in by_client.items():
        envs = sorted(envs, key=lambda e: float(e["ts"]))
        for i in range(WINDOW_SIZE - 1, len(envs), WINDOW_SIZE):
            start = i - (WINDOW_SIZE - 1)
            win = envs[start:i + 1]
            base = np.asarray(compute_features(
                [parse_envelope(e) for e in win]), dtype=float)
            key = (cid, int(win[0]["ts"]), int(win[-1]["ts"]))
            built[key] = (win, base)
    missing = [k for k in expected if k not in built]
    extra = [k for k in built if k not in set(expected)]
    if missing or extra:
        raise ValueError(
            f"{block_dir.name}: desalineacion tap/windows faltan={len(missing)} "
            f"extra={len(extra)}")
    wins: list[list[dict]] = []
    max_parity = 0.0
    for idx, key in enumerate(expected):
        win, base = built[key]
        exp = windows.loc[idx, list(FEATURE_NAMES)].to_numpy(float)
        max_parity = max(max_parity, float(np.max(np.abs(base - exp))))
        wins.append(win)
    if max_parity > 1e-9:
        raise ValueError(f"{block_dir.name}: paridad base fallida {max_parity}")
    ref: dict[str, set[str]] = {}
    for cid, win in zip(windows["client_id"].astype(str), wins):
        if cid not in ref:
            ref[cid] = {
                str(e["topic"]) for e in win
                if e.get("session_event") == "publish"
            }
    rows = [
        window_v2_features(win, ref[cid])
        for win, cid in zip(wins, windows["client_id"].astype(str))
    ]
    v2 = pd.DataFrame(rows, columns=list(V2_FEATURES))
    out = pd.concat([windows, v2], axis=1)
    info = {
        "block": str(block_dir),
        "n_windows": int(len(out)),
        "n_clients": int(out["client_id"].nunique()),
        "base_parity_max_diff": float(max_parity),
    }
    return out, info


def _eval(df: pd.DataFrame, score: np.ndarray, threshold: float) -> dict[str, Any]:
    y = df["label"].to_numpy() == 1
    benign = ~y
    kind = df["final_kind"].astype(str).to_numpy()
    det = np.asarray(score, dtype=float) > float(threshold)
    l2 = y & (kind == "compromise_L2")
    l1 = y & (kind == "compromise_L1_sub")
    return {
        "false_alarms": int(det[benign].sum()),
        "benign_windows": int(benign.sum()),
        "recall_global": float(det[y].mean()) if y.any() else float("nan"),
        "recall_L2": float(det[l2].mean()) if l2.any() else float("nan"),
        "recall_L1_sub": float(det[l1].mean()) if l1.any() else float("nan"),
    }


def _mahalanobis_scores(train: np.ndarray, test: np.ndarray) -> np.ndarray:
    sc = StandardScaler().fit(train)
    zb = sc.transform(train)
    zt = sc.transform(test)
    cov = np.cov(zb, rowvar=False) + 1e-3 * np.eye(zb.shape[1])
    inv = np.linalg.pinv(cov)
    return np.einsum("ij,jk,ik->i", zt, inv, zt)


def _gmm8_scores(train: np.ndarray, test: np.ndarray) -> np.ndarray:
    sc = StandardScaler().fit(train)
    model = GaussianMixture(n_components=8, covariance_type="diag",
                            reg_covar=1e-3, random_state=42)
    model.fit(sc.transform(train))
    return -model.score_samples(sc.transform(test))


def probe(train_dir: Path, attack5_dir: Path, val5_dir: Path,
          out_dir: Path) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train, info_tr = load_block_v2(train_dir)
    a5, info_a5 = load_block_v2(attack5_dir)
    v5, info_v5 = load_block_v2(val5_dir)
    y = a5["label"].to_numpy() == 1
    b = ~y
    rows: list[dict[str, Any]] = []
    feature_sets = {
        "base12": list(FEATURE_NAMES),
        "base12_plus_static7": list(FEATURE_NAMES) + list(STATIC_V2),
        "base12_plus_all9": list(FEATURE_NAMES) + list(V2_FEATURES),
    }
    for fset, cols in feature_sets.items():
        Xtr = train[cols].to_numpy(float)
        Xa5 = a5[cols].to_numpy(float)
        for model_name, fn in (("mahalanobis", _mahalanobis_scores),
                               ("gmm8", _gmm8_scores)):
            s = fn(Xtr, Xa5)
            for fpr in TARGET_FPRS:
                ben = s[b]
                thr = float(ben.max()) if fpr == 0.0 else float(
                    np.quantile(ben, 1.0 - fpr))
                rows.append({
                    "feature_set": fset, "model": model_name,
                    "target_fpr": fpr, "threshold": thr,
                    **_eval(a5, s, thr),
                })
    for name in NOVELTY_V2:
        s = a5[name].to_numpy(float)
        for fpr in TARGET_FPRS:
            ben = s[b]
            thr = float(ben.max()) if fpr == 0.0 else float(
                np.quantile(ben, 1.0 - fpr))
            rows.append({
                "feature_set": "rule_" + name, "model": "single_feature",
                "target_fpr": fpr, "threshold": thr,
                **_eval(a5, s, thr),
            })
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "summary.csv", index=False)
    means = a5.groupby("final_kind", dropna=False)[
        ["distinct_topics", *V2_FEATURES]].mean().reset_index()
    means.to_csv(out_dir / "feature_means_by_kind.csv", index=False)
    v5_novel = v5["novel_topic_share"].to_numpy(float)
    meta = {
        "plan": "fase1_v32_features_v2",
        "enmienda": 32,
        "scope": ("exploratorio sobre datos quemados attack_val5/val5_near; "
                  "novelty es artefacto del generador benigno lambda=0; "
                  "no confirmatorio"),
        "blocks": [info_tr, info_a5, info_v5],
        "val5_near_novel_topic_share_max": float(v5_novel.max()),
        "val5_near_frac_windows_novel_gt0": float((v5_novel > 0).mean()),
        "summary": summary.to_dict(orient="records"),
    }
    (out_dir / "probe_summary.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[v32-v2] escrito en {out_dir}; filas={len(summary)}", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Sonda features v2 Enmienda 32")
    ap.add_argument("--train-dir", type=Path,
                    default=Path(DEFAULT_OUT) / "train")
    ap.add_argument("--attack5-dir", type=Path, default=ATTACK5)
    ap.add_argument("--val5-dir", type=Path,
                    default=Path(DEFAULT_OUT) / "val5_near")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args()
    probe(args.train_dir, args.attack5_dir, args.val5_dir, args.out_dir)


if __name__ == "__main__":
    main()
