"""Fase 1 v3.6 - E2 evaluacion exploratoria de la escalera L2 (`attack_val7`).

Implementa el analisis congelado en Enmienda 36:
1. Reconstruye ventanas desde el tap con las 12 features base, las 31
   extendidas canonizadas y las 3 de artefacto (control).
2. Marca `post_change` como ventanas cuyo inicio es posterior al publish 1200
   de cada cliente (instante de cambio congelado del generador v3.5).
3. Para cada variante (`L2-0`, `L2-seq`, `L2-cond`, `L2-drift`,
   `L2-takeover`): AUC univariada con bootstrap por cliente, HGB GroupKFold
   por cliente out-of-fold, y control de artefacto.
4. Calibra umbrales a 1 FA/h sobre las ventanas benignas de `attack_val7`
   (cluster bootstrap B=400) para un conjunto congelado de scores y reporta
   FA/h y recall por variante.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .fase1_tau_protocol import (
    count_fa,
    exposure_hours,
    threshold_cluster_bootstrap,
)
from .fase1_v35_tap_audit import (
    ALL_FEATURE_NAMES,
    ARTIFACT_FEATURE_NAMES,
    EXTENDED_FEATURE_NAMES,
    _auc_bootstrap,
    _rank_auc,
    artifact_features,
    canonicalize_envelopes,
    extended_features,
    fitted_baseline_scores,
)
from .fase1_v33_hybrid_cusum import load_tap_events
from .features import FEATURE_NAMES, WINDOW_SIZE, compute_features, parse_envelope

ROOT = Path(__file__).resolve().parents[1]
CAPTURE_ROOT = ROOT / "out" / "fase1_v35_capture"
OUT = ROOT / "out" / "fase1_v36_ladder_eval"
CHANGE_PUBLISH_INDEX = 1200
VARIANTS = ("L2-0", "L2-seq", "L2-cond", "L2-drift", "L2-takeover")
TARGET_FA_PER_HOUR = 1.0
CAL_SCORES = ("mahalanobis_12", "cusum_12", "qos_mean",
              "inter_arrival_autocorr1", "qos_transition_rate", "topic_gini")
HGB_FEATURE_SETS = {
    "base_12": list(FEATURE_NAMES),
    "extended_31": list(EXTENDED_FEATURE_NAMES),
    "base_plus_extended": list(FEATURE_NAMES) + list(EXTENDED_FEATURE_NAMES),
    "artifact_3": list(ARTIFACT_FEATURE_NAMES),
}
N_BOOT_AUC = 200
N_BOOT_TAU = 400


def _client_slices(events: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    from .fase1_pilot import tap_to_envelopes
    by_client: dict[str, list[dict[str, Any]]] = {}
    for env in tap_to_envelopes(events):
        by_client.setdefault(str(env["source_client"]), []).append(env)
    for cid in list(by_client):
        by_client[cid] = sorted(by_client[cid], key=lambda e: float(e["ts"]))
    return by_client


def _change_ts(client_envs: list[dict[str, Any]]) -> float | None:
    pubs = [float(e["ts"]) for e in client_envs
            if e.get("session_event") == "publish"]
    if len(pubs) <= CHANGE_PUBLISH_INDEX:
        return None
    return pubs[CHANGE_PUBLISH_INDEX]


def build_ladder_frame(attack_root: Path, manifest_path: Path) -> tuple[pd.DataFrame, float]:
    windows = pd.read_csv(Path(attack_root) / "windows_stride50.csv")
    events = load_tap_events(Path(attack_root) / "tap_events.jsonl")
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    meta = {str(p["client_id"]): p for p in manifest["profiles"]}
    by_client = _client_slices(events)

    expected_keys = [
        (str(row.client_id), round(float(row.window_start_ms), 6),
         round(float(row.window_end_ms), 6))
        for row in windows.itertuples(index=False)
    ]
    if len(set(expected_keys)) != len(expected_keys):
        raise ValueError("claves de ventana duplicadas")

    slices: dict[tuple[str, float, float], tuple[list[dict[str, Any]], int]] = {}
    for cid in sorted(by_client):
        envs = by_client[cid]
        w_idx = 0
        for start in range(0, len(envs) - WINDOW_SIZE + 1, WINDOW_SIZE):
            win = envs[start:start + WINDOW_SIZE]
            if len(win) != WINDOW_SIZE:
                continue
            key = (str(cid), round(float(win[0]["ts"]), 6),
                   round(float(win[-1]["ts"]), 6))
            slices[key] = (win, w_idx)
            w_idx += 1

    missing = [k for k in expected_keys if k not in slices]
    extra = [k for k in slices if k not in set(expected_keys)]
    if missing or extra:
        raise ValueError(
            f"desalineacion tap/windows: faltan={len(missing)} extra={len(extra)}; "
            f"ejemplo={missing[:1] or extra[:1]}"
        )

    change_ms = {cid: _change_ts(envs) for cid, envs in by_client.items()}
    max_parity = 0.0
    rows: list[dict[str, Any]] = []
    for idx, row in enumerate(windows.itertuples(index=False)):
        cid = str(row.client_id)
        win, w_idx = slices[expected_keys[idx]]
        base_vec = compute_features([parse_envelope(e) for e in win])
        base_expected = [float(getattr(row, name)) for name in FEATURE_NAMES]
        max_parity = max(max_parity, max(abs(a - b) for a, b in zip(base_vec, base_expected)))
        canon = canonicalize_envelopes(win)
        ext = extended_features(canon)
        art = artifact_features(win, w_idx)
        change = change_ms.get(cid)
        start_ms = float(row.window_start_ms)
        p = meta.get(cid, {})
        row_dict: dict[str, Any] = {
            "client_id": cid,
            "label": int(getattr(row, "label")),
            "final_kind": str(getattr(row, "final_kind")),
            "window_start_ms": start_ms,
            "window_end_ms": float(row.window_end_ms),
            "window_index": int(w_idx),
            "post_change": bool(change is not None and start_ms >= change),
            "ladder_variant": str(p.get("ladder_variant", "benign-base")),
            "role": str(p.get("role", "benign_base")),
        }
        row_dict.update(dict(zip(FEATURE_NAMES, base_vec)))
        row_dict.update(ext)
        row_dict.update(art)
        rows.append(row_dict)

    if max_parity > 1e-9:
        raise ValueError(f"paridad base fallida: max_diff={max_parity}")
    df = pd.DataFrame(rows)
    df = fitted_baseline_scores(df)
    return df, float(max_parity)


def _hgb_oof(sub: pd.DataFrame, feature_cols: list[str],
             seed: int = 42, n_splits: int = 4) -> dict[str, Any]:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    X = sub[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(float)
    y = sub["_y"].to_numpy(int)
    groups = sub["client_id"].astype(str).to_numpy()
    n_clients = len(np.unique(groups))
    n_splits = min(n_splits, n_clients)
    if n_splits < 2 or len(np.unique(y)) < 2:
        return {"auc_oof": float("nan"), "fold_auc_mean": float("nan"),
                "fold_auc_min": float("nan"), "fold_auc_max": float("nan")}
    oof = np.zeros(len(sub), dtype=float)
    fold_auc: list[float] = []
    gkf = GroupKFold(n_splits=n_splits)
    for tr, te in gkf.split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            continue
        model = HistGradientBoostingClassifier(
            max_iter=80, max_depth=3, learning_rate=0.05,
            l2_regularization=1.0, random_state=seed, early_stopping=False)
        model.fit(X[tr], y[tr])
        oof[te] = model.predict_proba(X[te])[:, 1]
        if len(np.unique(y[te])) > 1:
            fold_auc.append(float(roc_auc_score(y[te], oof[te])))
    auc_oof = float(roc_auc_score(y, oof)) if len(np.unique(y)) > 1 else float("nan")
    return {
        "auc_oof": auc_oof,
        "fold_auc_mean": float(np.mean(fold_auc)) if fold_auc else float("nan"),
        "fold_auc_min": float(np.min(fold_auc)) if fold_auc else float("nan"),
        "fold_auc_max": float(np.max(fold_auc)) if fold_auc else float("nan"),
    }


def _eval_subset(df: pd.DataFrame, y: np.ndarray) -> dict[str, Any]:
    sub = df.copy()
    sub["_y"] = y
    clients = sub["client_id"].astype(str).to_numpy()
    uni_rows: list[dict[str, Any]] = []
    for feat in ALL_FEATURE_NAMES:
        if feat not in sub.columns:
            continue
        s = pd.to_numeric(sub[feat], errors="coerce").fillna(0.0).to_numpy(float)
        auc, lo, hi, pr = _auc_bootstrap(y, s, clients, n_boot=N_BOOT_AUC, seed=42)
        uni_rows.append({
            "feature": feat,
            "family": ("artifact" if feat in ARTIFACT_FEATURE_NAMES
                       else "base" if feat in FEATURE_NAMES else "extended"),
            "auc": auc, "auc_ci_low": lo, "auc_ci_high": hi, "pr_auc": pr,
        })
    uni = pd.DataFrame(uni_rows).sort_values("auc", ascending=False)
    multi: dict[str, Any] = {}
    for name, cols in HGB_FEATURE_SETS.items():
        multi[name] = _hgb_oof(sub, cols)
    top_ext = uni[uni["family"] == "extended"].head(8).to_dict("records")
    top_base = uni[uni["family"] == "base"].head(5).to_dict("records")
    art = uni[uni["family"] == "artifact"].to_dict("records")
    return {
        "n": int(len(sub)),
        "n_attack": int(y.sum()),
        "n_benign": int((y == 0).sum()),
        "n_attack_clients": int(sub.loc[y == 1, "client_id"].nunique()),
        "n_benign_clients": int(sub.loc[y == 0, "client_id"].nunique()),
        "univariate": uni.to_dict("records"),
        "top_extended": top_ext,
        "top_base": top_base,
        "artifact": art,
        "hgb_oof": multi,
    }


def calibrate_thresholds(df: pd.DataFrame) -> dict[str, Any]:
    benign = df[df["role"].isin(["benign_matched", "benign_base"])].copy()
    hours = exposure_hours(benign)
    out: dict[str, Any] = {"benign_window_rows": int(len(benign)),
                           "benign_clients": int(benign["client_id"].nunique()),
                           "benign_hours": float(hours), "target_fa_per_hour": TARGET_FA_PER_HOUR,
                           "scores": {}}
    for score in CAL_SCORES:
        s = pd.to_numeric(benign[score], errors="coerce").fillna(0.0).to_numpy(float)
        tau = threshold_cluster_bootstrap(benign, s, TARGET_FA_PER_HOUR,
                                          alpha=0.95, n_boot=N_BOOT_TAU, seed=0)
        fa = count_fa(s, tau)
        out["scores"][score] = {
            "threshold": float(tau),
            "fa_benign": int(fa),
            "fa_per_hour": float(fa / hours) if hours > 0 else float("nan"),
        }
    return out


def _recall_at(df: pd.DataFrame, score: str, tau: float) -> dict[str, float]:
    res: dict[str, float] = {}
    for variant in VARIANTS:
        m = ((df["role"] == "attack") & (df["ladder_variant"] == variant)
             & (df["post_change"]))
        if not m.any():
            res[variant] = float("nan")
            continue
        s = pd.to_numeric(df.loc[m, score], errors="coerce").fillna(0.0).to_numpy(float)
        res[variant] = float(np.mean(s >= tau))
    return res


def run(out_dir: Path = OUT, capture_root: Path = CAPTURE_ROOT,
        variant: str = "attack_val7") -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    block_root = Path(capture_root) / variant
    df, parity = build_ladder_frame(block_root, block_root / "manifest.json")
    df.to_csv(out_dir / "features_extended.csv", index=False)

    # Consistencia post_change vs label en ataque
    attack_rows = df[df["role"] == "attack"]
    consistency = {
        "attack_windows_total": int(len(attack_rows)),
        "attack_windows_post_change": int(attack_rows["post_change"].sum()),
        "attack_windows_label1": int((attack_rows["label"] == 1).sum()),
        "attack_post_change_label1": int(((attack_rows["label"] == 1)
                                          & attack_rows["post_change"]).sum()),
    }

    per_variant: dict[str, Any] = {}
    for v in VARIANTS:
        atk = ((df["role"] == "attack") & (df["ladder_variant"] == v)
               & (df["post_change"]))
        ben = ((df["role"] == "benign_matched") & (df["ladder_variant"] == v)
               & (df["post_change"])) | (df["role"] == "benign_base")
        sub = df[atk | ben].copy()
        y = atk[atk | ben].astype(int).to_numpy()
        per_variant[v] = _eval_subset(sub, y)

    atk_all = (df["role"] == "attack") & (df["post_change"])
    ben_all = df["role"].isin(["benign_matched", "benign_base"])
    sub_all = df[atk_all | ben_all].copy()
    y_all = atk_all[atk_all | ben_all].astype(int).to_numpy()
    global_eval = _eval_subset(sub_all, y_all)

    tau = calibrate_thresholds(df)
    recall_at_tau: dict[str, Any] = {}
    for score, info in tau["scores"].items():
        recall_at_tau[score] = {
            "threshold": info["threshold"],
            "recall_by_variant": _recall_at(df, score, info["threshold"]),
        }

    summary = {
        "plan": "fase1_v36_ladder_eval",
        "enmienda": 36,
        "block": variant,
        "rows": int(len(df)),
        "parity_max_abs_diff": float(parity),
        "consistency": consistency,
        "rows_by_role": df["role"].value_counts().to_dict(),
        "rows_by_variant": df["ladder_variant"].value_counts().to_dict(),
        "per_variant": per_variant,
        "global": {
            "n": global_eval["n"],
            "n_attack": global_eval["n_attack"],
            "n_benign": global_eval["n_benign"],
            "top_extended": global_eval["top_extended"],
            "top_base": global_eval["top_base"],
            "artifact": global_eval["artifact"],
            "hgb_oof": global_eval["hgb_oof"],
        },
        "thresholds_1fa_h": tau,
        "recall_at_thresholds": recall_at_tau,
        "note": ("Exploratorio (Enmienda 36); attack_val7 es bloque nuevo; "
                 "ningun resultado confirma superioridad ni reabre puertas."),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float),
        encoding="utf-8")
    for v, res in per_variant.items():
        pd.DataFrame(res["univariate"]).to_csv(
            out_dir / f"univariate_{v}.csv", index=False)
    print(f"[v36-ladder-eval] escrito en {out_dir}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="E2 evaluacion escalera L2")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--capture-root", type=Path, default=CAPTURE_ROOT)
    ap.add_argument("--block", default="attack_val7")
    args = ap.parse_args()
    run(out_dir=args.out_dir, capture_root=args.capture_root,
        variant=args.block)


if __name__ == "__main__":
    main()
