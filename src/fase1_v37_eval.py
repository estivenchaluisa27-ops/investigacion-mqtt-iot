"""Fase 1 v3.7 - evaluacion E3 confirmatoria de la escalera L2 (Enmienda 37).

- Reconstruye ventanas desde el tap (paridad base 0.0) con 12 features base,
  31 extendidas canonizadas, 3 de artefacto (control) y `foreign_namespace_share`.
- Calibra umbrales de 1 FA/h SOLO en `cal10a+cal10b` (~20 h, 128 clientes).
- Entrena `hgb_ladder` en `attack_val7` (exploratorio) y lo aplica congelado.
- Evalua en `attack_val8` (confirmatorio): recall por variante a 1 FA/h,
  FA/h realizada y AUC con bootstrap por cliente.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .fase1_tau_protocol import count_fa, exposure_hours, threshold_cluster_bootstrap
from .fase1_v33_hybrid_cusum import load_tap_events
from .fase1_v34_capture import PRE_PUBLISHES
from .fase1_v35_tap_audit import (
    ARTIFACT_FEATURE_NAMES,
    EXTENDED_FEATURE_NAMES,
    _auc_bootstrap,
    artifact_features,
    canonicalize_envelopes,
    extended_features,
    fitted_baseline_scores,
)
from .features import FEATURE_NAMES, WINDOW_SIZE, compute_features, parse_envelope

ROOT = Path(__file__).resolve().parents[1]
CAPTURE_ROOT = ROOT / "out" / "fase1_v37_capture"
VAL7_ROOT = ROOT / "out" / "fase1_v35_capture" / "attack_val7"
OUT = ROOT / "out" / "fase1_v37_eval"
VARIANTS = ("L2-0", "L2-seq", "L2-cond", "L2-drift", "L2-takeover")
CHANGE_PUBLISH_INDEX = PRE_PUBLISHES
TARGET_FA_PER_HOUR = 1.0
N_BOOT_AUC = 200
N_BOOT_TAU = 400
HGB_FEATURES = list(FEATURE_NAMES) + list(EXTENDED_FEATURE_NAMES)
HGB_PARAMS = dict(max_iter=80, max_depth=3, learning_rate=0.05,
                  l2_regularization=1.0, random_state=42, early_stopping=False)
WINDOW_SCORES = {
    "hgb_ladder": ("model", "L2"),
    "topic_repeat_run_mean_frac": ("col", "L2-seq"),
    "payload_topic_eta2": ("col", "L2-cond"),
    "payload_topic_mean_span_norm": ("col", "L2-cond"),
    "publish_rate": ("col", "L2-drift"),
    "mahalanobis_12": ("col", "comparador"),
    "cusum_12": ("col", "comparador"),
}
VARIANT_PRIMARY = {
    "L2-seq": ("topic_repeat_run_mean_frac", "upper", 1.0),
    "L2-cond": ("payload_topic_eta2", "upper", 1.0),
    "L2-drift": ("drift_delta_score", "upper", 1.0),
    "L2-takeover": ("foreign_namespace_share", "gt0", 0.0),
    "L2-0": ("hgb_ladder", "upper", 1.0),
}


def _client_envs(events: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    from .fase1_pilot import tap_to_envelopes
    by: dict[str, list[dict[str, Any]]] = {}
    for env in tap_to_envelopes(events):
        by.setdefault(str(env["source_client"]), []).append(env)
    for cid in by:
        by[cid] = sorted(by[cid], key=lambda e: float(e["ts"]))
    return by


def _change_ts(envs: list[dict[str, Any]]) -> float | None:
    pubs = [float(e["ts"]) for e in envs if e.get("session_event") == "publish"]
    if len(pubs) <= CHANGE_PUBLISH_INDEX:
        return None
    return pubs[CHANGE_PUBLISH_INDEX]


def _foreign_share(win: list[dict[str, Any]], cid: str) -> float:
    pubs = 0
    foreign = 0
    for e in win:
        if e.get("session_event") != "publish":
            continue
        pubs += 1
        parts = str(e.get("topic", "")).split("/")
        owner = parts[1] if len(parts) >= 3 else ""
        if owner != cid:
            foreign += 1
    return foreign / pubs if pubs else 0.0


def build_frame(block_root: Path, is_attack_block: bool) -> tuple[pd.DataFrame, float]:
    block_root = Path(block_root)
    windows = pd.read_csv(block_root / "windows_stride50.csv")
    events = load_tap_events(block_root / "tap_events.jsonl")
    manifest = json.loads((block_root / "manifest.json").read_text(encoding="utf-8"))
    meta = {str(p["client_id"]): p for p in manifest["profiles"]}
    by_client = _client_envs(events)

    expected = [(str(r.client_id), round(float(r.window_start_ms), 6),
                 round(float(r.window_end_ms), 6)) for r in windows.itertuples(index=False)]
    if len(set(expected)) != len(expected):
        raise ValueError("claves de ventana duplicadas")

    slices: dict[tuple[str, float, float], tuple[list[dict[str, Any]], int]] = {}
    for cid, envs in by_client.items():
        w_idx = 0
        for start in range(0, len(envs) - WINDOW_SIZE + 1, WINDOW_SIZE):
            win = envs[start:start + WINDOW_SIZE]
            if len(win) != WINDOW_SIZE:
                continue
            key = (str(cid), round(float(win[0]["ts"]), 6),
                   round(float(win[-1]["ts"]), 6))
            slices[key] = (win, w_idx)
            w_idx += 1
    missing = [k for k in expected if k not in slices]
    extra = [k for k in slices if k not in set(expected)]
    if missing or extra:
        raise ValueError(f"desalineacion tap/windows: faltan={len(missing)} extra={len(extra)}")

    change_ms = {cid: _change_ts(envs) for cid, envs in by_client.items()}
    max_parity = 0.0
    rows: list[dict[str, Any]] = []
    for idx, row in enumerate(windows.itertuples(index=False)):
        cid = str(row.client_id)
        win, w_idx = slices[expected[idx]]
        base_vec = compute_features([parse_envelope(e) for e in win])
        base_expected = [float(getattr(row, name)) for name in FEATURE_NAMES]
        max_parity = max(max_parity, max(abs(a - b) for a, b in zip(base_vec, base_expected)))
        canon = canonicalize_envelopes(win)
        ext = extended_features(canon)
        art = artifact_features(win, w_idx)
        change = change_ms.get(cid)
        start_ms = float(row.window_start_ms)
        end_ms = float(row.window_end_ms)
        p = meta.get(cid, {})
        role = str(p.get("role", "benign_base"))
        if not is_attack_block:
            role = "benign_base"
        row_dict: dict[str, Any] = {
            "client_id": cid,
            "label": int(getattr(row, "label", 0)),
            "role": role,
            "ladder_variant": str(p.get("ladder_variant", "benign-base")),
            "window_start_ms": start_ms,
            "window_end_ms": end_ms,
            "window_index": int(w_idx),
            "post_change": bool(change is not None and start_ms >= change),
            "pre_change": bool(change is not None and end_ms < change),
            "foreign_namespace_share": _foreign_share(win, cid),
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


def train_hgb(val7: pd.DataFrame):
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = val7["post_change"] & val7["role"].isin(["attack", "benign_matched", "benign_base"])
    sub = val7[m]
    y = (sub["role"] == "attack").astype(int).to_numpy()
    X = sub[HGB_FEATURES].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(float)
    model = HistGradientBoostingClassifier(**HGB_PARAMS)
    model.fit(X, y)
    return model


def score_hgb(model, df: pd.DataFrame) -> np.ndarray:
    X = df[HGB_FEATURES].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(float)
    return model.predict_proba(X)[:, 1]


def drift_delta_scores(df: pd.DataFrame) -> pd.Series:
    """Delta intra-cliente post-pre estandarizado (publish_rate, payload_len_mean)."""
    out = pd.Series(np.nan, index=df.index, dtype=float)
    pool_std = {f: float(pd.to_numeric(df.loc[df["pre_change"], f], errors="coerce").std())
                for f in ("publish_rate", "payload_len_mean")}
    for cid, grp in df.groupby("client_id"):
        pre = grp[grp["pre_change"]]
        post = grp[grp["post_change"]]
        if len(pre) == 0 or len(post) == 0:
            continue
        zs = []
        for f, sd in pool_std.items():
            if not np.isfinite(sd) or sd <= 0:
                continue
            zs.append((float(post[f].mean()) - float(pre[f].mean())) / sd)
        score = float(np.mean(zs)) if zs else float("nan")
        out.loc[grp.index] = score
    return out


def calibrate(cal: pd.DataFrame, model) -> dict[str, Any]:
    hours = exposure_hours(cal)
    out: dict[str, Any] = {
        "rows": int(len(cal)),
        "clients": int(cal["client_id"].nunique()),
        "hours": float(hours),
        "target_fa_per_hour": TARGET_FA_PER_HOUR,
        "scores": {},
    }
    for name, (kind, _) in WINDOW_SCORES.items():
        s = (score_hgb(model, cal) if kind == "model"
             else pd.to_numeric(cal[name], errors="coerce").fillna(0.0).to_numpy(float))
        if name == "hgb_ladder":
            cal[name] = s
        tau = threshold_cluster_bootstrap(cal, s, TARGET_FA_PER_HOUR,
                                          alpha=0.95, n_boot=N_BOOT_TAU, seed=0)
        fa = count_fa(s, tau)
        out["scores"][name] = {"threshold": float(tau), "fa_cal": int(fa),
                              "fa_per_hour_cal": float(fa / hours) if hours else float("nan")}
    # Regla de namespace: cualquier publicacion ajena es alarma (umbral 0)
    s_ns = pd.to_numeric(cal["foreign_namespace_share"], errors="coerce").fillna(0.0).to_numpy(float)
    fa_ns = count_fa(s_ns, 0.0 + 1e-12)
    out["scores"]["foreign_namespace_share"] = {
        "threshold": 0.0, "fa_cal": int(fa_ns),
        "fa_per_hour_cal": float(fa_ns / hours) if hours else float("nan")}
    # Delta intra-cliente: umbral = maximo de los 128 clientes de calibracion
    cal_delta = drift_delta_scores(cal)
    out["drift_delta"] = {
        "cal_clients": int(cal_delta.dropna().nunique()),
        "threshold": float(cal_delta.max()),
        "cal_client_scores_max": float(cal_delta.max()),
        "cal_client_scores_mean": float(cal_delta.mean()),
    }
    return out


def evaluate_variant(atk: pd.DataFrame, variant: str, score_name: str,
                     direction: str, threshold: float) -> dict[str, Any]:
    atk_mask = ((atk["role"] == "attack") & (atk["ladder_variant"] == variant)
                & atk["post_change"])
    ben_mask = atk["role"].isin(["benign_matched", "benign_base"])
    sub = atk[atk_mask | ben_mask]
    y = atk_mask[atk_mask | ben_mask].astype(int).to_numpy()

    if score_name == "drift_delta_score":
        s_full = drift_delta_scores(atk)
        s = s_full[atk_mask | ben_mask].to_numpy(float)
    elif score_name == "foreign_namespace_share":
        s = pd.to_numeric(sub[score_name], errors="coerce").fillna(0.0).to_numpy(float)
    else:
        s = pd.to_numeric(sub[score_name], errors="coerce").fillna(0.0).to_numpy(float)
    if direction == "upper":
        alarm = s >= threshold
    elif direction == "gt0":
        alarm = s > 0.0
    else:
        raise ValueError(direction)

    atk_rows = atk_mask[atk_mask | ben_mask].to_numpy()
    ben_rows = ben_mask[atk_mask | ben_mask].to_numpy()
    n_att = int(atk_rows.sum())
    rec = float(np.mean(alarm[atk_rows])) if n_att else float("nan")
    ben_sub = atk[ben_mask]
    ben_hours = exposure_hours(ben_sub)
    fa = int(alarm[ben_rows].sum())
    auc, lo, hi, pr = _auc_bootstrap(y, s if direction != "gt0" else s, 
                                     sub["client_id"].astype(str).to_numpy(),
                                     n_boot=N_BOOT_AUC, seed=42)
    return {
        "variant": variant, "score": score_name, "threshold": float(threshold),
        "n_attack_windows": n_att, "recall": rec,
        "benign_windows": int(ben_rows.sum()), "benign_hours": float(ben_hours),
        "fa_benign": fa, "fa_per_hour": float(fa / ben_hours) if ben_hours else float("nan"),
        "auc": auc, "auc_ci_low": lo, "auc_ci_high": hi, "pr_auc": pr,
    }


def _score_all_names(cal: pd.DataFrame, atk: pd.DataFrame, model,
                     thresholds: dict[str, Any]) -> dict[str, Any]:
    s_delta = drift_delta_scores(atk)
    tau_d = float(thresholds["drift_delta"]["threshold"])
    ben_m = atk["role"].isin(["benign_matched", "benign_base"])
    ben_clients = atk[ben_m]["client_id"].nunique()
    fa_d = int((s_delta[ben_m] >= tau_d).groupby(atk.loc[ben_m, "client_id"]).any().sum())
    res: dict[str, Any] = {}
    for variant in VARIANTS:
        v_res: dict[str, Any] = {}
        for name in WINDOW_SCORES:
            tau = thresholds["scores"][name]["threshold"]
            v_res[name] = evaluate_variant(atk, variant, name, "upper", tau)
        # delta intra-cliente (nivel cliente: 8 atacantes vs 24 benignos)
        atk_clients = sorted(atk.loc[(atk["role"] == "attack")
                                     & (atk["ladder_variant"] == variant)
                                     & atk["post_change"], "client_id"].unique())
        scores = s_delta.groupby(atk["client_id"]).first()
        rec_d = (float(np.mean(scores.loc[atk_clients] >= tau_d))
                 if atk_clients else float("nan"))
        v_res["drift_delta_score"] = {
            "variant": variant, "score": "drift_delta_score",
            "threshold": tau_d, "level": "client",
            "n_attack_clients": len(atk_clients), "recall": rec_d,
            "benign_clients": int(ben_clients), "fa_benign_clients": fa_d,
            "fa_per_hour": float("nan"),
        }
        # namespace rule (ventana)
        atk_m = ((atk["role"] == "attack") & (atk["ladder_variant"] == variant)
                 & atk["post_change"])
        hrs = exposure_hours(atk[ben_m])
        s_ns = pd.to_numeric(atk["foreign_namespace_share"], errors="coerce").fillna(0.0)
        rec_ns = float((s_ns[atk_m] > 0).mean()) if atk_m.any() else float("nan")
        fa_ns = int((s_ns[ben_m] > 0).sum())
        v_res["foreign_namespace_share"] = {
            "variant": variant, "score": "foreign_namespace_share",
            "threshold": 0.0, "level": "window", "n_attack_windows": int(atk_m.sum()),
            "recall": rec_ns, "benign_windows": int(ben_m.sum()),
            "benign_hours": float(hrs), "fa_benign": fa_ns,
            "fa_per_hour": float(fa_ns / hrs) if hrs else float("nan"),
        }
        res[variant] = v_res
    return res


def _global_eval(atk: pd.DataFrame, model, thresholds: dict[str, Any]) -> dict[str, Any]:
    atk_m = (atk["role"] == "attack") & atk["post_change"]
    ben_m = atk["role"].isin(["benign_matched", "benign_base"])
    sub = atk[atk_m | ben_m]
    y = atk_m[atk_m | ben_m].astype(int).to_numpy()
    clients = sub["client_id"].astype(str).to_numpy()
    out: dict[str, Any] = {}
    for name in ("hgb_ladder",):
        s = score_hgb(model, sub)
        tau = thresholds["scores"][name]["threshold"]
        auc, lo, hi, pr = _auc_bootstrap(y, s, clients, n_boot=N_BOOT_AUC, seed=42)
        hours = exposure_hours(atk[ben_m])
        fa = int((s[~y.astype(bool)] >= tau).sum())
        out[name] = {
            "threshold": float(tau),
            "recall_global": float(np.mean(s[y == 1] >= tau)),
            "fa_benign": fa, "benign_hours": float(hours),
            "fa_per_hour": float(fa / hours) if hours else float("nan"),
            "auc": auc, "auc_ci_low": lo, "auc_ci_high": hi, "pr_auc": pr,
        }
    return out


def run(out_dir: Path = OUT, capture_root: Path = CAPTURE_ROOT,
        val7_root: Path = VAL7_ROOT, fit_only: bool = False) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    val7, par7 = build_frame(Path(val7_root), True)
    model = train_hgb(val7)
    import joblib
    joblib.dump(model, out_dir / "hgb_ladder.joblib")

    cal_parts = []
    parities: dict[str, float] = {"attack_val7": par7}
    for blk in ("cal10a", "cal10b"):
        dfb, par = build_frame(Path(capture_root) / blk, False)
        parities[blk] = par
        cal_parts.append(dfb)
    cal = pd.concat(cal_parts, ignore_index=True)
    cal.to_csv(out_dir / "cal10_features.csv", index=False)

    atk, par = build_frame(Path(capture_root) / "attack_val8", True)
    parities["attack_val8"] = par
    atk["hgb_ladder"] = score_hgb(model, atk)
    atk.to_csv(out_dir / "attack_val8_features.csv", index=False)

    thresholds = calibrate(cal, model)
    # guardar umbrales congelados
    (out_dir / "thresholds_frozen.json").write_text(
        json.dumps(thresholds, indent=2, ensure_ascii=False, default=float),
        encoding="utf-8")

    per_variant = _score_all_names(cal, atk, model, thresholds)
    glob = _global_eval(atk, model, thresholds)

    atk_rows = atk[atk["role"] == "attack"]
    consistency = {
        "attack_windows_total": int(len(atk_rows)),
        "attack_windows_post_change": int(atk_rows["post_change"].sum()),
        "attack_windows_label1": int((atk_rows["label"] == 1).sum()),
        "attack_post_change_label1": int(((atk_rows["label"] == 1)
                                          & atk_rows["post_change"]).sum()),
    }
    primary = {}
    for variant, (score_name, direction, frac_thr) in VARIANT_PRIMARY.items():
        if score_name == "drift_delta_score":
            entry = per_variant[variant]["drift_delta_score"]
            fa_v = int(entry.get("fa_benign_clients", 0))
            fa_hr = float("nan")
        elif score_name == "foreign_namespace_share":
            entry = per_variant[variant]["foreign_namespace_share"]
            fa_v = int(entry["fa_benign"])
            fa_hr = float(entry["fa_per_hour"])
        else:
            entry = per_variant[variant][score_name]
            fa_v = int(entry["fa_benign"])
            fa_hr = float(entry["fa_per_hour"])
        primary[variant] = {
            "detector": score_name,
            "recall": float(entry["recall"]),
            "fa_benign": fa_v,
            "fa_per_hour": fa_hr,
            "auc": entry.get("auc"),
            "auc_ci_low": entry.get("auc_ci_low"),
            "auc_ci_high": entry.get("auc_ci_high"),
        }

    summary = {
        "plan": "fase1_v37_eval",
        "enmienda": 37,
        "parity": parities,
        "rows": {"cal10": int(len(cal)), "attack_val8": int(len(atk))},
        "cal_exposure_hours": float(thresholds["hours"]),
        "rows_by_role_attack_val8": atk["role"].value_counts().to_dict(),
        "consistency": consistency,
        "thresholds": thresholds,
        "primary_by_variant": primary,
        "global": glob,
        "per_variant": per_variant,
        "note": ("Confirmatorio Enmienda 37: umbrales congelados en cal10a+cal10b; "
                 "hgb_ladder entrenado en attack_val7 y aplicado sin reentrenar."),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float),
        encoding="utf-8")
    print(f"[v37-eval] escrito en {out_dir}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="E3 evaluacion escalera L2")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--capture-root", type=Path, default=CAPTURE_ROOT)
    ap.add_argument("--val7-root", type=Path, default=VAL7_ROOT)
    args = ap.parse_args()
    run(out_dir=args.out_dir, capture_root=args.capture_root, val7_root=args.val7_root)


if __name__ == "__main__":
    main()
