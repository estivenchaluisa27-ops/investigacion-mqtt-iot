"""Fase 0 — Auditoria de atajos y fugas del Bloque A.

Cuatro experimentos:
1. Ablacion por grupos de caracteristicas (topic, timing, protocol, payload):
   Mahalanobis solo-grupo y drop-grupo comparado con el AE completo.
2. Regla simple: umbral unico direccional sobre UNA caracteristica
   (direccion aprendida en train ataque vs benigno; umbral p95/p99 benigno de
   validacion) para ver si un detector sin modelo iguala al AE a igual FPR.
3. Fuga clase-captura: cada familia de ataque es una unica captura con su
   propio rango temporal, cliente y huella de features; los benignos son una
   captura estacionaria repetida. Se cuantifica el traslape temporal, la
   deriva entre dias benignos, la salida del soporte benigno, el traslape de
   clientes y la identificabilidad de la captura desde las features.
4. Solapamiento / stride: se verifica que las ventanas no se solapan en
   tiempo, se mide la autocorrelacion lag-1 por captura y se contrasta un
   split aleatorio estratificado (fuga de captura) contra el split agrupado.

Uso:
    .venv\\Scripts\\python.exe -m src.shortcut_audit
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (balanced_accuracy_score, f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from .baseline import (ATTACK_TYPES, DATA, OUT, SEEDS, _metrics, _scaler_fit,
                       make_grouped_split, make_temporal_split)
from .features import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]
META_PATH = ROOT / "data" / "processed" / "mqttset_windows_meta.json"

FEATURE_GROUPS = {
    "topic": ["topic_len_mean", "topic_depth_mean", "distinct_topics", "topic_entropy"],
    "timing": ["publish_rate", "subscribe_rate", "inter_arrival_mean_ms",
               "inter_arrival_std_ms"],
    "protocol": ["qos_mean", "retain_ratio"],
    "payload": ["payload_len_mean", "payload_len_std"],
}

assert set().union(*map(set, FEATURE_GROUPS.values())) == set(FEATURE_NAMES)
assert sum(len(v) for v in FEATURE_GROUPS.values()) == len(FEATURE_NAMES)

SUMMARY_METRIC_KEYS = [
    "balanced_accuracy", "macro_f1", "pr_auc", "fpr", "recall_attack",
    "precision_attack",
] + [f"recall_{a}" for a in ATTACK_TYPES]


# ---------------------------------------------------------------------------
# 1) Ablacion por grupos (Mahalanobis benigno)
# ---------------------------------------------------------------------------

def _maha_scores(Xtr_benign, Xva_all, Xte_all):
    mean, std = _scaler_fit(Xtr_benign)
    Ztr = (Xtr_benign - mean) / std
    Zva = (Xva_all - mean) / std
    Zte = (Xte_all - mean) / std
    mu = Ztr.mean(axis=0)
    cov = np.cov(Ztr, rowvar=False) + np.eye(Ztr.shape[1]) * 1e-6
    inv = np.linalg.inv(cov)

    def _score(Z):
        d = Z - mu
        return np.einsum("ij,jk,ik->i", d, inv, d)

    return _score(Zva), _score(Zte)


def group_ablation_rows(df: pd.DataFrame, scheme: str) -> list[dict]:
    tr = df[df["split"] == "train"]
    va = df[df["split"] == "val"]
    te = df[df["split"] == "test"]
    ytr = tr["label"].to_numpy(dtype=int)
    yva = va["label"].to_numpy(dtype=int)
    yte = te["label"].to_numpy(dtype=int)
    at_te = te["attack_type"].to_numpy()
    btr, bva = ytr == 0, yva == 0
    rows = []
    experiments = []
    for g, feats in FEATURE_GROUPS.items():
        experiments.append(("group_only", g, list(feats)))
        rest = [f for f in FEATURE_NAMES if f not in feats]
        experiments.append(("drop_group", g, rest))
    for experiment, g, feats in experiments:
        Xtr = tr[feats].to_numpy(dtype=float)
        Xva = va[feats].to_numpy(dtype=float)
        Xte = te[feats].to_numpy(dtype=float)
        s_va, s_te = _maha_scores(Xtr[btr], Xva, Xte)
        for policy, pct in [("p95_benign_val", 95.0), ("p99_benign_val", 99.0)]:
            thr = float(np.percentile(s_va[bva], pct))
            m = _metrics(yte, s_te, thr, at_te, policy)
            row = {"split": scheme, "experiment": experiment, "group": g,
                   "features": ",".join(feats), "model": "Mahalanobis_group",
                   "threshold_policy": policy, "threshold": thr,
                   "val_benign_exceedance": float((s_va[bva] >= thr).mean())}
            row.update({k: m[k] for k in SUMMARY_METRIC_KEYS})
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# 2) Regla simple direccional de una caracteristica
# ---------------------------------------------------------------------------

def rule_direction(x_train_benign, x_train_attack) -> str:
    """Direccion del umbral aprendida solo con train (no usa val ni test)."""
    if len(x_train_attack) == 0:
        return "upper"
    return "lower" if float(np.mean(x_train_attack)) < float(np.mean(x_train_benign)) else "upper"


def simple_rule_score(x, direction: str) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x if direction == "upper" else -x


def simple_rule_threshold(score_val_benign, pct: float) -> float:
    return float(np.percentile(np.asarray(score_val_benign, dtype=float), pct))


def simple_rule_rows(df: pd.DataFrame, scheme: str) -> list[dict]:
    tr = df[df["split"] == "train"]
    va = df[df["split"] == "val"]
    te = df[df["split"] == "test"]
    ytr = tr["label"].to_numpy(dtype=int)
    yva = va["label"].to_numpy(dtype=int)
    yte = te["label"].to_numpy(dtype=int)
    at_te = te["attack_type"].to_numpy()
    atr = ytr == 1
    bva = yva == 0
    rows = []
    for f in FEATURE_NAMES:
        xb_tr = tr.loc[ytr == 0, f].to_numpy(dtype=float)
        xa_tr = tr.loc[atr, f].to_numpy(dtype=float)
        direction = rule_direction(xb_tr, xa_tr)
        s_va = simple_rule_score(va[f].to_numpy(dtype=float), direction)
        s_te = simple_rule_score(te[f].to_numpy(dtype=float), direction)
        for policy, pct in [("p95_benign_val", 95.0), ("p99_benign_val", 99.0)]:
            thr = simple_rule_threshold(s_va[bva], pct)
            m = _metrics(yte, s_te, thr, at_te, policy)
            row = {
                "split": scheme, "feature": f, "direction": direction,
                "threshold_policy": policy, "threshold": thr,
                "val_benign_exceedance": float((s_va[bva] >= thr).mean()),
                "val_benign_equal_threshold_frac": float((s_va[bva] == thr).mean()),
            }
            row.update({k: m[k] for k in SUMMARY_METRIC_KEYS})
            # pr_auc ya es average precision (score monotono en la feature);
            # se agrega ROC-AUC como poder de ranking complementario.
            row["roc_auc"] = float(roc_auc_score(yte, s_te))
            rows.append(row)
    return rows


def two_sided_rule_score(x, mu: float, sd: float) -> np.ndarray:
    """Distancia estandarizada de dos colas respecto a train benigno.

    No usa la direccion de los ataques de train: una anomalia puede estar por
    encima o por debajo del centro benigno.
    """
    x = np.asarray(x, dtype=float)
    return np.abs((x - float(mu)) / float(sd))


def two_sided_rule_rows(df: pd.DataFrame, scheme: str) -> list[dict]:
    tr = df[df["split"] == "train"]
    va = df[df["split"] == "val"]
    te = df[df["split"] == "test"]
    ytr = tr["label"].to_numpy(dtype=int)
    yva = va["label"].to_numpy(dtype=int)
    yte = te["label"].to_numpy(dtype=int)
    at_te = te["attack_type"].to_numpy()
    bva = yva == 0
    rows = []
    for f in FEATURE_NAMES:
        xb_tr = tr.loc[ytr == 0, f].to_numpy(dtype=float)
        mu = float(xb_tr.mean())
        sd = float(xb_tr.std(ddof=0))
        if not np.isfinite(sd) or sd <= 1e-12:
            continue  # feature constante en train benigno
        s_va = two_sided_rule_score(va[f].to_numpy(dtype=float), mu, sd)
        s_te = two_sided_rule_score(te[f].to_numpy(dtype=float), mu, sd)
        for policy, pct in [("p95_benign_val", 95.0), ("p99_benign_val", 99.0)]:
            thr = simple_rule_threshold(s_va[bva], pct)
            m = _metrics(yte, s_te, thr, at_te, policy)
            row = {
                "split": scheme, "feature": f, "rule": "two_sided_abs_z_train_benign",
                "threshold_policy": policy, "threshold": thr,
                "val_benign_exceedance": float((s_va[bva] > thr).mean()),
            }
            row.update({k: m[k] for k in SUMMARY_METRIC_KEYS})
            row["roc_auc"] = float(roc_auc_score(yte, s_te))
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# 3) Fuga clase-captura
# ---------------------------------------------------------------------------

def _iso(ms) -> str:
    return pd.to_datetime(float(ms), unit="ms", utc=True).isoformat()


def capture_leakage_analysis(df: pd.DataFrame) -> dict:
    d = df.reset_index(drop=True).copy()
    d["day"] = pd.to_datetime(d["timestamp"], unit="ms", utc=True).dt.strftime("%Y-%m-%d")
    captures = []
    for cap, g in d.groupby("capture_id"):
        clients = sorted(map(str, g["client_id"].dropna().unique()))
        captures.append({
            "capture_id": str(cap),
            "n_windows": int(len(g)),
            "label": int(g["label"].iloc[0]),
            "attack_type": str(g["attack_type"].iloc[0]),
            "n_days": int(g["day"].nunique()),
            "days": sorted(g["day"].unique().tolist()),
            "ts_start": _iso(g["ts_start_ms"].min()),
            "ts_end": _iso(g["ts_end_ms"].max()),
            "n_unique_clients": len(clients),
            "clients": clients,
        })
    attack = d[d["label"] == 1]
    benign = d[d["label"] == 0]
    b_start = float(benign["ts_start_ms"].min())
    b_end = float(benign["ts_end_ms"].max())
    attack_captures_per_family = {
        str(k): sorted(map(str, v)) for k, v in
        attack.groupby("attack_type")["capture_id"].unique().items()
    }
    captures_per_family_counts = {k: len(v) for k, v in attack_captures_per_family.items()}

    temporal = {}
    for cap, g in attack.groupby("capture_id"):
        overlap = int(((g["ts_end_ms"] >= b_start) & (g["ts_start_ms"] <= b_end)).sum())
        if float(g["ts_end_ms"].max()) < b_start:
            gap_s = (b_start - float(g["ts_end_ms"].max())) / 1000.0
        elif float(g["ts_start_ms"].min()) > b_end:
            gap_s = (float(g["ts_start_ms"].min()) - b_end) / 1000.0
        else:
            gap_s = 0.0
        temporal[str(cap)] = {
            "windows_inside_benign_time_range": overlap,
            "gap_to_benign_span_seconds": gap_s,
        }
    all_gaps = [v["gap_to_benign_span_seconds"] for v in temporal.values()
                if v["windows_inside_benign_time_range"] == 0]
    total_overlap = int(sum(v["windows_inside_benign_time_range"] for v in temporal.values()))

    # deriva entre dias benignos
    b = d[d["label"] == 0]
    day_means = b.groupby("day")[list(FEATURE_NAMES)].mean()
    day_std = b[list(FEATURE_NAMES)].std(ddof=0).replace(0, np.nan)
    day_range_std = ((day_means.max() - day_means.min()) / day_std).replace([np.inf, -np.inf], np.nan)
    day_ks = {}
    days = sorted(b["day"].unique())
    if len(days) > 1:
        ref = b[b["day"] == days[0]]
        for day in days[1:]:
            cur = b[b["day"] == day]
            day_ks[day] = {f: float(ks_2samp(ref[f], cur[f]).statistic)
                            for f in FEATURE_NAMES}
    max_ks = max((max(v.values()) for v in day_ks.values()), default=0.0)

    # clientes
    benign_clients = set(map(str, benign["client_id"].dropna().unique()))
    client_overlap = {}
    for cap, g in attack.groupby("capture_id"):
        cs = set(map(str, g["client_id"].dropna().unique()))
        client_overlap[str(cap)] = sorted(cs & benign_clients)
    n_clients = {
        "benign": {k: float(v) for k, v in benign["n_clients"].describe().items()},
        "attack": {k: float(v) for k, v in attack["n_clients"].describe().items()},
    }

    # soporte benigno (train temporal benigno) vs ataque
    temporal_df, _ = make_temporal_split(df)
    benign_train = temporal_df[(temporal_df["split"] == "train") & (temporal_df["label"] == 0)]
    lo = benign_train[list(FEATURE_NAMES)].quantile(0.005)
    hi = benign_train[list(FEATURE_NAMES)].quantile(0.995)
    support_escape = {}
    for fam, g in attack.groupby("attack_type"):
        X = g[list(FEATURE_NAMES)]
        outside = (X < lo) | (X > hi)
        support_escape[str(fam)] = {
            "n": int(len(g)),
            "frac_windows_with_any_feature_outside_benign_p0.5_p99.5": float(outside.any(axis=1).mean()),
            "mean_features_outside_of_12": float(outside.sum(axis=1).mean()),
            "per_feature_outside_frac": {f: float(outside[f].mean()) for f in FEATURE_NAMES},
        }

    # identificabilidad de captura desde las features (CV estratificada 5-fold)
    X = d[list(FEATURE_NAMES)].to_numpy(dtype=float)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1,
                                class_weight="balanced")
    y_cap = d["capture_id"].astype(str).to_numpy()
    pred_cap = cross_val_predict(rf, X, y_cap, cv=cv, n_jobs=-1)
    cap_id = {
        "n_classes": int(len(set(y_cap))),
        "accuracy": float((pred_cap == y_cap).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y_cap, pred_cap)),
        "macro_f1": float(f1_score(y_cap, pred_cap, average="macro", zero_division=0)),
        "per_class_recall": {str(c): float((pred_cap[y_cap == c] == c).mean())
                             for c in sorted(set(y_cap))},
    }
    y_day = b["day"].to_numpy()
    Xb = b[list(FEATURE_NAMES)].to_numpy(dtype=float)
    cv_b = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rf_b = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1,
                                  class_weight="balanced")
    pred_day = cross_val_predict(rf_b, Xb, y_day, cv=cv_b, n_jobs=-1)
    day_id = {
        "n_classes": int(len(set(y_day))),
        "accuracy": float((pred_day == y_day).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y_day, pred_day)),
        "macro_f1": float(f1_score(y_day, pred_day, average="macro", zero_division=0)),
        "chance_accuracy": float(1.0 / len(set(y_day))),
    }

    # distancia de centroides al centroide benigno (espacio estandarizado benigno)
    mean_b, std_b = _scaler_fit(b[list(FEATURE_NAMES)].to_numpy(dtype=float))
    Z = (d[list(FEATURE_NAMES)].to_numpy(dtype=float) - mean_b) / std_b
    benign_centroid = Z[d["label"].to_numpy() == 0].mean(axis=0)
    centroid_dist = {}
    for cap, g in d.groupby("capture_id"):
        idx = g.index.to_numpy()
        c = Z[idx].mean(axis=0)
        centroid_dist[str(cap)] = float(np.linalg.norm(c - benign_centroid))
    benign_day_dist = {}
    for day, g in b.groupby("day"):
        c = Z[g.index.to_numpy()].mean(axis=0)
        benign_day_dist[str(day)] = float(np.linalg.norm(c - benign_centroid))

    return {
        "captures": captures,
        "attack_captures_per_family": attack_captures_per_family,
        "attack_captures_per_family_counts": captures_per_family_counts,
        "benign_time_span": {"ts_start": _iso(b_start), "ts_end": _iso(b_end)},
        "attack_vs_benign_time": {
            "per_capture": temporal,
            "total_attack_windows_inside_benign_time_range": total_overlap,
            "min_gap_seconds": float(min(all_gaps)) if all_gaps else 0.0,
        },
        "benign_day_drift": {
            "days": days,
            "per_feature_day_mean_range_over_std": {
                f: float(day_range_std[f]) for f in FEATURE_NAMES
            },
            "max_abs_day_mean_range_over_std": float(day_range_std.max()),
            "max_pairwise_ks_statistic": float(max_ks),
        },
        "clients": {
            "n_clients_by_label": n_clients,
            "benign_unique_clients": sorted(benign_clients),
            "attack_capture_clients_overlapping_benign": client_overlap,
        },
        "attack_support_escape_vs_benign_train": support_escape,
        "capture_identifiability": cap_id,
        "benign_day_identifiability": day_id,
        "centroid_distance_to_benign_centroid": {
            "attack_captures": {k: v for k, v in centroid_dist.items() if not k.startswith("legitimate")},
            "benign_days": benign_day_dist,
        },
    }


# ---------------------------------------------------------------------------
# 4) Solapamiento / stride + demo de split aleatorio con fuga
# ---------------------------------------------------------------------------

def time_disjoint_fraction(df: pd.DataFrame) -> dict:
    """Fraccion de pares consecutivos de ventana (misma captura) sin solape temporal."""
    total_pairs = 0
    disjoint = 0
    per_capture = {}
    for cap, g in df.sort_values(["capture_id", "ts_start_ms"],
                                 kind="mergesort").groupby("capture_id"):
        s = g["ts_start_ms"].to_numpy(dtype=float)
        e = g["ts_end_ms"].to_numpy(dtype=float)
        if len(g) < 2:
            per_capture[str(cap)] = {"pairs": 0, "disjoint_fraction": None}
            continue
        # los timestamps pueden tocarse en el mismo ms (mensajes distintos);
        # solo hay solape si el inicio siguiente es anterior al fin previo.
        ok = s[1:] >= e[:-1]
        total_pairs += int(len(ok))
        disjoint += int(ok.sum())
        per_capture[str(cap)] = {"pairs": int(len(ok)),
                                 "disjoint_fraction": float(ok.mean())}
    return {
        "total_pairs": total_pairs,
        "disjoint_pairs": disjoint,
        "disjoint_fraction": float(disjoint / total_pairs) if total_pairs else None,
        "per_capture": per_capture,
    }


def lag1_autocorrelation(df: pd.DataFrame) -> dict:
    per_capture = {}
    all_abs = []
    for cap, g in df.sort_values(["capture_id", "ts_start_ms"],
                                 kind="mergesort").groupby("capture_id"):
        vals, abs_vals = [], []
        for f in FEATURE_NAMES:
            x = g[f].to_numpy(dtype=float)
            if len(x) < 3 or np.std(x) < 1e-12:
                vals.append(0.0)
                abs_vals.append(0.0)
                continue
            r = float(pd.Series(x).autocorr(lag=1))
            if not np.isfinite(r):
                r = 0.0
            vals.append(r)
            abs_vals.append(abs(r))
        mean_abs = float(np.mean(abs_vals))
        n_eff_ratio = float(max(0.0, min(1.0, (1.0 - mean_abs) / (1.0 + mean_abs))))
        per_capture[str(cap)] = {
            "n": int(len(g)),
            "mean_abs_lag1": mean_abs,
            "max_abs_lag1": float(np.max(abs_vals)),
            "effective_sample_ratio": n_eff_ratio,
            "per_feature_lag1": {f: float(v) for f, v in zip(FEATURE_NAMES, vals)},
        }
        all_abs.extend(abs_vals)
    return {
        "per_capture": per_capture,
        "overall_mean_abs_lag1": float(np.mean(all_abs)) if all_abs else 0.0,
    }


def make_random_stratified_split(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Split aleatorio 70/30 train-test estratificado por (label, attack_type).

    Es deliberadamente una fuga de captura: ventanas de la misma captura de
    ataque caen en train y test. Se usa 70/30 (no 70/15/15) porque familias
    con 5 ventanas (flood) no permiten estratificar en tres particiones.
    """
    d = df.reset_index(drop=True).copy()
    strat = (d["label"].astype(str) + "_" + d["attack_type"].astype(str)).to_numpy()
    idx = np.arange(len(d))
    tr_idx, te_idx = train_test_split(idx, test_size=0.30, random_state=seed,
                                      stratify=strat)
    d["split"] = "test"
    d.loc[tr_idx, "split"] = "train"
    return d


def leaky_split_demo(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    grouped, _ = make_grouped_split(df)
    for seed in SEEDS:
        for scheme, data in [("grouped_capture_day", grouped),
                             ("random_window_stratified", make_random_stratified_split(df, seed))]:
            tr = data[data["split"] == "train"]
            te = data[data["split"] == "test"]
            Xtr = tr[list(FEATURE_NAMES)].to_numpy(dtype=float)
            ytr = tr["label"].to_numpy(dtype=int)
            Xte = te[list(FEATURE_NAMES)].to_numpy(dtype=float)
            yte = te["label"].to_numpy(dtype=int)
            at_te = te["attack_type"].to_numpy()
            rf = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                        random_state=seed, n_jobs=-1)
            rf.fit(Xtr, ytr)
            p = rf.predict_proba(Xte)[:, 1]
            m = _metrics(yte, p, 0.5, at_te, "fixed_0.5")
            row = {"scheme": scheme, "seed": seed,
                   "n_train": int(len(tr)), "n_train_attack": int((ytr == 1).sum()),
                   "n_test": int(len(te)), "n_test_attack": int((yte == 1).sum())}
            row.update({k: m[k] for k in SUMMARY_METRIC_KEYS})
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Orquestacion
# ---------------------------------------------------------------------------

def run(df: pd.DataFrame, out_dir: Path = OUT) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    temporal, _ = make_temporal_split(df)
    grouped, _ = make_grouped_split(df)

    ga_rows = []
    sr_rows = []
    ts_rows = []
    for scheme, data in [("temporal", temporal), ("grouped", grouped)]:
        ga_rows.extend(group_ablation_rows(data, scheme))
        sr_rows.extend(simple_rule_rows(data, scheme))
        ts_rows.extend(two_sided_rule_rows(data, scheme))
    group_ab = pd.DataFrame(ga_rows)
    simple_rule = pd.DataFrame(sr_rows)
    two_sided = pd.DataFrame(ts_rows)
    group_ab.to_csv(out_dir / "shortcut_group_ablation.csv", index=False)
    simple_rule.to_csv(out_dir / "shortcut_simple_rule.csv", index=False)
    two_sided.to_csv(out_dir / "shortcut_two_sided_rule.csv", index=False)

    leakage = capture_leakage_analysis(df)
    (out_dir / "shortcut_capture_leakage.json").write_text(
        json.dumps(leakage, indent=2, ensure_ascii=False), encoding="utf-8")

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    overlap = {
        "meta": {
            "window_size": meta.get("window_size"),
            "stride": meta.get("stride"),
            "overlap": meta.get("overlap"),
        },
        "n_windows": int(len(df)),
        "unique_window_ids": int(df["window_id"].nunique()),
        "time_disjoint": time_disjoint_fraction(df),
        "lag1_autocorrelation": lag1_autocorrelation(df),
    }
    (out_dir / "shortcut_overlap_stride.json").write_text(
        json.dumps(overlap, indent=2, ensure_ascii=False), encoding="utf-8")

    leaky = leaky_split_demo(df)
    leaky.to_csv(out_dir / "shortcut_leaky_split_demo.csv", index=False)

    # resumen compacto
    ga95 = group_ab[group_ab["threshold_policy"] == "p95_benign_val"]
    sr95 = simple_rule[simple_rule["threshold_policy"] == "p95_benign_val"]
    summary = {
        "group_ablation_p95": {
            split: ga95[ga95["split"] == split][
                ["experiment", "group", "balanced_accuracy", "macro_f1", "pr_auc",
                 "fpr", "recall_attack"]
            ].round(4).to_dict(orient="records")
            for split in ("temporal", "grouped")
        },
        "best_simple_rules_p95": {
            split: sr95[sr95["split"] == split]
            .sort_values(["balanced_accuracy", "recall_attack"], ascending=False)
            .head(4)[["feature", "direction", "balanced_accuracy", "macro_f1",
                      "pr_auc", "fpr", "recall_attack"]]
            .round(4).to_dict(orient="records")
            for split in ("temporal", "grouped")
        },
        "best_two_sided_rules_p99": {
            split: two_sided[(two_sided["split"] == split) &
                             (two_sided["threshold_policy"] == "p99_benign_val")]
            .sort_values(["balanced_accuracy", "recall_attack"], ascending=False)
            .head(4)[["feature", "rule", "balanced_accuracy", "macro_f1",
                      "pr_auc", "fpr", "recall_attack", "roc_auc"]]
            .round(4).to_dict(orient="records")
            for split in ("temporal", "grouped")
        },
        "capture_leakage": {
            "attack_captures_per_family_counts": leakage["attack_captures_per_family_counts"],
            "total_attack_windows_inside_benign_time_range":
                leakage["attack_vs_benign_time"]["total_attack_windows_inside_benign_time_range"],
            "min_gap_seconds_to_benign_span":
                leakage["attack_vs_benign_time"]["min_gap_seconds"],
            "benign_max_day_drift_std":
                leakage["benign_day_drift"]["max_abs_day_mean_range_over_std"],
            "benign_max_pairwise_ks":
                leakage["benign_day_drift"]["max_pairwise_ks_statistic"],
            "capture_identifiability_macro_f1":
                leakage["capture_identifiability"]["macro_f1"],
            "benign_day_identifiability_macro_f1":
                leakage["benign_day_identifiability"]["macro_f1"],
            "benign_day_chance_accuracy":
                leakage["benign_day_identifiability"]["chance_accuracy"],
        },
        "overlap_stride": {
            "stride": overlap["meta"]["stride"],
            "overlap": overlap["meta"]["overlap"],
            "time_disjoint_fraction": overlap["time_disjoint"]["disjoint_fraction"],
            "overall_mean_abs_lag1": overlap["lag1_autocorrelation"]["overall_mean_abs_lag1"],
        },
        "leaky_split_demo": {
            scheme: leaky[leaky["scheme"] == scheme][
                ["balanced_accuracy", "macro_f1", "pr_auc", "recall_attack", "fpr"]
            ].mean().round(4).to_dict() for scheme in leaky["scheme"].unique()
        },
    }
    (out_dir / "shortcut_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float),
        encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args()
    df = pd.read_csv(args.data)
    summary = run(df, args.out_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
