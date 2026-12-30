"""Fase 0 — Auditoria de validez de los resultados del Bloque A.

Responde tres preguntas sobre AE-MQTT y los baselines:
1. Metricas threshold-free: ROC-AUC, PR-AUC, balanced accuracy optimo (Youden)
   y recall a FPR fijo (1 % y 5 %) usando el test.
2. Saturacion del umbral: cuanto se separan los scores de ataque del umbral
   calibrado con validacion benigna (p95/p99), cuanto ocupan las colas, si hay
   empates masivos y que ancho tiene la meseta de umbrales que da resultado
   perfecto.
3. Igualdad de condiciones: comparar todos los modelos a igual FPR (1 % y 5 %)
   calibrando el umbral con los benignos de test, y desglosar por familia de
   ataque.

Los scores se recalculan con la misma particion, semillas y arquitectura que
`src/baseline.py` (se importan sus funciones de entrenamiento). Se guardan en
`out/validity_scores_<split>.csv.gz` para permitir auditorias posteriores sin
reentrenar.

Uso:
    .venv\\Scripts\\python.exe -m src.validity_audit
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)

from .baseline import (ATTACK_TYPES, DATA, OUT, SEEDS, THRESHOLD_POLICIES,
                       _metrics, _scaler_fit, make_grouped_split,
                       make_temporal_split, train_ae, train_mlp)
from .features import FEATURE_NAMES

MODELS = ["AE_MQTT", "MLP", "RandomForest", "Mahalanobis", "PCA",
          "IsolationForest"]
EQUAL_FPR_TARGETS = [0.01, 0.05]


# ---------------------------------------------------------------------------
# Metricas threshold-free
# ---------------------------------------------------------------------------

def threshold_free_metrics(y_true, scores) -> dict:
    """Metricas que no dependen de un umbral elegido a mano."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    out = {
        "roc_auc": float(roc_auc_score(y, s)) if len(set(y)) > 1 else float("nan"),
        "pr_auc": float(average_precision_score(y, s)) if len(set(y)) > 1 else float("nan"),
    }
    if len(set(y)) > 1:
        fpr, tpr, thr = roc_curve(y, s, drop_intermediate=False)
        j = tpr - fpr
        i = int(np.argmax(j))
        out.update({
            "youden_j": float(j[i]),
            "best_balanced_acc": float((1.0 + j[i]) / 2.0),
            "youden_threshold": float(thr[i]) if np.isfinite(thr[i]) else float("nan"),
            "recall_at_fpr_1pct": float(tpr[fpr <= 0.01].max()) if (fpr <= 0.01).any() else 0.0,
            "recall_at_fpr_5pct": float(tpr[fpr <= 0.05].max()) if (fpr <= 0.05).any() else 0.0,
        })
        precision, recall, _ = precision_recall_curve(y, s)
        f1 = 2 * precision * recall / np.where(precision + recall > 0,
                                                precision + recall, 1.0)
        out["best_f1_oracle_test"] = float(np.max(f1))
    else:
        out.update({"youden_j": float("nan"), "best_balanced_acc": float("nan"),
                    "youden_threshold": float("nan"),
                    "recall_at_fpr_1pct": float("nan"),
                    "recall_at_fpr_5pct": float("nan"),
                    "best_f1_oracle_test": float("nan")})
    return out


def threshold_for_fpr(benign_scores, target_fpr: float) -> float:
    """Menor umbral alcanzable con FPR <= target_fpr (consciente de empates).

    Con scores discretos (p. ej. RandomForest) el cuantil ingenuo puede caer
    sobre un valor masivo (0.0) y disparar el FPR al 100 %. Aqui se recorre la
    lista ordenada ascendente y se toma el primer valor cuyo exceso no supere
    el cupo `floor(target_fpr * n)`; si no existe, se usa el maximo + epsilon.
    """
    b = np.sort(np.asarray(benign_scores, dtype=float))
    n = len(b)
    allowed = int(np.floor(target_fpr * n))
    for u in np.unique(b):
        if int((b >= u).sum()) <= allowed:
            return float(u)
    return float(np.nextafter(b.max(), np.inf))


def saturation_metrics(scores_val_benign, scores_test_benign,
                       scores_test_attack, threshold: float) -> dict:
    """Cuantifica la saturacion del umbral y su transferencia val -> test."""
    vb = np.asarray(scores_val_benign, dtype=float)
    tb = np.asarray(scores_test_benign, dtype=float)
    ta = np.asarray(scores_test_attack, dtype=float)
    nominal = float((vb >= threshold).mean())
    fpr_actual = float((tb >= threshold).mean())
    n_unique = int(len(np.unique(np.round(vb, 12))))
    out = {
        "threshold": float(threshold),
        "val_benign_exceedance": nominal,
        "test_benign_exceedance": fpr_actual,
        "val_benign_equal_threshold_frac": float((vb == threshold).mean()),
        "val_benign_unique_frac": float(n_unique / len(vb)) if len(vb) else float("nan"),
        "threshold_percentile_in_test_benign": float((tb < threshold).mean() * 100.0),
        "activation_saturated": bool(fpr_actual >= 0.95 or fpr_actual <= 0.0),
        "benign_val_test_ks": float(ks_2samp(vb, tb).statistic) if len(vb) and len(tb) else float("nan"),
    }
    if len(ta) == 0:
        out.update({
            "attack_recall": float("nan"), "attack_min": float("nan"),
            "attack_q10": float("nan"), "attack_median": float("nan"),
            "attack_max": float("nan"), "attack_median_over_threshold": float("nan"),
            "attack_min_over_threshold": float("nan"),
            "attack_above_benign_test_max_frac": float("nan"),
            "perfect_separation": False, "plateau_fraction": float("nan"),
        })
        return out
    out.update({
        "attack_recall": float((ta >= threshold).mean()),
        "attack_min": float(ta.min()),
        "attack_q10": float(np.percentile(ta, 10)),
        "attack_median": float(np.median(ta)),
        "attack_max": float(ta.max()),
        "attack_median_over_threshold": float(np.median(ta) / threshold)
        if threshold != 0 else float("nan"),
        "attack_min_over_threshold": float(ta.min() / threshold)
        if threshold != 0 else float("nan"),
        "attack_above_benign_test_max_frac": float((ta > tb.max()).mean()),
    })
    max_b, min_a = float(tb.max()), float(ta.min())
    all_scores = np.concatenate([tb, ta])
    rng = float(all_scores.max() - all_scores.min())
    if min_a > max_b:
        width = min_a - max_b
        out["perfect_separation"] = True
        out["plateau_width"] = width
        out["plateau_fraction"] = float(width / rng) if rng > 0 else float("nan")
    else:
        out["perfect_separation"] = False
        out["plateau_width"] = 0.0
        out["plateau_fraction"] = 0.0
    return out


def per_family_rows(y_true, scores, attack_types, threshold, policy) -> list[dict]:
    """Recall y distribucion de scores por familia de ataque (vs benigno)."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    at = np.asarray(attack_types)
    pred = (s >= threshold).astype(int)
    rows = []
    for fam in ATTACK_TYPES:
        m = (at == fam) & (y == 1)
        if m.sum() == 0:
            continue
        # one-vs-benign: fila de la familia + todos los benignos de test
        sub = m | (y == 0)
        ys, ss = y[sub], s[sub]
        row = {
            "attack_type": fam,
            "n": int(m.sum()),
            "recall": float(pred[m].mean()),
            "score_median": float(np.median(s[m])),
            "score_min": float(s[m].min()),
            "score_q10": float(np.percentile(s[m], 10)),
            "threshold": float(threshold),
            "median_over_threshold": float(np.median(s[m]) / threshold)
            if threshold != 0 else float("nan"),
            "pr_auc_vs_benign": float(average_precision_score(ys, ss)),
            "roc_auc_vs_benign": float(roc_auc_score(ys, ss)),
            "threshold_policy": policy,
        }
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Recalculo de scores (misma logica que src/baseline.py)
# ---------------------------------------------------------------------------

def collect_scores(scheme: str, df: pd.DataFrame) -> pd.DataFrame:
    """Entrena los 6 modelos por semilla y devuelve scores val+test en formato ancho."""
    va = df[df["split"] == "val"].reset_index(drop=True)
    te = df[df["split"] == "test"].reset_index(drop=True)
    tr = df[df["split"] == "train"].reset_index(drop=True)

    Xtr = tr[list(FEATURE_NAMES)].to_numpy(dtype=float)
    ytr = tr["label"].to_numpy(dtype=int)
    Xva = va[list(FEATURE_NAMES)].to_numpy(dtype=float)
    yva = va["label"].to_numpy(dtype=int)
    Xte = te[list(FEATURE_NAMES)].to_numpy(dtype=float)
    btr = ytr == 0
    bva = yva == 0

    meta_cols = ["window_id", "capture_id", "attack_type", "label", "timestamp"]
    meta = pd.concat([
        va[meta_cols].assign(partition="val"),
        te[meta_cols].assign(partition="test"),
    ], ignore_index=True)

    for seed in SEEDS:
        # AE-MQTT benigno
        X_val_ae = Xva[bva] if bva.sum() > 0 else Xtr[btr][: max(1, min(5000, int(btr.sum())))]
        mean_ae, std_ae = _scaler_fit(Xtr[btr])
        Ztr = (Xtr[btr] - mean_ae) / std_ae
        Zva = (X_val_ae - mean_ae) / std_ae
        Zva_all = (Xva - mean_ae) / std_ae
        Zte = (Xte - mean_ae) / std_ae
        ae = train_ae(Ztr, Zva, seed)
        meta[f"AE_MQTT_s{seed}"] = np.concatenate([
            np.mean((Zva_all - ae.predict(Zva_all, verbose=0)) ** 2, axis=1),
            np.mean((Zte - ae.predict(Zte, verbose=0)) ** 2, axis=1),
        ])
        print(f"[{scheme}] seed={seed} AE_MQTT scores listos", flush=True)

        # MLP supervisado
        mean_m, std_m = _scaler_fit(Xtr)
        Zva_m = (Xva - mean_m) / std_m
        Zte_m = (Xte - mean_m) / std_m
        mlp, _ = train_mlp((Xtr - mean_m) / std_m, ytr, Zva_m, yva, seed)
        meta[f"MLP_s{seed}"] = np.concatenate([
            mlp.predict(Zva_m, verbose=0).ravel(),
            mlp.predict(Zte_m, verbose=0).ravel(),
        ])
        print(f"[{scheme}] seed={seed} MLP scores listos", flush=True)

        # Random Forest
        rf = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                    random_state=seed, n_jobs=-1)
        rf.fit(Xtr, ytr)
        meta[f"RandomForest_s{seed}"] = np.concatenate([
            rf.predict_proba(Xva)[:, 1],
            rf.predict_proba(Xte)[:, 1],
        ])

        # Mahalanobis benigno
        mean_h, std_h = _scaler_fit(Xtr[btr])
        Ztr_h = (Xtr[btr] - mean_h) / std_h
        Zva_h = (Xva - mean_h) / std_h
        Zte_h = (Xte - mean_h) / std_h
        mu = Ztr_h.mean(axis=0)
        cov = np.cov(Ztr_h, rowvar=False) + np.eye(Ztr_h.shape[1]) * 1e-6
        inv = np.linalg.inv(cov)

        def _maha(Z):
            d = Z - mu
            return np.einsum("ij,jk,ik->i", d, inv, d)

        meta[f"Mahalanobis_s{seed}"] = np.concatenate([_maha(Zva_h), _maha(Zte_h)])

        # PCA reconstruccion benigna
        mean_p, std_p = _scaler_fit(Xtr[btr])
        Ztr_p = (Xtr[btr] - mean_p) / std_p
        Zva_p = (Xva - mean_p) / std_p
        Zte_p = (Xte - mean_p) / std_p
        pca = PCA(n_components=min(6, Ztr_p.shape[1] - 1), random_state=seed)
        pca.fit(Ztr_p)

        def _pca_err(Z):
            R = pca.inverse_transform(pca.transform(Z))
            return np.mean((Z - R) ** 2, axis=1)

        meta[f"PCA_s{seed}"] = np.concatenate([_pca_err(Zva_p), _pca_err(Zte_p)])

        # Isolation Forest benigno
        iso = IsolationForest(n_estimators=200, contamination="auto",
                              random_state=seed, n_jobs=-1)
        iso.fit(Ztr_h)
        meta[f"IsolationForest_s{seed}"] = np.concatenate([
            -iso.decision_function(Zva_h),
            -iso.decision_function(Zte_h),
        ])
        print(f"[{scheme}] seed={seed} RF/Mahalanobis/PCA/IForest listos", flush=True)
    return meta


# ---------------------------------------------------------------------------
# Analisis a partir de los scores guardados
# ---------------------------------------------------------------------------

def analyze_scores(scheme: str, meta: pd.DataFrame) -> dict:
    """Genera las tablas de la auditoria de validez para un split."""
    va = meta[meta["partition"] == "val"]
    te = meta[meta["partition"] == "test"]
    yva = va["label"].to_numpy(dtype=int)
    yte = te["label"].to_numpy(dtype=int)
    at_te = te["attack_type"].to_numpy()

    tf_rows, sat_rows, fam_rows, eq_rows = [], [], [], []
    for model in MODELS:
        for seed in SEEDS:
            col = f"{model}_s{seed}"
            s_va = va[col].to_numpy(dtype=float)
            s_te = te[col].to_numpy(dtype=float)
            s_va_b = s_va[yva == 0]
            s_te_b = s_te[yte == 0]
            s_te_a = s_te[yte == 1]

            tf = threshold_free_metrics(yte, s_te)
            tf.update({"split": scheme, "model": model, "seed": seed})
            tf_rows.append(tf)

            for policy, pct in THRESHOLD_POLICIES:
                thr = float(np.percentile(s_va_b, pct))
                m = _metrics(yte, s_te, thr, at_te, policy)
                sat = saturation_metrics(s_va_b, s_te_b, s_te_a, thr)
                row = {
                    "split": scheme, "model": model, "seed": seed,
                    "threshold_policy": policy,
                    "balanced_accuracy": m["balanced_accuracy"],
                    "macro_f1": m["macro_f1"],
                    "pr_auc": m["pr_auc"],
                    "fpr": m["fpr"],
                    "recall_attack": m["recall_attack"],
                    "precision_attack": m["precision_attack"],
                    "tp": m["tp"], "fp": m["fp"], "fn": m["fn"], "tn": m["tn"],
                    **sat,
                }
                sat_rows.append(row)
                for fr in per_family_rows(yte, s_te, at_te, thr, policy):
                    fr.update({"split": scheme, "model": model, "seed": seed})
                    fam_rows.append(fr)

            for target in EQUAL_FPR_TARGETS:
                thr = threshold_for_fpr(s_te_b, target)
                m = _metrics(yte, s_te, thr, at_te, f"test_benign_q{int(target * 100)}")
                row = {
                    "split": scheme, "model": model, "seed": seed,
                    "target_fpr": target,
                    "realized_fpr": m["fpr"],
                    "balanced_accuracy": m["balanced_accuracy"],
                    "macro_f1": m["macro_f1"],
                    "pr_auc": m["pr_auc"],
                    "recall_attack": m["recall_attack"],
                    "precision_attack": m["precision_attack"],
                    "threshold": thr,
                    "tp": m["tp"], "fp": m["fp"], "fn": m["fn"], "tn": m["tn"],
                }
                eq_rows.append(row)
    return {
        "threshold_free": pd.DataFrame(tf_rows),
        "saturation": pd.DataFrame(sat_rows),
        "per_family": pd.DataFrame(fam_rows),
        "equal_fpr": pd.DataFrame(eq_rows),
    }


def _summarize(df: pd.DataFrame, keys: list[str], drop: list[str]) -> pd.DataFrame:
    num = [c for c in df.columns
           if c not in keys + drop and pd.api.types.is_numeric_dtype(df[c])]
    s = df.groupby(keys)[num].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    return s.reset_index()


def run(df: pd.DataFrame, out_dir: Path = OUT, reuse_scores: bool = False) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    temporal, _ = make_temporal_split(df)
    grouped, _ = make_grouped_split(df)
    tables = {}
    for scheme, data in [("temporal", temporal), ("grouped", grouped)]:
        scores_path = out_dir / f"validity_scores_{scheme}.csv.gz"
        if reuse_scores and scores_path.exists():
            meta = pd.read_csv(scores_path)
            print(f"[{scheme}] scores reutilizados de {scores_path}", flush=True)
        else:
            meta = collect_scores(scheme, data)
            meta.to_csv(scores_path, index=False, compression="gzip")
            print(f"[{scheme}] scores guardados en {scores_path}", flush=True)
        tables[scheme] = analyze_scores(scheme, meta)

    tf = pd.concat([tables[s]["threshold_free"] for s in tables], ignore_index=True)
    sat = pd.concat([tables[s]["saturation"] for s in tables], ignore_index=True)
    fam = pd.concat([tables[s]["per_family"] for s in tables], ignore_index=True)
    eq = pd.concat([tables[s]["equal_fpr"] for s in tables], ignore_index=True)

    tf.to_csv(out_dir / "validity_threshold_free.csv", index=False)
    sat.to_csv(out_dir / "validity_saturation.csv", index=False)
    fam.to_csv(out_dir / "validity_per_family.csv", index=False)
    eq.to_csv(out_dir / "validity_equal_fpr.csv", index=False)

    tf_sum = _summarize(tf, ["split", "model"], ["seed"])
    sat_sum = _summarize(sat, ["split", "model", "threshold_policy"], ["seed"])
    eq_sum = _summarize(eq, ["split", "model", "target_fpr"], ["seed"])
    tf_sum.to_csv(out_dir / "validity_threshold_free_summary.csv", index=False)
    sat_sum.to_csv(out_dir / "validity_saturation_summary.csv", index=False)
    eq_sum.to_csv(out_dir / "validity_equal_fpr_summary.csv", index=False)

    # resumen compacto para leer de un vistazo
    summary = {}
    for split in ("temporal", "grouped"):
        t = tf[tf["split"] == split]
        e = eq[eq["split"] == split]
        s = sat[(sat["split"] == split) & (sat["model"] == "AE_MQTT")]
        block = {
            "threshold_free_mean": {
                m: {
                    "roc_auc": float(t[t["model"] == m]["roc_auc"].mean()),
                    "pr_auc": float(t[t["model"] == m]["pr_auc"].mean()),
                    "best_balanced_acc": float(t[t["model"] == m]["best_balanced_acc"].mean()),
                    "recall_at_fpr_1pct": float(t[t["model"] == m]["recall_at_fpr_1pct"].mean()),
                    "recall_at_fpr_5pct": float(t[t["model"] == m]["recall_at_fpr_5pct"].mean()),
                } for m in MODELS
            },
            "equal_fpr_recall_mean": {
                m: {
                    f"fpr_{int(target * 100)}pct": float(
                        e[(e["model"] == m) & (e["target_fpr"] == target)]["recall_attack"].mean())
                    for target in EQUAL_FPR_TARGETS
                } for m in MODELS
            },
            "ae_saturation": {
                pol: {
                    "fpr_mean": float(s[s["threshold_policy"] == pol]["fpr"].mean()),
                    "recall_mean": float(s[s["threshold_policy"] == pol]["recall_attack"].mean()),
                    "benign_val_test_ks": float(s[s["threshold_policy"] == pol]["benign_val_test_ks"].mean()),
                    "plateau_fraction_mean": float(s[s["threshold_policy"] == pol]["plateau_fraction"].mean()),
                    "attack_above_benign_max_frac_mean": float(
                        s[s["threshold_policy"] == pol]["attack_above_benign_test_max_frac"].mean()),
                    "attack_median_over_threshold_mean": float(
                        s[s["threshold_policy"] == pol]["attack_median_over_threshold"].mean()),
                } for pol in ("p95_benign_val", "p99_benign_val")
            },
        }
        summary[split] = block
    (out_dir / "validity_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float),
        encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--reuse-scores", action="store_true",
                    help="reutiliza out/validity_scores_<split>.csv.gz sin reentrenar")
    args = ap.parse_args()
    df = pd.read_csv(args.data)
    summary = run(df, args.out_dir, reuse_scores=args.reuse_scores)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
