"""Bloque A: baseline MQTT-STF / AE-MQTT sobre MQTTset.

Incluye:
- Split temporal con purge y split agrupado por captura/dia.
- Auditoria del purge (ventanas descartadas en cada frontera).
- Modelo principal AE-MQTT (autoencoder denso 12->32->16->8->16->32->12).
- Comparaciones: MLP, Random Forest, Mahalanobis, PCA e Isolation Forest.
- Umbrales p95 y p99 calibrados SOLO con validacion benigna.
- Metricas: balanced accuracy, macro-F1, PR-AUC, FPR, precision/recall/F1
  por clase, matriz de confusion y recall por familia de ataque.
- Ablacion: una caracteristica sola (Mahalanobis 1D) y drop-one con AE-MQTT.
- Comparacion de activacion de salida del AE: linear vs tanh.
- 3 semillas fijas: 42, 43, 44.

Uso:
    .venv\\Scripts\\python.exe -m src.baseline
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score)

from .features import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "mqttset_windows.csv"
OUT = ROOT / "out"
MODELS = ROOT / "models"
SEEDS = [42, 43, 44]
PURGE = 50
WINDOW = 50
ATTACK_TYPES = ["flood", "malaria", "malformed", "bruteforce", "slowite"]
THRESHOLD_POLICIES = [("p95_benign_val", 95.0), ("p99_benign_val", 99.0)]
AE_OUTPUT_ACTIVATION = "linear"


def _counts(df: pd.DataFrame) -> dict:
    return {
        "total": int(len(df)),
        "benign": int((df["label"] == 0).sum()),
        "attack": int((df["label"] == 1).sum()),
        "attack_types": {str(k): int(v) for k, v in
                         df.loc[df["label"] == 1, "attack_type"].value_counts().items()},
    }


def make_temporal_split(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    d = df.sort_values(["timestamp", "window_id"], kind="mergesort").reset_index(drop=True)
    n = len(d)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)
    train_end = n_train
    val_start = train_end + PURGE
    val_end = val_start + n_val
    test_start = val_end + PURGE
    parts = []
    for name, a, b in [("train", 0, train_end), ("val", val_start, val_end),
                       ("test", test_start, n)]:
        p = d.iloc[a:b].copy()
        p["split"] = name
        parts.append(p)
    out = pd.concat(parts, ignore_index=True)
    manifest = {
        "scheme": "temporal_purge",
        "purge_windows": PURGE,
        "split_rule": "70/15/15 sobre timestamp ascendente; se descartan 50 ventanas en cada frontera",
        "n_windows_sorted": int(n),
        "counts": {s: _counts(out[out["split"] == s]) for s in ("train", "val", "test")},
    }
    return out, manifest


def make_grouped_split(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    d = df.copy()
    day = pd.to_datetime(d["timestamp"], unit="ms", utc=True).dt.strftime("%Y-%m-%d")
    d["group"] = np.where(d["label"] == 1,
                          "attack_" + d["attack_type"].astype(str),
                          "legit_day_" + day.astype(str))
    legit_days = sorted(g for g in d["group"].unique() if str(g).startswith("legit_day_"))
    if len(legit_days) < 3:
        raise RuntimeError("se necesitan al menos 3 dias benignos para el split agrupado")
    test_groups = {legit_days[-1], "attack_malaria", "attack_malformed"}
    val_groups = {legit_days[-2], "attack_flood"}
    train_groups = set(d["group"].unique()) - test_groups - val_groups
    d["split"] = np.where(d["group"].isin(train_groups), "train",
                  np.where(d["group"].isin(val_groups), "val", "test"))
    manifest = {
        "scheme": "grouped_capture_day",
        "split_rule": "grupos = dias benignos + captura de ataque; ningun grupo cruza particiones",
        "groups": {"train": sorted(train_groups), "val": sorted(val_groups),
                   "test": sorted(test_groups)},
        "counts": {s: _counts(d[d["split"] == s]) for s in ("train", "val", "test")},
    }
    return d, manifest


def audit_temporal_purge(df: pd.DataFrame) -> dict:
    """Documenta exactamente las 100 ventanas descartadas por el purge."""
    d = df.sort_values(["timestamp", "window_id"], kind="mergesort").reset_index(drop=True)
    n = len(d)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)
    train_end = n_train
    val_start = train_end + PURGE
    val_end = val_start + n_val
    test_start = val_end + PURGE

    def _range(a: int, b: int, between: str) -> dict:
        part = d.iloc[a:b]
        return {
            "between": between,
            "count": int(len(part)),
            "start_index": int(a),
            "end_index": int(b - 1),
            "window_id_first": str(part["window_id"].iloc[0]) if len(part) else None,
            "window_id_last": str(part["window_id"].iloc[-1]) if len(part) else None,
            "ts_start": float(part["timestamp"].iloc[0]) if len(part) else None,
            "ts_end": float(part["timestamp"].iloc[-1]) if len(part) else None,
            "attack_windows_dropped": int((part["label"] == 1).sum()) if len(part) else 0,
        }

    dropped = [
        _range(train_end, val_start, "train-val"),
        _range(val_end, test_start, "val-test"),
    ]
    train_n, val_n, test_n = train_end, val_end - val_start, n - test_start
    sum_parts = train_n + val_n + test_n
    return {
        "scheme": "temporal_purge",
        "total_windows": int(n),
        "purge_windows_per_boundary": PURGE,
        "purge_unit": "ventanas completas (no mensajes)",
        "partition_sizes": {"train": int(train_n), "val": int(val_n), "test": int(test_n)},
        "sum_partitions": int(sum_parts),
        "missing_windows": int(n - sum_parts),
        "missing_equals_purge": bool(n - sum_parts == 2 * PURGE),
        "dropped": dropped,
        "total_dropped": int(sum(x["count"] for x in dropped)),
        "temporal_order_check": bool(
            d.iloc[train_end - 1]["timestamp"] < d.iloc[val_start]["timestamp"]
            and d.iloc[val_end - 1]["timestamp"] < d.iloc[test_start]["timestamp"]
        ),
        "note": ("Las 100 ventanas faltantes son exactamente las 50 de purge "
                 "en cada frontera train-val y val-test; no se pierde ninguna otra."),
    }


def audit_grouped_split(df: pd.DataFrame, grouped: pd.DataFrame) -> dict:
    d = grouped.copy()
    sizes = {s: int((d["split"] == s).sum()) for s in ("train", "val", "test")}
    groups = {s: set(d.loc[d["split"] == s, "group"]) for s in ("train", "val", "test")}
    overlap = bool((groups["train"] & groups["test"]) or
                   (groups["train"] & groups["val"]) or
                   (groups["val"] & groups["test"]))
    return {
        "scheme": "grouped_capture_day",
        "total_windows": int(len(df)),
        "partition_sizes": sizes,
        "sum_partitions": int(sum(sizes.values())),
        "missing_windows": int(len(df) - sum(sizes.values())),
        "group_overlap": overlap,
        "note": "El split agrupado no descarta ventanas; cada grupo cae en una sola particion.",
    }


def _metrics(y_true, scores, threshold, attack_types, threshold_policy="") -> dict:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    pred = (s >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision_attack = float(tp / (tp + fp)) if (tp + fp) else 0.0
    precision_benign = float(tn / (tn + fn)) if (tn + fn) else 0.0
    recall_attack = float(tp / (tp + fn)) if (tp + fn) else 0.0
    recall_benign = float(tn / (tn + fp)) if (tn + fp) else 0.0
    f1_attack = float(2 * precision_attack * recall_attack /
                      (precision_attack + recall_attack)) if (precision_attack + recall_attack) else 0.0
    f1_benign = float(2 * precision_benign * recall_benign /
                      (precision_benign + recall_benign)) if (precision_benign + recall_benign) else 0.0
    out = {
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "pr_auc": float(average_precision_score(y, s)) if len(set(y)) > 1 else float("nan"),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "recall_attack": recall_attack,
        "recall_benign": recall_benign,
        "precision_attack": precision_attack,
        "precision_benign": precision_benign,
        "f1_attack": f1_attack,
        "f1_benign": f1_benign,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "threshold": float(threshold),
        "threshold_policy": threshold_policy,
        "n_test": int(len(y)),
        "n_test_attack": int((y == 1).sum()),
        "n_test_benign": int((y == 0).sum()),
    }
    for at in ATTACK_TYPES:
        m = (np.asarray(attack_types) == at) & (y == 1)
        out[f"n_test_{at}"] = int(m.sum())
        if m.sum() > 0:
            out[f"recall_{at}"] = float((pred[m] == 1).mean())
        else:
            out[f"recall_{at}"] = float("nan")
    return out


def _scaler_fit(X):
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return mean, std


def _tf_seed(seed):
    import tensorflow as tf
    import keras
    tf.random.set_seed(seed)
    keras.utils.set_random_seed(seed)
    np.random.seed(seed)


def train_ae(X_train_benign, X_val_benign, seed, save_path=None,
             output_activation=AE_OUTPUT_ACTIVATION, return_history=False):
    import keras
    _tf_seed(seed)
    model = keras.Sequential([
        keras.layers.Input(shape=(X_train_benign.shape[1],)),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(8, activation="relu"),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(X_train_benign.shape[1], activation=output_activation),
    ])
    model.compile(optimizer="adam", loss="mse")
    cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                         restore_best_weights=True)]
    history = model.fit(X_train_benign, X_train_benign,
                        validation_data=(X_val_benign, X_val_benign),
                        epochs=60, batch_size=256, verbose=0, callbacks=cb)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(save_path)
    if return_history:
        return model, history
    return model


def train_mlp(X_train, y_train, X_val, y_val, seed):
    import keras
    _tf_seed(seed)
    model = keras.Sequential([
        keras.layers.Input(shape=(X_train.shape[1],)),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy",
                  metrics=[keras.metrics.AUC(name="auc")])
    n0 = int((y_train == 0).sum())
    n1 = int((y_train == 1).sum())
    w1 = min(100.0, max(1.0, n0 / max(n1, 1)))
    has_both = len(set(np.asarray(y_val).astype(int).tolist())) > 1
    monitor = "val_auc" if has_both else "val_loss"
    mode = "max" if has_both else "min"
    cb = [keras.callbacks.EarlyStopping(monitor=monitor, mode=mode,
                                         patience=10, restore_best_weights=True)]
    hist = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                     epochs=120, batch_size=256, verbose=0, callbacks=cb,
                     class_weight={0: 1.0, 1: w1})
    vals = hist.history.get(monitor, [])
    best_epoch = (int(np.argmax(vals)) + 1) if mode == "max" else (int(np.argmin(vals)) + 1)
    info = {
        "monitor": monitor,
        "best_epoch": best_epoch,
        "class_weight_1": float(w1),
        "val_monitor_best": float(vals[best_epoch - 1]) if vals else float("nan"),
        "epochs_run": int(len(vals)),
    }
    return model, info


def evaluate_split(df: pd.DataFrame, scheme: str) -> tuple[list[dict], list[dict]]:
    rows: list[dict] = []
    mlp_debug: list[dict] = []
    for seed in SEEDS:
        tr = df[df["split"] == "train"]
        va = df[df["split"] == "val"]
        te = df[df["split"] == "test"]
        Xtr = tr[list(FEATURE_NAMES)].to_numpy(dtype=float)
        ytr = tr["label"].to_numpy(dtype=int)
        Xva = va[list(FEATURE_NAMES)].to_numpy(dtype=float)
        yva = va["label"].to_numpy(dtype=int)
        Xte = te[list(FEATURE_NAMES)].to_numpy(dtype=float)
        yte = te["label"].to_numpy(dtype=int)
        at_te = te["attack_type"].to_numpy()

        # --- AE-MQTT: solo benigno ---
        btr = ytr == 0
        bva = yva == 0
        X_val_ae = Xva[bva] if bva.sum() > 0 else Xtr[btr][: max(1, min(5000, int(btr.sum())))]
        mean_ae, std_ae = _scaler_fit(Xtr[btr])
        Ztr = (Xtr[btr] - mean_ae) / std_ae
        Zva = (X_val_ae - mean_ae) / std_ae
        Zte = (Xte - mean_ae) / std_ae
        save_path = MODELS / "AE_MQTT_fp32.keras" if seed == SEEDS[0] else None
        ae = train_ae(Ztr, Zva, seed, save_path=save_path)
        s_va = np.mean((Zva - ae.predict(Zva, verbose=0)) ** 2, axis=1)
        s_te = np.mean((Zte - ae.predict(Zte, verbose=0)) ** 2, axis=1)
        thresholds = {name: float(np.percentile(s_va, p))
                      for name, p in THRESHOLD_POLICIES}
        for name, thr in thresholds.items():
            m = _metrics(yte, s_te, thr, at_te, name)
            m.update({"split": scheme, "model": "AE_MQTT", "seed": seed})
            rows.append(m)
            if seed == SEEDS[0] and name == "p95_benign_val":
                print(f"[{scheme}] AE_MQTT seed={seed} thr={thr:.6f} "
                      f"bal_acc={m['balanced_accuracy']:.4f} macro_f1={m['macro_f1']:.4f} "
                      f"pr_auc={m['pr_auc']:.4f} fpr={m['fpr']:.4f} "
                      f"prec_att={m['precision_attack']:.4f}")
        if seed == SEEDS[0]:
            (MODELS / "AE_MQTT_scaler.json").write_text(json.dumps({
                "features": FEATURE_NAMES,
                "mean": mean_ae.tolist(), "std": std_ae.tolist(),
                "threshold_p95_benign_val": thresholds["p95_benign_val"],
                "threshold_p99_benign_val": thresholds["p99_benign_val"],
                "architecture": "12-32-16-8-16-32-12 relu/linear",
                "output_activation": AE_OUTPUT_ACTIVATION,
            }, indent=2), encoding="utf-8")

        # --- MLP supervisado ---
        mean_m, std_m = _scaler_fit(Xtr)
        Ztr_m = (Xtr - mean_m) / std_m
        Zva_m = (Xva - mean_m) / std_m
        Zte_m = (Xte - mean_m) / std_m
        mlp, mlp_info = train_mlp(Ztr_m, ytr, Zva_m, yva, seed)
        p_te = mlp.predict(Zte_m, verbose=0).ravel()
        m = _metrics(yte, p_te, 0.5, at_te, "fixed_0.5")
        m.update({"split": scheme, "model": "MLP", "seed": seed})
        rows.append(m)
        mlp_debug.append({"split": scheme, "seed": seed, **mlp_info,
                          "n_test_predicted_positive": int((p_te >= 0.5).sum()),
                          "recall_attack": m["recall_attack"],
                          "pr_auc": m["pr_auc"]})
        if seed == SEEDS[0]:
            print(f"[{scheme}] MLP seed={seed} monitor={mlp_info['monitor']} "
                  f"best_epoch={mlp_info['best_epoch']} bal_acc={m['balanced_accuracy']:.4f} "
                  f"pr_auc={m['pr_auc']:.4f} recall={m['recall_attack']:.4f}")

        # --- Random Forest ---
        rf = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                    random_state=seed, n_jobs=-1)
        rf.fit(Xtr, ytr)
        p_rf = rf.predict_proba(Xte)[:, 1]
        m = _metrics(yte, p_rf, 0.5, at_te, "fixed_0.5")
        m.update({"split": scheme, "model": "RandomForest", "seed": seed})
        rows.append(m)
        if seed == SEEDS[0]:
            print(f"[{scheme}] RF seed={seed} bal_acc={m['balanced_accuracy']:.4f} "
                  f"pr_auc={m['pr_auc']:.4f} recall={m['recall_attack']:.4f}")

        # --- Mahalanobis (benigno) ---
        mean_h, std_h = _scaler_fit(Xtr[btr])
        Ztr_h = (Xtr[btr] - mean_h) / std_h
        Zva_h = (X_val_ae - mean_h) / std_h
        Zte_h = (Xte - mean_h) / std_h
        mu = Ztr_h.mean(axis=0)
        cov = np.cov(Ztr_h, rowvar=False) + np.eye(Ztr_h.shape[1]) * 1e-6
        inv = np.linalg.inv(cov)
        def maha(Z):
            d = Z - mu
            return np.einsum("ij,jk,ik->i", d, inv, d)
        s_va_h = maha(Zva_h)
        s_te_h = maha(Zte_h)
        for name, p in THRESHOLD_POLICIES:
            thr_h = float(np.percentile(s_va_h, p))
            m = _metrics(yte, s_te_h, thr_h, at_te, name)
            m.update({"split": scheme, "model": "Mahalanobis", "seed": seed})
            rows.append(m)
        if seed == SEEDS[0]:
            m = _metrics(yte, s_te_h, float(np.percentile(s_va_h, 95)), at_te, "p95_benign_val")
            print(f"[{scheme}] Mahalanobis seed={seed} bal_acc={m['balanced_accuracy']:.4f} "
                  f"pr_auc={m['pr_auc']:.4f} recall={m['recall_attack']:.4f}")

        # --- PCA (reconstruccion, benigno) ---
        mean_p, std_p = _scaler_fit(Xtr[btr])
        Ztr_p = (Xtr[btr] - mean_p) / std_p
        Zva_p = (X_val_ae - mean_p) / std_p
        Zte_p = (Xte - mean_p) / std_p
        pca = PCA(n_components=min(6, Ztr_p.shape[1] - 1), random_state=seed)
        pca.fit(Ztr_p)
        def pca_err(Z):
            R = pca.inverse_transform(pca.transform(Z))
            return np.mean((Z - R) ** 2, axis=1)
        s_va_p = pca_err(Zva_p)
        s_te_p = pca_err(Zte_p)
        for name, p in THRESHOLD_POLICIES:
            thr_p = float(np.percentile(s_va_p, p))
            m = _metrics(yte, s_te_p, thr_p, at_te, name)
            m.update({"split": scheme, "model": "PCA", "seed": seed})
            rows.append(m)
        if seed == SEEDS[0]:
            m = _metrics(yte, s_te_p, float(np.percentile(s_va_p, 95)), at_te, "p95_benign_val")
            print(f"[{scheme}] PCA seed={seed} bal_acc={m['balanced_accuracy']:.4f} "
                  f"pr_auc={m['pr_auc']:.4f} recall={m['recall_attack']:.4f}")

        # --- Isolation Forest (benigno) ---
        iso = IsolationForest(n_estimators=200, contamination="auto",
                              random_state=seed, n_jobs=-1)
        iso.fit(Ztr_h)
        s_va_i = -iso.decision_function(Zva_h)
        s_te_i = -iso.decision_function(Zte_h)
        for name, p in THRESHOLD_POLICIES:
            thr_i = float(np.percentile(s_va_i, p))
            m = _metrics(yte, s_te_i, thr_i, at_te, name)
            m.update({"split": scheme, "model": "IsolationForest", "seed": seed})
            rows.append(m)
        if seed == SEEDS[0]:
            m = _metrics(yte, s_te_i, float(np.percentile(s_va_i, 95)), at_te, "p95_benign_val")
            print(f"[{scheme}] IsolationForest seed={seed} bal_acc={m['balanced_accuracy']:.4f} "
                  f"pr_auc={m['pr_auc']:.4f} recall={m['recall_attack']:.4f}")
    return rows, mlp_debug


def run_activation_comparison(df: pd.DataFrame, scheme: str) -> list[dict]:
    rows = []
    for seed in SEEDS:
        tr = df[df["split"] == "train"]
        va = df[df["split"] == "val"]
        te = df[df["split"] == "test"]
        Xtr = tr[list(FEATURE_NAMES)].to_numpy(dtype=float)
        ytr = tr["label"].to_numpy(dtype=int)
        Xva = va[list(FEATURE_NAMES)].to_numpy(dtype=float)
        yva = va["label"].to_numpy(dtype=int)
        Xte = te[list(FEATURE_NAMES)].to_numpy(dtype=float)
        yte = te["label"].to_numpy(dtype=int)
        at_te = te["attack_type"].to_numpy()
        btr = ytr == 0
        bva = yva == 0
        X_val_ae = Xva[bva] if bva.sum() > 0 else Xtr[btr][: max(1, min(5000, int(btr.sum())))]
        mean_ae, std_ae = _scaler_fit(Xtr[btr])
        Ztr = (Xtr[btr] - mean_ae) / std_ae
        Zva = (X_val_ae - mean_ae) / std_ae
        Zte = (Xte - mean_ae) / std_ae
        for act in ("linear", "tanh"):
            ae = train_ae(Ztr, Zva, seed, output_activation=act)
            s_va = np.mean((Zva - ae.predict(Zva, verbose=0)) ** 2, axis=1)
            s_te = np.mean((Zte - ae.predict(Zte, verbose=0)) ** 2, axis=1)
            thr = float(np.percentile(s_va, 95))
            m = _metrics(yte, s_te, thr, at_te, "p95_benign_val")
            m.update({"split": scheme, "model": "AE_MQTT", "seed": seed,
                      "output_activation": act})
            rows.append(m)
    return rows


def run_ablation(df: pd.DataFrame, scheme: str) -> list[dict]:
    """Ablacion: una caracteristica sola (Mahalanobis 1D) y drop-one con AE-MQTT."""
    rows = []
    tr = df[df["split"] == "train"]
    va = df[df["split"] == "val"]
    te = df[df["split"] == "test"]
    ytr = tr["label"].to_numpy(dtype=int)
    yva = va["label"].to_numpy(dtype=int)
    yte = te["label"].to_numpy(dtype=int)
    at_te = te["attack_type"].to_numpy()
    btr = ytr == 0
    bva = yva == 0

    # 1) una caracteristica sola: Mahalanobis 1D (determinista)
    for f in FEATURE_NAMES:
        Xtr = tr[[f]].to_numpy(dtype=float)
        Xva = va[[f]].to_numpy(dtype=float)
        Xte = te[[f]].to_numpy(dtype=float)
        X_val_ae = Xva[bva] if bva.sum() > 0 else Xtr[btr][: max(1, min(5000, int(btr.sum())))]
        mean, std = _scaler_fit(Xtr[btr])
        Ztr = (Xtr[btr] - mean) / std
        Zva = (X_val_ae - mean) / std
        Zte = (Xte - mean) / std
        s_va = (Zva ** 2).mean(axis=1)
        s_te = (Zte ** 2).mean(axis=1)
        for name, p in THRESHOLD_POLICIES:
            thr = float(np.percentile(s_va, p))
            m = _metrics(yte, s_te, thr, at_te, name)
            m.update({"split": scheme, "experiment": "only_feature",
                      "feature": f, "model": "Mahalanobis_1D", "seed": 0})
            rows.append(m)

    # 2) drop-one con AE-MQTT (3 semillas, umbral p95)
    for f in FEATURE_NAMES:
        feats = [x for x in FEATURE_NAMES if x != f]
        for seed in SEEDS:
            Xtr = tr[feats].to_numpy(dtype=float)
            Xva = va[feats].to_numpy(dtype=float)
            Xte = te[feats].to_numpy(dtype=float)
            X_val_ae = Xva[bva] if bva.sum() > 0 else Xtr[btr][: max(1, min(5000, int(btr.sum())))]
            mean, std = _scaler_fit(Xtr[btr])
            Ztr = (Xtr[btr] - mean) / std
            Zva = (X_val_ae - mean) / std
            Zte = (Xte - mean) / std
            ae = train_ae(Ztr, Zva, seed)
            s_va = np.mean((Zva - ae.predict(Zva, verbose=0)) ** 2, axis=1)
            s_te = np.mean((Zte - ae.predict(Zte, verbose=0)) ** 2, axis=1)
            thr = float(np.percentile(s_va, 95))
            m = _metrics(yte, s_te, thr, at_te, "p95_benign_val")
            m.update({"split": scheme, "experiment": "drop_feature",
                      "feature": f, "model": "AE_MQTT", "seed": seed})
            rows.append(m)
    return rows


def main() -> int:
    OUT.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    df = pd.read_csv(DATA)
    temporal, man_t = make_temporal_split(df)
    grouped, man_g = make_grouped_split(df)
    (ROOT / "data" / "processed" / "splits_temporal.json").write_text(
        json.dumps(man_t, indent=2, ensure_ascii=False), encoding="utf-8")
    (ROOT / "data" / "processed" / "splits_grouped.json").write_text(
        json.dumps(man_g, indent=2, ensure_ascii=False), encoding="utf-8")
    audit = {
        "temporal": audit_temporal_purge(df),
        "grouped": audit_grouped_split(df, grouped),
    }
    (OUT / "split_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print("AUDIT TEMPORAL:", json.dumps(audit["temporal"], ensure_ascii=False))
    print("AUDIT AGRUPADO:", json.dumps(audit["grouped"], ensure_ascii=False))

    split_rows = []
    for scheme, man in [("temporal", man_t), ("grouped", man_g)]:
        for part, c in man["counts"].items():
            row = {"scheme": scheme, "partition": part, "total": c["total"],
                   "benign": c["benign"], "attack": c["attack"]}
            for at in ATTACK_TYPES:
                row[f"attack_{at}"] = c["attack_types"].get(at, 0)
            split_rows.append(row)
    pd.DataFrame(split_rows).to_csv(OUT / "split_summary.csv", index=False)

    rows: list[dict] = []
    mlp_debug: list[dict] = []
    for scheme, data in [("temporal", temporal), ("grouped", grouped)]:
        r, d = evaluate_split(data, scheme)
        rows.extend(r)
        mlp_debug.extend(d)
    metrics = pd.DataFrame(rows)
    cols = ["split", "model", "seed", "threshold_policy", "balanced_accuracy",
            "macro_f1", "pr_auc", "fpr", "recall_attack", "recall_benign",
            "precision_attack", "precision_benign", "f1_attack", "f1_benign",
            "tn", "fp", "fn", "tp", "threshold", "n_test", "n_test_attack",
            "n_test_benign"] + [f"n_test_{a}" for a in ATTACK_TYPES] + \
           [f"recall_{a}" for a in ATTACK_TYPES]
    metrics = metrics[[c for c in cols if c in metrics.columns]]
    metrics.to_csv(OUT / "baseline_metrics.csv", index=False)

    numeric = [c for c in metrics.columns
               if c not in ("split", "model", "seed", "threshold_policy")]
    summary = (metrics.groupby(["split", "model", "threshold_policy"])[numeric]
               .agg(["mean", "std"]).round(6))
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.reset_index().to_csv(OUT / "baseline_metrics_summary.csv", index=False)
    print(summary.to_string())

    (OUT / "mlp_debug.json").write_text(
        json.dumps(mlp_debug, indent=2, ensure_ascii=False), encoding="utf-8")

    act_rows: list[dict] = []
    for scheme, data in [("temporal", temporal), ("grouped", grouped)]:
        act_rows.extend(run_activation_comparison(data, scheme))
    act = pd.DataFrame(act_rows)
    act.to_csv(OUT / "ae_activation_comparison.csv", index=False)

    abl_rows: list[dict] = []
    for scheme, data in [("temporal", temporal), ("grouped", grouped)]:
        abl_rows.extend(run_ablation(data, scheme))
    abl = pd.DataFrame(abl_rows)
    abl.to_csv(OUT / "feature_ablation.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
