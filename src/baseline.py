"""Bloque A: baseline MQTT-STF / AE-MQTT sobre MQTTset.

- Split temporal con purge (70/15/15; purge = 50 ventanas por frontera).
- Split agrupado por captura/dia (ningun grupo en train y test a la vez).
- Modelo principal: AE-MQTT (autoencoder denso 12->32->16->8->16->32->12)
  entrenado solo con trafico benigno; score = error de reconstruccion.
- Comparaciones: MLP supervisado, Random Forest, Mahalanobis y PCA.
- Metricas: balanced accuracy, macro-F1, PR-AUC, FPR, recall global y por ataque.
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             f1_score, confusion_matrix)

from .features import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "mqttset_windows.csv"
OUT = ROOT / "out"
MODELS = ROOT / "models"
SEEDS = [42, 43, 44]
PURGE = 50
WINDOW = 50
ATTACK_TYPES = ["flood", "malaria", "malformed", "bruteforce", "slowite"]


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
    # Asignacion determinista: ultimo dia benigno + malaria/malformed en test;
    # penultimo dia + flood en val; resto + bruteforce/slowite en train.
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


def _metrics(y_true, scores, threshold, attack_types) -> dict:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    pred = (s >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    out = {
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "pr_auc": float(average_precision_score(y, s)) if len(set(y)) > 1 else float("nan"),
        "fpr": float(fpr),
        "recall_attack": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
        "recall_benign": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "threshold": float(threshold),
        "n_test": int(len(y)),
        "n_test_attack": int((y == 1).sum()),
        "n_test_benign": int((y == 0).sum()),
    }
    for at in ATTACK_TYPES:
        m = (np.asarray(attack_types) == at) & (y == 1)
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


def train_ae(X_train_benign, X_val_benign, seed, save_path=None):
    import keras
    _tf_seed(seed)
    model = keras.Sequential([
        keras.layers.Input(shape=(X_train_benign.shape[1],)),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(8, activation="relu"),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(X_train_benign.shape[1], activation="tanh"),
    ])
    model.compile(optimizer="adam", loss="mse")
    cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                         restore_best_weights=True)]
    model.fit(X_train_benign, X_train_benign,
              validation_data=(X_val_benign, X_val_benign),
              epochs=60, batch_size=256, verbose=0, callbacks=cb)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(save_path)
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
    model.compile(optimizer="adam", loss="binary_crossentropy")
    n0 = int((y_train == 0).sum())
    n1 = int((y_train == 1).sum())
    w1 = min(50.0, max(1.0, n0 / max(n1, 1)))
    cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                         restore_best_weights=True)]
    model.fit(X_train, y_train, validation_data=(X_val, y_val),
              epochs=60, batch_size=256, verbose=0, callbacks=cb,
              class_weight={0: 1.0, 1: w1})
    return model


def evaluate_split(df: pd.DataFrame, scheme: str) -> list[dict]:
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

        # --- AE-MQTT: solo benigno ---
        btr = ytr == 0
        bva = yva == 0
        if bva.sum() == 0:
            X_val_ae = Xtr[btr][: max(1, min(5000, int(btr.sum())))]
        else:
            X_val_ae = Xva[bva]
        mean_ae, std_ae = _scaler_fit(Xtr[btr])
        Ztr = (Xtr[btr] - mean_ae) / std_ae
        Zva = (X_val_ae - mean_ae) / std_ae
        Zte = (Xte - mean_ae) / std_ae
        save_path = MODELS / "AE_MQTT_fp32.keras" if seed == SEEDS[0] else None
        ae = train_ae(Ztr, Zva, seed, save_path=save_path)
        rec_va = ae.predict(Zva, verbose=0)
        rec_te = ae.predict(Zte, verbose=0)
        s_va = np.mean((Zva - rec_va) ** 2, axis=1)
        s_te = np.mean((Zte - rec_te) ** 2, axis=1)
        thr = float(np.percentile(s_va, 95))
        m = _metrics(yte, s_te, thr, at_te)
        m.update({"split": scheme, "model": "AE_MQTT", "seed": seed})
        rows.append(m)
        if seed == SEEDS[0]:
            (MODELS / "AE_MQTT_scaler.json").write_text(json.dumps({
                "features": FEATURE_NAMES,
                "mean": mean_ae.tolist(), "std": std_ae.tolist(),
                "threshold_p95_benign_val": thr,
                "architecture": "12-32-16-8-16-32-12 relu/tanh",
            }, indent=2), encoding="utf-8")
            print(f"[{scheme}] AE_MQTT seed={seed} thr={thr:.6f} "
                  f"bal_acc={m['balanced_accuracy']:.4f} macro_f1={m['macro_f1']:.4f} "
                  f"pr_auc={m['pr_auc']:.4f} fpr={m['fpr']:.4f}")

        # --- MLP supervisado ---
        mean_m, std_m = _scaler_fit(Xtr)
        Ztr_m = (Xtr - mean_m) / std_m
        Zva_m = (Xva - mean_m) / std_m
        Zte_m = (Xte - mean_m) / std_m
        mlp = train_mlp(Ztr_m, ytr, Zva_m, yva, seed)
        p_te = mlp.predict(Zte_m, verbose=0).ravel()
        m = _metrics(yte, p_te, 0.5, at_te)
        m.update({"split": scheme, "model": "MLP", "seed": seed})
        rows.append(m)
        if seed == SEEDS[0]:
            print(f"[{scheme}] MLP seed={seed} bal_acc={m['balanced_accuracy']:.4f} "
                  f"macro_f1={m['macro_f1']:.4f} pr_auc={m['pr_auc']:.4f} fpr={m['fpr']:.4f}")

        # --- Random Forest ---
        rf = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                    random_state=seed, n_jobs=-1)
        rf.fit(Xtr, ytr)
        p_rf = rf.predict_proba(Xte)[:, 1]
        m = _metrics(yte, p_rf, 0.5, at_te)
        m.update({"split": scheme, "model": "RandomForest", "seed": seed})
        rows.append(m)
        if seed == SEEDS[0]:
            print(f"[{scheme}] RF seed={seed} bal_acc={m['balanced_accuracy']:.4f} "
                  f"macro_f1={m['macro_f1']:.4f} pr_auc={m['pr_auc']:.4f} fpr={m['fpr']:.4f}")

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
        thr_h = float(np.percentile(maha(Zva_h), 95))
        m = _metrics(yte, maha(Zte_h), thr_h, at_te)
        m.update({"split": scheme, "model": "Mahalanobis", "seed": seed})
        rows.append(m)
        if seed == SEEDS[0]:
            print(f"[{scheme}] Mahalanobis seed={seed} bal_acc={m['balanced_accuracy']:.4f} "
                  f"macro_f1={m['macro_f1']:.4f} pr_auc={m['pr_auc']:.4f} fpr={m['fpr']:.4f}")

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
        thr_p = float(np.percentile(pca_err(Zva_p), 95))
        m = _metrics(yte, pca_err(Zte_p), thr_p, at_te)
        m.update({"split": scheme, "model": "PCA", "seed": seed})
        rows.append(m)
        if seed == SEEDS[0]:
            print(f"[{scheme}] PCA seed={seed} bal_acc={m['balanced_accuracy']:.4f} "
                  f"macro_f1={m['macro_f1']:.4f} pr_auc={m['pr_auc']:.4f} fpr={m['fpr']:.4f}")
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
    print("SPLIT TEMPORAL:", json.dumps(man_t["counts"], ensure_ascii=False))
    print("SPLIT AGRUPADO:", json.dumps(man_g["counts"], ensure_ascii=False))

    split_rows = []
    for scheme, man in [("temporal", man_t), ("grouped", man_g)]:
        for part, c in man["counts"].items():
            row = {"scheme": scheme, "partition": part, "total": c["total"],
                   "benign": c["benign"], "attack": c["attack"]}
            for at in ATTACK_TYPES:
                row[f"attack_{at}"] = c["attack_types"].get(at, 0)
            split_rows.append(row)
    pd.DataFrame(split_rows).to_csv(OUT / "split_summary.csv", index=False)

    rows = []
    rows.extend(evaluate_split(temporal, "temporal"))
    rows.extend(evaluate_split(grouped, "grouped"))
    metrics = pd.DataFrame(rows)
    cols = ["split", "model", "seed", "balanced_accuracy", "macro_f1", "pr_auc",
            "fpr", "recall_attack", "recall_benign", "threshold", "n_test",
            "n_test_attack", "n_test_benign"] + [f"recall_{a}" for a in ATTACK_TYPES]
    metrics = metrics[[c for c in cols if c in metrics.columns]]
    metrics.to_csv(OUT / "baseline_metrics.csv", index=False)

    numeric = [c for c in metrics.columns if c not in ("split", "model", "seed")]
    summary = (metrics.groupby(["split", "model"])[numeric]
               .agg(["mean", "std"]).round(6))
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.reset_index().to_csv(OUT / "baseline_metrics_summary.csv", index=False)
    print(summary.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
