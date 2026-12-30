"""Simulacion de aprendizaje federado no-IID para MQTT-STF.

Implementa:
- Particion no-IID por dia/captura entre K_FL clientes simulados.
- Centralizado (techo) con AE-MQTT.
- Local-only por cliente.
- FedAvg y FedProx (mu=0.01) con umbral local tau_k (p95 benigno).
- Evaluacion en el split agrupado (test con malaria/malformed no vistas).
- 3 semillas (42, 43, 44), K_FL=5 principal y K_FL=3 ablacion.

Uso:
    .venv\\Scripts\\python.exe -m src.fl_sim
    .venv\\Scripts\\python.exe -m src.fl_sim --rounds 2 --seeds 42 --k 3
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import tensorflow as tf
import keras

from .baseline import (ATTACK_TYPES, SEEDS, _metrics, _scaler_fit,
                       make_grouped_split, _tf_seed)
from .features import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "mqttset_windows.csv"
OUT = ROOT / "out"
ROUNDS = 20
LOCAL_EPOCHS = 1
BATCH = 1024
LR = 1e-3
MU = 0.01
K_VALUES = [5, 3]


def build_ae(n_features: int = 12) -> keras.Model:
    inp = keras.Input(shape=(n_features,))
    x = keras.layers.Dense(32, activation="relu")(inp)
    x = keras.layers.Dense(16, activation="relu")(x)
    x = keras.layers.Dense(8, activation="relu")(x)
    x = keras.layers.Dense(16, activation="relu")(x)
    x = keras.layers.Dense(32, activation="relu")(x)
    out = keras.layers.Dense(n_features, activation="linear")(x)
    return keras.Model(inp, out)


def _fit_keras_ae(model, X, epochs, seed):
    _tf_seed(seed)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=LR), loss="mse")
    model.fit(X, X, epochs=epochs, batch_size=BATCH, verbose=0, shuffle=True)
    return model


def _local_train(model, X, epochs, mu, global_weights, seed):
    """Entrena localmente; si mu>0 aplica el termino proximal de FedProx."""
    _tf_seed(seed)
    opt = keras.optimizers.Adam(learning_rate=LR)
    X = np.asarray(X, dtype=np.float32)
    rng = np.random.default_rng(seed)
    gw = [tf.convert_to_tensor(w, dtype=tf.float32) for w in global_weights]
    losses = []
    for _ in range(epochs):
        idx = rng.permutation(len(X))
        for start in range(0, len(X), BATCH):
            batch = tf.convert_to_tensor(X[idx[start:start + BATCH]], dtype=tf.float32)
            with tf.GradientTape() as tape:
                recon = model(batch, training=True)
                loss = tf.reduce_mean(tf.square(batch - recon))
                if mu > 0:
                    prox = tf.add_n([tf.reduce_sum(tf.square(w - g))
                                     for w, g in zip(model.trainable_variables, gw)])
                    loss = loss + (mu / 2.0) * prox
            grads = tape.gradient(loss, model.trainable_variables)
            opt.apply_gradients(zip(grads, model.trainable_variables))
            losses.append(float(loss.numpy()))
    return float(np.mean(losses)) if losses else float("nan")


def _score(model, X):
    Z = np.asarray(X, dtype=np.float32)
    recon = model(Z, training=False).numpy()
    return np.mean((Z - recon) ** 2, axis=1)


def partition_clients(train_benign: pd.DataFrame, K: int, seed: int = 42) -> tuple[list[dict], list[dict]]:
    """Particion no-IID por dia; cada cliente recibe dias completos.

    Devuelve (clientes, manifiesto). Cada cliente tiene train/val locales.
    """
    d = train_benign.copy()
    d["day"] = pd.to_datetime(d["timestamp"], unit="ms", utc=True).dt.strftime("%Y-%m-%d")
    days = sorted(d["day"].unique())
    clients: list[dict] = []
    manifest: list[dict] = []
    rng = np.random.default_rng(seed)
    for k in range(K):
        assigned_days = [day for i, day in enumerate(days) if i % K == k]
        part = d[d["day"].isin(assigned_days)].sort_values(["timestamp", "window_id"])
        idx = rng.permutation(len(part))
        n_val = max(1, int(len(part) * 0.10))
        val_idx = set(idx[:n_val].tolist())
        val_mask = np.zeros(len(part), dtype=bool)
        val_mask[list(val_idx)] = True
        clients.append({
            "client": k,
            "days": assigned_days,
            "train": part.iloc[~val_mask].copy(),
            "val": part.iloc[val_mask].copy(),
        })
        manifest.append({
            "client": k,
            "days": assigned_days,
            "n_train": int((~val_mask).sum()),
            "n_val": int(val_mask.sum()),
            "captures": sorted(part["capture_id"].astype(str).unique().tolist()),
        })
    return clients, manifest


def _test_chunks(test: pd.DataFrame, K: int) -> list[pd.DataFrame]:
    d = test.sort_values(["timestamp", "window_id"]).reset_index(drop=True)
    idx = np.array_split(np.arange(len(d)), K)
    return [d.iloc[i].copy() for i in idx]


def _client_threshold(model, val_df, scaler, percentile=95.0):
    mean, std = scaler
    X = (val_df[list(FEATURE_NAMES)].to_numpy(dtype=float) - mean) / std
    scores = _score(model, X)
    return float(np.percentile(scores, percentile))


def evaluate_global(model, test, K, thresholds, scaler):
    """Evalua el modelo global usando un umbral local por cliente.

    El test se divide en K segmentos temporales; cada cliente aplica su tau_k.
    """
    chunks = _test_chunks(test, K)
    mean, std = scaler
    preds = []
    scores = []
    ys = []
    ats = []
    for k, chunk in enumerate(chunks):
        X = (chunk[list(FEATURE_NAMES)].to_numpy(dtype=float) - mean) / std
        s = _score(model, X)
        p = (s >= thresholds[k]).astype(int)
        preds.append(p)
        scores.append(s)
        ys.append(chunk["label"].to_numpy(dtype=int))
        ats.append(chunk["attack_type"].to_numpy())
    y = np.concatenate(ys)
    s = np.concatenate(scores)
    pred = np.concatenate(preds)
    at = np.concatenate(ats)
    # construir metricas con umbral ya aplicado: se pasa un umbral efectivo 0
    # y se reutiliza _metrics con scores transformados? Mejor calcular directo.
    from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                                 confusion_matrix, f1_score)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision_attack = float(tp / (tp + fp)) if (tp + fp) else 0.0
    recall_attack = float(tp / (tp + fn)) if (tp + fn) else 0.0
    precision_benign = float(tn / (tn + fn)) if (tn + fn) else 0.0
    recall_benign = float(tn / (tn + fp)) if (tn + fp) else 0.0
    f1_attack = (2 * precision_attack * recall_attack /
                 (precision_attack + recall_attack)) if (precision_attack + recall_attack) else 0.0
    f1_benign = (2 * precision_benign * recall_benign /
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
        "n_test": int(len(y)),
        "n_test_attack": int((y == 1).sum()),
        "n_test_benign": int((y == 0).sum()),
        "threshold_policy": "local_tau_k_p95_benign_val",
        "threshold_mean": float(np.mean(thresholds)),
    }
    for at_name in ATTACK_TYPES:
        m = (at == at_name) & (y == 1)
        out[f"n_test_{at_name}"] = int(m.sum())
        out[f"recall_{at_name}"] = float((pred[m] == 1).mean()) if m.sum() else float("nan")
    return out


def _weights_bytes(model):
    n = sum(int(np.prod(w.shape)) for w in model.get_weights())
    return n, n * 4


def run_one(scheme: str, K: int, seed: int, rounds: int, train, val, test):
    """Ejecuta centralized/local-only/FedAvg/FedProx para un K y semilla."""
    rows = []
    conv = []
    t0 = time.time()
    y_train = train["label"].to_numpy(dtype=int)
    btrain = train[y_train == 0].copy()
    bval = val[val["label"] == 0].copy()
    mean, std = _scaler_fit(btrain[list(FEATURE_NAMES)].to_numpy(dtype=float))
    scaler = (mean, std)

    X_all = (btrain[list(FEATURE_NAMES)].to_numpy(dtype=float) - mean) / std
    X_val = (bval[list(FEATURE_NAMES)].to_numpy(dtype=float) - mean) / std

    # --- Centralizado ---
    _tf_seed(seed)
    model = build_ae()
    model = _fit_keras_ae(model, X_all, rounds, seed)
    s_val = _score(model, X_val)
    thr_global = float(np.percentile(s_val, 95))
    # evaluacion centralizada sobre test completo con umbral global
    X_test = (test[list(FEATURE_NAMES)].to_numpy(dtype=float) - mean) / std
    s_test = _score(model, X_test)
    m = _metrics(test["label"].to_numpy(dtype=int), s_test, thr_global,
                 test["attack_type"].to_numpy(), "p95_benign_val")
    m.update({"scheme": scheme, "method": "centralized", "K_FL": 0, "seed": seed,
              "round": rounds, "n_params": _weights_bytes(model)[0]})
    rows.append(m)
    print(f"[{scheme} K=0] centralized seed={seed} bal_acc={m['balanced_accuracy']:.4f} "
          f"macro_f1={m['macro_f1']:.4f} fpr={m['fpr']:.4f} recall={m['recall_attack']:.4f}")

    # --- Clientes no-IID ---
    clients, manifest = partition_clients(btrain, K, seed=seed)
    # escalar datos por cliente con el scaler global
    for c in clients:
        c["Xtr"] = (c["train"][list(FEATURE_NAMES)].to_numpy(dtype=float) - mean) / std
        c["Xval"] = (c["val"][list(FEATURE_NAMES)].to_numpy(dtype=float) - mean) / std

    # --- Local-only ---
    local_models = []
    local_thresholds = []
    for c in clients:
        _tf_seed(seed)
        m_local = build_ae()
        _fit_keras_ae(m_local, c["Xtr"], rounds, seed)
        thr = _client_threshold(m_local, c["val"], scaler, 95.0)
        local_models.append(m_local)
        local_thresholds.append(thr)
    # evaluar local-only: cada cliente usa su modelo y su umbral en su chunk
    chunks = _test_chunks(test, K)
    preds, scores, ys, ats = [], [], [], []
    for k, chunk in enumerate(chunks):
        X = (chunk[list(FEATURE_NAMES)].to_numpy(dtype=float) - mean) / std
        s = _score(local_models[k], X)
        preds.append((s >= local_thresholds[k]).astype(int))
        scores.append(s)
        ys.append(chunk["label"].to_numpy(dtype=int))
        ats.append(chunk["attack_type"].to_numpy())
    y = np.concatenate(ys); s = np.concatenate(scores); pred = np.concatenate(preds); at = np.concatenate(ats)
    m = _metrics_from_pred(y, pred, s, at, local_thresholds, "local_tau_k_p95_benign_val")
    m.update({"scheme": scheme, "method": "local_only", "K_FL": K, "seed": seed,
              "round": rounds, "n_params": _weights_bytes(local_models[0])[0]})
    rows.append(m)
    print(f"[{scheme} K={K}] local_only seed={seed} bal_acc={m['balanced_accuracy']:.4f} "
          f"macro_f1={m['macro_f1']:.4f} fpr={m['fpr']:.4f} recall={m['recall_attack']:.4f}")

    # --- FedAvg / FedProx ---
    for method, mu in [("fedavg", 0.0), ("fedprox", MU)]:
        _tf_seed(seed)
        global_model = build_ae()
        gw = global_model.get_weights()
        n_params, n_bytes = _weights_bytes(global_model)
        for r in range(1, rounds + 1):
            local_w = []
            local_n = []
            losses = []
            for k, c in enumerate(clients):
                local_model = build_ae()
                local_model.set_weights(gw)
                loss = _local_train(local_model, c["Xtr"], LOCAL_EPOCHS, mu, gw,
                                    seed=seed * 1000 + r * 10 + k)
                local_w.append(local_model.get_weights())
                local_n.append(len(c["Xtr"]))
                losses.append(loss)
            total = float(sum(local_n))
            new_w = []
            for layer_i in range(len(gw)):
                acc = np.zeros_like(gw[layer_i], dtype=float)
                for k in range(K):
                    acc += (local_n[k] / total) * local_w[k][layer_i]
                new_w.append(acc)
            gw = new_w
            global_model.set_weights(gw)
            if r == 1 or r % 5 == 0 or r == rounds:
                thresholds = [_client_threshold(global_model, c["val"], scaler, 95.0)
                              for c in clients]
                m = evaluate_global(global_model, test, K, thresholds, scaler)
                conv.append({
                    "scheme": scheme, "method": method, "K_FL": K, "seed": seed,
                    "round": r, "macro_f1": m["macro_f1"],
                    "balanced_accuracy": m["balanced_accuracy"], "fpr": m["fpr"],
                    "recall_attack": m["recall_attack"],
                    "train_loss_mean": float(np.mean(losses)),
                    "bytes_per_client_update": n_bytes,
                    "bytes_per_round_all_clients": n_bytes * K,
                })
        thresholds = [_client_threshold(global_model, c["val"], scaler, 95.0)
                      for c in clients]
        m = evaluate_global(global_model, test, K, thresholds, scaler)
        m.update({"scheme": scheme, "method": method, "K_FL": K, "seed": seed,
                  "round": rounds, "n_params": n_params,
                  "bytes_per_client_update": n_bytes,
                  "bytes_per_round_all_clients": n_bytes * K})
        rows.append(m)
        print(f"[{scheme} K={K}] {method} seed={seed} bal_acc={m['balanced_accuracy']:.4f} "
              f"macro_f1={m['macro_f1']:.4f} fpr={m['fpr']:.4f} recall={m['recall_attack']:.4f}")
    return rows, conv, manifest, {"K_FL": K, "clients": manifest}


def _metrics_from_pred(y, pred, scores, attack_types, thresholds, policy):
    from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                                 confusion_matrix, f1_score)
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    scores = np.asarray(scores, dtype=float)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision_attack = float(tp / (tp + fp)) if (tp + fp) else 0.0
    recall_attack = float(tp / (tp + fn)) if (tp + fn) else 0.0
    precision_benign = float(tn / (tn + fn)) if (tn + fn) else 0.0
    recall_benign = float(tn / (tn + fp)) if (tn + fp) else 0.0
    f1_attack = (2 * precision_attack * recall_attack /
                 (precision_attack + recall_attack)) if (precision_attack + recall_attack) else 0.0
    f1_benign = (2 * precision_benign * recall_benign /
                 (precision_benign + recall_benign)) if (precision_benign + recall_benign) else 0.0
    out = {
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "pr_auc": float(average_precision_score(y, scores)) if len(set(y)) > 1 else float("nan"),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "recall_attack": recall_attack, "recall_benign": recall_benign,
        "precision_attack": precision_attack, "precision_benign": precision_benign,
        "f1_attack": f1_attack, "f1_benign": f1_benign,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "n_test": int(len(y)), "n_test_attack": int((y == 1).sum()),
        "n_test_benign": int((y == 0).sum()),
        "threshold_policy": policy, "threshold_mean": float(np.mean(thresholds)),
    }
    for at_name in ATTACK_TYPES:
        m = (np.asarray(attack_types) == at_name) & (y == 1)
        out[f"n_test_{at_name}"] = int(m.sum())
        out[f"recall_{at_name}"] = float((pred[m] == 1).mean()) if m.sum() else float("nan")
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    parser.add_argument("--k", type=int, nargs="*", default=K_VALUES)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv(DATA)
    grouped, _ = make_grouped_split(df)
    train = grouped[grouped["split"] == "train"].copy()
    val = grouped[grouped["split"] == "val"].copy()
    test = grouped[grouped["split"] == "test"].copy()

    all_rows = []
    all_conv = []
    manifests = []
    for K in args.k:
        for seed in args.seeds:
            rows, conv, manifest, meta = run_one("grouped", K, seed, args.rounds,
                                                 train, val, test)
            all_rows.extend(rows)
            all_conv.extend(conv)
            manifests.append(meta)
    pd.DataFrame(all_rows).to_csv(OUT / "fl_metrics.csv", index=False)
    pd.DataFrame(all_conv).to_csv(OUT / "fl_convergence.csv", index=False)
    (OUT / "fl_partition.json").write_text(
        json.dumps({"K_values": args.k, "seeds": args.seeds,
                    "rounds": args.rounds, "partitions": manifests},
                   indent=2, ensure_ascii=False), encoding="utf-8")
    print("OK: out/fl_metrics.csv, out/fl_convergence.csv, out/fl_partition.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
