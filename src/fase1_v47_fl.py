"""Enmienda 47: estudio FL (local-only vs FedAvg) con AE12. PRELIMINAR.

NO se ejecuta entrenamiento sin la bandera explicita `--train` (requiere
autorizacion del usuario tras la Tarea 3). Sin `--train` solo imprime la
configuracion congelada y sale sin tocar datos ni modelos.

Reglas congeladas (Enmienda 46 corregida + Enmienda 47):
- Modelo AE12 (12-32-16-8-16-32-12, 2 164 params), ReLU, salida lineal, MSE,
  Adam 1e-3, batch 1024.
- 10 semillas: 42..51. Local-only: 20 epocas por nodo. FedAvg: 20 rondas x
  1 epoca local por nodo, promedio ponderado por n_k; Adam nuevo en cada nodo
  y ronda (el estado del optimizador no se conserva ni se comparte).
- Escaladores: local-only usa el escalador propio de cada nodo (media/desv de
  T_k; desv < 1e-8 -> 1). FedAvg agrega solo estadisticos suficientes por nodo
  (n_k, mu_k, var_k) y usa el escalador agregado en todos los nodos. Brazo
  secundario: FedAvg con el escalador local de cada nodo (solo K=5 no-IID).
- tau_k principal: tie-aware a 0.8 FA/h realizada en C_k; p95 solo descriptivo.
- Cobertura primaria: 80 clientes de ataque (excluye compromised L2, control
  nulo), ventanas post-cambio (window_index >= f_idx // 50), AE solo, alarma
  score >= tau_k del nodo.
- FA/h primaria: conf42_ben_b (128 clientes, 79.26 h), tau_k del nodo.
- Delta = FedAvg - local; por cliente media de 10 semillas; IC95 bootstrap
  (B=10 000, semilla 20270101): cobertura estratificada por celda (8 celdas x
  10 clientes), FA/h por clientes benignos (ponderado por horas). Secundario:
  Delta por celda (9 celdas incl. compromised L2) y Delta por semilla. Sin
  point-adjust.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd

from .fase1_tau_protocol import exposure_hours, threshold_at_fa_per_hour
from .fase1_v44_features import BLOCKS
from .features import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "fase1_v47_fl"
PARTITION = OUT / "partition_v47.json"
ATTACK_DIR = ROOT / "out" / "fase1_v47_capture" / "attack_conf47"
F = list(FEATURE_NAMES)
SEEDS = list(range(42, 52))
EPOCHS_LOCAL = 20
ROUNDS_FEDAVG = 20
EPOCHS_PER_ROUND = 1
BATCH = 1024
LR = 1e-3
TARGET_FAH = 0.8
N_BOOT = 10000
BOOT_SEED = 20270101
PRIMARY_CELLS = ("flood|L0", "flood|L1", "flood|L2",
                 "compromised|L0", "compromised|L1",
                 "subscribe|L0", "subscribe|L1", "subscribe|L2")
NULL_CELL = "compromised|L2"
ALL_CELLS = (*PRIMARY_CELLS[:2], NULL_CELL, *PRIMARY_CELLS[2:])
MAIN_PARTITION = "noniid_K5"
PARTITIONS = ("noniid_K5", "noniid_K3", "iid_rr_K5")
SECONDARY_METHOD = "fedavg_local_scaler"
DELTA_COV_MIN = 5.0      # pp
DELTA_FAH_MARGIN = 0.25  # FA/h
SCALER_EPS = 1e-8


# --------------------------------------------------------------------------
# Escaladores (puros)
# --------------------------------------------------------------------------
def scaler_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Media, varianza poblacional y escala usada (desv < 1e-8 -> 1)."""
    X = np.asarray(X, dtype=float)
    mean = X.mean(axis=0)
    var = X.var(axis=0)
    scale = np.where(np.sqrt(var) < SCALER_EPS, 1.0, np.sqrt(var))
    return mean, var, scale


def scaler_stats(X: np.ndarray) -> dict:
    mean, var, _ = scaler_fit(X)
    return {"n": int(len(X)), "mean": mean, "var": var}


def aggregate_scaler_stats(stats: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Agrega solo estadisticos suficientes por nodo: n, media, varianza."""
    N = sum(int(s["n"]) for s in stats)
    if N <= 0:
        raise ValueError("sin datos para agregar")
    mean = sum(int(s["n"]) * np.asarray(s["mean"], float) for s in stats) / N
    var = sum(int(s["n"]) * (np.asarray(s["var"], float) +
                             (np.asarray(s["mean"], float) - mean) ** 2)
              for s in stats) / N
    scale = np.where(np.sqrt(var) < SCALER_EPS, 1.0, np.sqrt(var))
    return mean, var, scale


def standardize(X: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (np.asarray(X, float) - mean) / scale


def weighted_average_weights(weights_per_node: list[list[np.ndarray]],
                             n_per_node: list[int]) -> list[np.ndarray]:
    """Promedio de pesos ponderado por n_k (FedAvg)."""
    N = float(sum(n_per_node))
    if N <= 0:
        raise ValueError("n_k invalidos")
    return [sum((n / N) * np.asarray(w, float) for w, n in zip(layer, n_per_node))
            for layer in zip(*weights_per_node)]


# --------------------------------------------------------------------------
# Modelo AE12 y entrenamiento (Keras)
# --------------------------------------------------------------------------
def build_ae12():
    import keras
    inp = keras.Input(shape=(len(F),))
    x = keras.layers.Dense(32, activation="relu")(inp)
    x = keras.layers.Dense(16, activation="relu")(x)
    x = keras.layers.Dense(8, activation="relu")(x)
    x = keras.layers.Dense(16, activation="relu")(x)
    x = keras.layers.Dense(32, activation="relu")(x)
    out = keras.layers.Dense(len(F), activation="linear")(x)
    return keras.Model(inp, out)


def _set_seed(seed: int) -> None:
    import keras
    import tensorflow as tf
    tf.random.set_seed(seed)
    keras.utils.set_random_seed(seed)
    np.random.seed(seed % (2 ** 32 - 1))


def _compile(model) -> None:
    import keras
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=LR), loss="mse")


def train_local_model(Ztr: np.ndarray, seed: int):
    """Local-only: AE inicializado con la semilla, 20 epocas, Adam unico."""
    _set_seed(seed)
    model = build_ae12()
    _compile(model)
    model.fit(Ztr, Ztr, epochs=EPOCHS_LOCAL, batch_size=BATCH, verbose=0,
              shuffle=True)
    return model


def fedavg_round(global_weights: list[np.ndarray], node_Z: list[np.ndarray],
                 node_n: list[int], seed: int, rnd: int,
                 node_models: list | None = None) -> list[np.ndarray]:
    """Una ronda: cada nodo parte de los pesos globales con Adam nuevo.

    Si se pasan `node_models` (una instancia por nodo, misma arquitectura) se
    reutilizan: se sobreescriben los pesos con los globales y se recompila con
    un Adam nuevo en cada ronda; el estado del optimizador no se conserva.
    """
    local_weights = []
    for k, Z in enumerate(node_Z):
        _set_seed(seed * 1000 + rnd * 10 + k)
        model = node_models[k] if node_models is not None else build_ae12()
        model.set_weights(global_weights)
        _compile(model)  # Adam nuevo en cada nodo y ronda
        model.fit(Z, Z, epochs=EPOCHS_PER_ROUND, batch_size=BATCH, verbose=0,
                  shuffle=True)
        local_weights.append(model.get_weights())
    return weighted_average_weights(local_weights, node_n)


def train_fedavg_model(node_Z: list[np.ndarray], node_n: list[int], seed: int):
    """FedAvg: modelo global inicializado con la semilla; 20 rondas."""
    _set_seed(seed)
    model = build_ae12()
    weights = model.get_weights()
    node_models = [build_ae12() for _ in range(len(node_Z))]
    for rnd in range(ROUNDS_FEDAVG):
        weights = fedavg_round(weights, node_Z, node_n, seed, rnd,
                               node_models=node_models)
    final = build_ae12()
    final.set_weights(weights)
    return final


def score_model(model, Z: np.ndarray) -> np.ndarray:
    rec = model.predict(Z, batch_size=4096, verbose=0)
    return np.mean((Z - rec) ** 2, axis=1)


# --------------------------------------------------------------------------
# Datos
# --------------------------------------------------------------------------
def _windows(block: str) -> pd.DataFrame:
    cap, sub, _ = BLOCKS[block]
    w = pd.read_csv(ROOT / "out" / cap / sub / "windows_stride50.csv")
    w["client_id"] = w["client_id"].astype(str)
    return w


def load_data() -> dict:
    train = _windows("conf42_ben_a")
    cal = _windows("conf42_ben_c")
    test = _windows("conf42_ben_b")
    att = pd.read_csv(ATTACK_DIR / "windows_stride50.csv")
    att["client_id"] = att["client_id"].astype(str)
    meta = json.loads((ATTACK_DIR / "summary_conf47.json").read_text(encoding="utf-8"))
    pre = {c: int(v) for c, v in meta["pre_publishes"].items()}
    f_idx_map = {c: p + (p - 1) // 25 for c, p in pre.items()}  # evento 0 de la fase post
    att = att.sort_values(["client_id", "window_start_ms"]).reset_index(drop=True)
    att["window_index"] = att.groupby("client_id").cumcount()
    att["f_idx"] = att["client_id"].map(f_idx_map).fillna(-1).astype(int)
    att["is_post"] = (att["f_idx"] >= 0) & (att["window_index"] >= att["f_idx"] // 50)
    att["cell"] = att["family"].astype(str) + "|" + att["variant"].astype(str)
    att = att[att["role"] == "attack"].reset_index(drop=True)
    return {"train": train, "cal": cal, "test": test, "attack": att}


def per_client_hours(df: pd.DataFrame) -> pd.Series:
    dur = (df["window_end_ms"] - df["window_start_ms"]).clip(lower=0)
    return dur.groupby(df["client_id"]).sum() / 1000.0 / 3600.0


def node_arrays(train: pd.DataFrame, cal: pd.DataFrame, test: pd.DataFrame,
                attack: pd.DataFrame, assign: dict) -> dict:
    """Agrupa matrices por nodo usando el mapa de asignaciones de la particion."""
    K = max(int(v) for v in assign["train"].values()) + 1
    out = {"K": K, "nodes": {}}
    for k in range(K):
        def ids(m):
            return [c for c, v in m.items() if int(v) == k]
        tr_ids = ids(assign["train"])
        cal_ids = ids(assign["cal"])
        te_ids = ids(assign["test"])
        at_ids = ids(assign["attack"])
        out["nodes"][k] = {
            "train_ids": tr_ids, "cal_ids": cal_ids, "test_ids": te_ids,
            "attack_ids": at_ids,
            "T": train.loc[train["client_id"].isin(tr_ids), F].to_numpy(float),
            "C": cal.loc[cal["client_id"].isin(cal_ids), F].to_numpy(float),
            "B": test.loc[test["client_id"].isin(te_ids), F].to_numpy(float),
            "A": attack.loc[attack["client_id"].isin(at_ids), F].to_numpy(float),
        }
    return out


# --------------------------------------------------------------------------
# Evaluacion y bootstrap (puros; sin TF)
# --------------------------------------------------------------------------
def thresholds_for_nodes(cal_scores_by_node: list[np.ndarray],
                         cal_hours_by_node: list[float],
                         target: float = TARGET_FAH) -> dict:
    tau, p95, alarms = [], [], []
    for s, h in zip(cal_scores_by_node, cal_hours_by_node):
        tau.append(float(threshold_at_fa_per_hour(s, h, target)))
        p95.append(float(np.percentile(s, 95)) if len(s) else float("inf"))
        alarms.append(int(np.floor(target * h)))
    return {"tau_tie_0p8": tau, "tau_p95": p95, "alarms_supported": alarms}


def score_nodes_with_model(df: pd.DataFrame, model, assign: dict,
                           node_mean: list[np.ndarray],
                           node_scale: list[np.ndarray]) -> np.ndarray:
    """Puntua cada fila de `df` con el escalador de su nodo (mismo modelo)."""
    node_map = df["client_id"].map(assign).astype(int).to_numpy()
    scores = np.empty(len(df), dtype=float)
    for k in sorted(set(node_map.tolist())):
        i = np.flatnonzero(node_map == k)
        Z = standardize(df.iloc[i][F].to_numpy(float), node_mean[k], node_scale[k])
        scores[i] = score_model(model, Z)
    return scores


def client_coverage(att_post: pd.DataFrame, scores: np.ndarray,
                    tau_by_node: list[float], node_by_client: dict) -> pd.DataFrame:
    """Cobertura por cliente en ventanas post-cambio (score >= tau_k)."""
    df = att_post[["client_id", "cell"]].copy()
    df["node"] = df["client_id"].map(node_by_client).astype(int)
    df["alarm"] = [s >= tau_by_node[n] for s, n in zip(scores, df["node"])]
    g = df.groupby(["client_id", "cell"]).agg(
        node=("node", "first"), coverage=("alarm", "mean"),
        n_post_windows=("alarm", "size")).reset_index()
    return g


def client_fa_rate(test: pd.DataFrame, scores: np.ndarray,
                   tau_by_node: list[float], node_by_client: dict) -> pd.DataFrame:
    """FA/h por cliente benigno de prueba con el tau_k de su nodo."""
    df = test[["client_id"]].copy()
    df["node"] = df["client_id"].map(node_by_client).astype(int)
    df["alarm"] = [s >= tau_by_node[n] for s, n in zip(scores, df["node"])]
    hours = per_client_hours(test)
    g = df.groupby("client_id").agg(node=("node", "first"),
                                    fa_count=("alarm", "sum")).reset_index()
    g["hours"] = g["client_id"].map(hours).astype(float)
    g["fa_rate"] = g["fa_count"] / g["hours"]
    return g


def stratified_cell_bootstrap_ci(per_client: pd.DataFrame, cells: tuple[str, ...],
                                 n_boot: int = N_BOOT, seed: int = BOOT_SEED,
                                 alpha: float = 0.05) -> dict:
    """IC95 de la media de Delta por cliente, bootstrap estratificado por celda.

    `per_client`: columnas client_id, cell, delta (Delta FedAvg - local
    promediado sobre semillas). Se remuestrea con reemplazo el mismo numero de
    clientes dentro de cada celda; cada celda pesa lo mismo que en la muestra.
    """
    parts = []
    for cell in cells:
        d = per_client.loc[per_client["cell"] == cell, "delta"].to_numpy(float)
        if len(d) == 0:
            raise ValueError(f"celda vacia: {cell}")
        parts.append(d)
    rng = np.random.default_rng(seed)
    B = int(n_boot)
    boot = np.zeros(B, dtype=float)
    for d in parts:
        idx = rng.integers(0, len(d), size=(B, len(d)))
        boot += d[idx].sum(axis=1)
    boot /= float(sum(len(d) for d in parts))
    est = float(np.mean(np.concatenate(parts)))
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return {"estimate": est, "ci_lo": float(lo), "ci_hi": float(hi),
            "n_clients": int(sum(len(d) for d in parts)),
            "n_cells": len(cells), "bootstrap": B, "seed": int(seed),
            "per_cell": {c: {"n": int(len(d)), "mean": float(np.mean(d))}
                         for c, d in zip(cells, parts)}}


def weighted_delta_bootstrap_ci(per_client: pd.DataFrame,
                                n_boot: int = N_BOOT, seed: int = BOOT_SEED,
                                alpha: float = 0.05) -> dict:
    """IC95 de Delta FA/h ponderado por horas, bootstrap de clientes benignos."""
    d = per_client["delta"].to_numpy(float)
    h = per_client["hours"].to_numpy(float)
    n = len(d)
    est = float(np.sum(h * d) / np.sum(h))
    rng = np.random.default_rng(seed)
    B = int(n_boot)
    idx = rng.integers(0, n, size=(B, n))
    boot = (h[idx] * d[idx]).sum(axis=1) / h[idx].sum(axis=1)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return {"estimate": est, "ci_lo": float(lo), "ci_hi": float(hi),
            "n_clients": int(n), "hours": float(h.sum()),
            "bootstrap": B, "seed": int(seed)}


def verdict(delta_cov: dict, delta_fah: dict) -> str:
    """Orden predefinido de Enmienda 47 (Delta = FedAvg - local)."""
    dc, c_lo, c_hi = delta_cov["estimate"], delta_cov["ci_lo"], delta_cov["ci_hi"]
    df, f_lo, f_hi = delta_fah["estimate"], delta_fah["ci_lo"], delta_fah["ci_hi"]
    if dc >= DELTA_COV_MIN and c_lo > 0 and f_hi <= DELTA_FAH_MARGIN:
        return "fedavg_relevante"
    if dc <= -DELTA_COV_MIN and c_hi < 0 and f_lo >= -DELTA_FAH_MARGIN:
        return "local_relevante"
    if (c_lo >= -DELTA_COV_MIN and c_hi <= DELTA_COV_MIN
            and f_lo >= -DELTA_FAH_MARGIN and f_hi <= DELTA_FAH_MARGIN):
        return "equivalentes"
    return "no_concluyente_o_compromiso"


def build_delta_tables(per_seed_rows: pd.DataFrame) -> dict:
    """Pivota filas por semilla y calcula Delta por cliente promediado.

    `per_seed_rows` tiene columnas: seed, method, client_id, cell, metric
    (coverage | fa_rate), value, hours. `method` toma local y fedavg.
    """
    seeds = sorted(int(s) for s in per_seed_rows["seed"].unique())
    # cobertura: solo metric=coverage (todas las celdas; el llamador filtra)
    cov = per_seed_rows[per_seed_rows["metric"] == "coverage"]
    pc = cov.pivot_table(index=["client_id", "cell"], columns=["seed", "method"],
                         values="value", aggfunc="mean")
    cov_rows = []
    for (cid, cell), row in pc.iterrows():
        # cobertura en fraccion 0-1 -> Delta en puntos porcentuales (pp)
        ds = {int(s): 100.0 * float(row[(s, "fedavg")] - row[(s, "local")])
              for s in seeds}
        cov_rows.append({"client_id": cid, "cell": cell,
                         "delta": float(np.mean(list(ds.values()))),
                         "per_seed": ds})
    fa = per_seed_rows[per_seed_rows["metric"] == "fa_rate"]
    hours = fa.groupby("client_id")["hours"].first()
    pf = fa.pivot_table(index="client_id", columns=["seed", "method"],
                        values="value", aggfunc="mean")
    fa_rows = []
    for cid, row in pf.iterrows():
        ds = {int(s): float(row[(s, "fedavg")] - row[(s, "local")]) for s in seeds}
        fa_rows.append({"client_id": cid, "hours": float(hours.loc[cid]),
                        "delta": float(np.mean(list(ds.values()))), "per_seed": ds})
    return {"seeds": seeds, "coverage": pd.DataFrame(cov_rows),
            "fah": pd.DataFrame(fa_rows)}


def summarize_deltas(tables: dict, primary_cells: tuple[str, ...] = PRIMARY_CELLS) -> dict:
    cov = tables["coverage"]
    fah = tables["fah"]
    seeds = tables["seeds"]
    prim = cov[cov["cell"].isin(primary_cells)]
    cov_ci = stratified_cell_bootstrap_ci(prim, primary_cells)
    fa_ci = weighted_delta_bootstrap_ci(fah)
    per_seed_cov = {int(s): float(np.mean([r["per_seed"][int(s)]
                                           for r in prim.to_dict("records")]))
                    for s in seeds}
    h = fah["hours"].to_numpy(float)
    per_seed_fah = {int(s): float(np.sum(h * np.array(
        [r["per_seed"][int(s)] for r in fah.to_dict("records")])) / h.sum())
        for s in seeds}
    by_cell = {}
    for cell, g in cov.groupby("cell"):
        by_cell[cell] = {"n": int(len(g)), "mean_delta": float(g["delta"].mean())}
    return {
        "coverage_primary": cov_ci, "fah_primary": fa_ci,
        "verdict": verdict(cov_ci, fa_ci),
        "delta_coverage_by_cell": by_cell,
        "delta_coverage_by_seed": {str(k): v for k, v in per_seed_cov.items()},
        "delta_fah_by_seed": {str(k): v for k, v in per_seed_fah.items()},
        "delta_fah_unweighted_mean": float(fah["delta"].mean()),
        "snapshot": {"coverage_by_seed_bounds": {
            str(k): v for k, v in per_seed_cov.items()}},
    }


# --------------------------------------------------------------------------
# Entrenamiento completo (solo con --train)
# --------------------------------------------------------------------------
def _eval_method(method_name: str, pname: str, seed: int, cal_scores: list,
                 b_scores: list, a_scores: list, K: int, cal: pd.DataFrame,
                 test: pd.DataFrame, att: pd.DataFrame, assign: dict,
                 nodes: dict, hours_test: pd.Series):
    cal_hours = [float(exposure_hours(cal.loc[
        cal["client_id"].isin(nodes["nodes"][k]["cal_ids"])])) for k in range(K)]
    th = thresholds_for_nodes(cal_scores, cal_hours)
    tau_rows = [{"partition": pname, "seed": seed, "method": method_name,
                 "node": k, "tau_tie_0p8": th["tau_tie_0p8"][k],
                 "tau_p95": th["tau_p95"][k],
                 "alarms_supported": th["alarms_supported"][k],
                 "cal_hours": cal_hours[k]} for k in range(K)]
    # cobertura de ataque (post-cambio); scores alineados a filas de att
    att_scores = np.full(len(att), np.nan)
    for k in range(K):
        ids = set(nodes["nodes"][k]["attack_ids"])
        sel = att["client_id"].isin(ids).to_numpy()
        att_scores[sel] = a_scores[k]
    if np.isnan(att_scores).any():
        raise RuntimeError("scores de ataque incompletos")
    post = att[att["is_post"]].reset_index(drop=True)
    post_scores = att_scores[att["is_post"].to_numpy()]
    cov = client_coverage(post, post_scores, th["tau_tie_0p8"], assign["attack"])
    cov_rows = [{"partition": pname, "seed": seed, "method": method_name,
                 "client_id": r.client_id, "cell": r.cell, "node": int(r.node),
                 "metric": "coverage", "value": float(r.coverage), "hours": np.nan}
                for r in cov.itertuples()]
    # FA/h benigno de prueba
    test_scores = np.full(len(test), np.nan)
    for k in range(K):
        ids = set(nodes["nodes"][k]["test_ids"])
        sel = test["client_id"].isin(ids).to_numpy()
        test_scores[sel] = b_scores[k]
    if np.isnan(test_scores).any():
        raise RuntimeError("scores benignos de prueba incompletos")
    fa = client_fa_rate(test, test_scores, th["tau_tie_0p8"], assign["test"])
    fa_rows = [{"partition": pname, "seed": seed, "method": method_name,
                "client_id": r.client_id, "cell": "benign", "node": int(r.node),
                "metric": "fa_rate", "value": float(r.fa_rate), "hours": float(r.hours)}
               for r in fa.itertuples()]
    return cov_rows, fa_rows, tau_rows


def run_study(seed_list=SEEDS, partitions=PARTITIONS, out_dir: Path = OUT,
              run_secondary: bool = True) -> dict:
    """Ejecuta el estudio FL completo (requiere autorizacion explicita)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    part = json.loads(PARTITION.read_text(encoding="utf-8"))
    data = load_data()
    att, test, cal = data["attack"], data["test"], data["cal"]
    hours_test = per_client_hours(test)
    rows, taus = [], []
    for pname in partitions:
        assign = {key: part["assignments"][f"{pname}_{key}"]
                  for key in ("train", "cal", "test", "attack")}
        nodes = node_arrays(data["train"], cal, test, att, assign)
        K = nodes["K"]
        # verificaciones de integridad antes de entrenar
        n_cov = int(att[att["is_post"]].shape[0])
        prim = att[(att["is_post"]) & (att["cell"] != NULL_CELL)]
        assert sum(len(nodes["nodes"][k]["T"]) for k in range(K)) == len(data["train"])
        assert sum(len(nodes["nodes"][k]["C"]) for k in range(K)) == len(cal)
        assert sum(len(nodes["nodes"][k]["B"]) for k in range(K)) == len(test)
        assert sum(len(nodes["nodes"][k]["A"]) for k in range(K)) == len(att)
        assert prim["client_id"].nunique() == 80 and len(prim) == 682
        for seed in seed_list:
            loc = [scaler_fit(nodes["nodes"][k]["T"]) for k in range(K)]
            stats = [scaler_stats(nodes["nodes"][k]["T"]) for k in range(K)]
            agg_mean, agg_var, agg_scale = aggregate_scaler_stats(stats)
            # --- local-only (escalador propio por nodo) ---
            cal_s, b_s, a_s = [], [], []
            for k in range(K):
                m, _, sc = loc[k]
                Ztr = standardize(nodes["nodes"][k]["T"], m, sc)
                model = train_local_model(Ztr, seed)
                cal_s.append(score_model(model, standardize(nodes["nodes"][k]["C"], m, sc)))
                b_s.append(score_model(model, standardize(nodes["nodes"][k]["B"], m, sc)))
                a_s.append(score_model(model, standardize(nodes["nodes"][k]["A"], m, sc)))
            for mname, cs, bs, as_ in (("local", cal_s, b_s, a_s),):
                r, f, t = _eval_method(mname, pname, seed, cs, bs, as_, K, cal,
                                       test, att, assign, nodes, hours_test)
                rows += r + f
                taus += t
            # --- FedAvg con escalador agregado ---
            node_Z = [standardize(nodes["nodes"][k]["T"], agg_mean, agg_scale)
                      for k in range(K)]
            node_n = [len(nodes["nodes"][k]["T"]) for k in range(K)]
            model = train_fedavg_model(node_Z, node_n, seed)
            cal_s = [score_model(model, standardize(nodes["nodes"][k]["C"], agg_mean, agg_scale))
                     for k in range(K)]
            b_s = [score_model(model, standardize(nodes["nodes"][k]["B"], agg_mean, agg_scale))
                   for k in range(K)]
            a_s = [score_model(model, standardize(nodes["nodes"][k]["A"], agg_mean, agg_scale))
                   for k in range(K)]
            r, f, t = _eval_method("fedavg", pname, seed, cal_s, b_s, a_s, K, cal,
                                   test, att, assign, nodes, hours_test)
            rows += r + f
            taus += t
            # --- brazo secundario: FedAvg con escalador local por nodo ---
            if run_secondary and pname == MAIN_PARTITION:
                node_Z = [standardize(nodes["nodes"][k]["T"], loc[k][0], loc[k][2])
                          for k in range(K)]
                model = train_fedavg_model(node_Z, node_n, seed)
                cal_s = [score_model(model, standardize(nodes["nodes"][k]["C"], loc[k][0], loc[k][2]))
                         for k in range(K)]
                b_s = [score_model(model, standardize(nodes["nodes"][k]["B"], loc[k][0], loc[k][2]))
                       for k in range(K)]
                a_s = [score_model(model, standardize(nodes["nodes"][k]["A"], loc[k][0], loc[k][2]))
                       for k in range(K)]
                r, f, t = _eval_method(SECONDARY_METHOD, pname, seed, cal_s, b_s, a_s,
                                       K, cal, test, att, assign, nodes, hours_test)
                rows += r + f
                taus += t
            print(f"[{pname} seed {seed}] done", flush=True)

    return aggregate_study(pd.DataFrame(rows), taus, partitions, seed_list, out_dir)


def aggregate_study(per_seed: pd.DataFrame, taus: list[dict],
                    partitions=PARTITIONS, seed_list=SEEDS,
                    out_dir: Path = OUT) -> dict:
    """Agrega filas por semilla ya guardadas (sin entrenar ni puntuar)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    partitions = list(partitions)
    seed_list = list(seed_list)
    # verificaciones de conteo
    counts = {}
    for pname in partitions:
        for seed in seed_list:
            sub = per_seed[(per_seed["partition"] == pname) & (per_seed["seed"] == seed)]
            for m in sub["method"].unique():
                sm = sub[sub["method"] == m]
                cov = sm[sm["metric"] == "coverage"]
                fa = sm[sm["metric"] == "fa_rate"]
                counts[f"{pname}|{seed}|{m}"] = {
                    "attack_clients": int(cov["client_id"].nunique()),
                    "benign_clients": int(fa["client_id"].nunique()),
                    "nan": int(sm["value"].isna().sum())}
    per_seed.to_csv(out_dir / "per_seed_rows.csv", index=False)
    pd.DataFrame(taus).to_csv(out_dir / "tau_k.csv", index=False)
    results = {"enmienda": 47, "status": "PRELIMINAR", "seeds": seed_list,
               "rules": {"target_fah": TARGET_FAH, "delta_cov_min": DELTA_COV_MIN,
                         "delta_fah_margin": DELTA_FAH_MARGIN,
                         "bootstrap": N_BOOT, "bootstrap_seed": BOOT_SEED,
                         "coverage_units": "pp"},
               "counts": counts, "partitions": {}}
    for pname in partitions:
        sub = per_seed[per_seed["partition"] == pname]
        entry = {"methods": {}}
        for m in sorted(sub["method"].unique()):
            sm = sub[sub["method"] == m]
            cov = sm[(sm["metric"] == "coverage") & (sm["cell"].isin(PRIMARY_CELLS))]
            fa = sm[sm["metric"] == "fa_rate"]
            cov_by_seed, fa_by_seed = {}, {}
            for s, g in cov.groupby("seed"):
                cov_by_seed[int(s)] = float(
                    g.groupby("client_id")["value"].mean().mean())
            for s, g in fa.groupby("seed"):
                fa_by_seed[int(s)] = float(
                    np.sum(g["value"] * g["hours"]) / g["hours"].sum())
            entry["methods"][m] = {
                "coverage_primary_mean_seeds": float(np.mean(list(cov_by_seed.values()))),
                "coverage_primary_by_seed": {str(k): v for k, v in cov_by_seed.items()},
                "fah_pooled_mean_seeds": float(np.mean(list(fa_by_seed.values()))),
                "fah_pooled_by_seed": {str(k): v for k, v in fa_by_seed.items()},
            }
        main_rows = sub[sub["method"].isin(["local", "fedavg"])].copy()
        tables = build_delta_tables(main_rows)
        entry["primary"] = summarize_deltas(tables, PRIMARY_CELLS)
        entry["secondary_by_cell"] = summarize_deltas(tables, ALL_CELLS)[
            "coverage_primary"]["per_cell"]
        if SECONDARY_METHOD in sub["method"].unique():
            sec = sub[sub["method"].isin(["local", SECONDARY_METHOD])].copy()
            sec["method"] = sec["method"].replace({SECONDARY_METHOD: "fedavg"})
            entry["secondary_local_scaler"] = summarize_deltas(
                build_delta_tables(sec), PRIMARY_CELLS)
        results["partitions"][pname] = entry
    (out_dir / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true",
                    help="REQUIERE autorizacion del usuario; sin esta bandera no entrena")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--no-secondary", action="store_true")
    args = ap.parse_args()
    if not args.train:
        print(json.dumps({
            "status": "no_entrenado",
            "motivo": "falta --train (requiere autorizacion tras la Tarea 3)",
            "seeds": SEEDS, "epochs_local": EPOCHS_LOCAL,
            "rounds_fedavg": ROUNDS_FEDAVG, "epochs_per_round": EPOCHS_PER_ROUND,
            "batch": BATCH, "lr": LR, "target_fah": TARGET_FAH,
            "partitions": list(PARTITIONS), "main_partition": MAIN_PARTITION,
            "primary_cells": list(PRIMARY_CELLS), "null_cell": NULL_CELL,
            "secondary_arm": SECONDARY_METHOD + " (solo K=5 no-IID)",
            "bootstrap": N_BOOT, "bootstrap_seed": BOOT_SEED,
            "features": F}, indent=2))
        return
    res = run_study(seed_list=args.seeds, out_dir=args.out,
                    run_secondary=not args.no_secondary)
    print(json.dumps(res, indent=2, ensure_ascii=False)[:4000])


if __name__ == "__main__":
    main()
