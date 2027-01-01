"""Enmienda 46 (correccion): particiones FL y tabla de heterogeneidad.

NO entrena nada. Solo define y mide:
- Perfil benigno por cliente MQTT = medianas de publish_rate, payload_len_mean
  y topic_entropy en sus ventanas benignas.
- Particion NO-IID K=5 y K=3: KMeans (random_state=42, n_init=10) sobre el
  perfil estandarizado (media/desv de los 128 clientes de conf42_ben_a).
- Particion IID control: round-robin por client_id ordenado (K=5).
- Asignacion de clientes de calibracion (conf42_ben_c) y prueba benigna
  (conf42_ben_b + val11) al centroide mas cercano del modelo KMeans de
  entrenamiento (cada bloque se perfila solo con sus propios datos).
- Tabla de diferencias entre nodos + eta^2 + Kruskal-Wallis.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal
from sklearn.cluster import KMeans

from .fase1_v44_features import BLOCKS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "fase1_v46_fl"
PROFILE_COLS = ["publish_rate", "payload_len_mean", "topic_entropy"]
SHOW_COLS = ["publish_rate", "payload_len_mean", "distinct_topics", "topic_entropy",
             "inter_arrival_mean_ms", "qos_mean", "subscribe_rate"]
BLOCK_NAMES = {"train": "conf42_ben_a", "cal": "conf42_ben_c",
               "ben_test_b": "conf42_ben_b", "ben_test_v": "val11"}


def windows(block: str) -> pd.DataFrame:
    cap, sub, _ = BLOCKS[block]
    w = pd.read_csv(ROOT / "out" / cap / sub / "windows_stride50.csv")
    w["client_id"] = w["client_id"].astype(str)
    return w


def profiles(w: pd.DataFrame) -> pd.DataFrame:
    return w.groupby("client_id")[SHOW_COLS].median()


def eta2(groups: list[np.ndarray]) -> float:
    allv = np.concatenate(groups)
    mu = allv.mean()
    ssb = sum(len(g) * (g.mean() - mu) ** 2 for g in groups)
    sst = float(((allv - mu) ** 2).sum())
    return float(ssb / sst) if sst > 0 else 0.0


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    w_tr = windows(BLOCK_NAMES["train"])
    prof_tr = profiles(w_tr)
    hours_tr = (w_tr.assign(d=(w_tr.window_end_ms - w_tr.window_start_ms).clip(lower=0))
                .groupby("client_id")["d"].sum() / 1000.0 / 3600.0)
    n_win_tr = w_tr.groupby("client_id").size()

    P = prof_tr[PROFILE_COLS].to_numpy(float)
    pmean, pstd = P.mean(0), P.std(0)
    Z = (P - pmean) / pstd

    result: dict = {"enmienda": 46, "profile_features": PROFILE_COLS,
                    "train_block": BLOCK_NAMES["train"],
                    "clients_train": int(len(prof_tr)),
                    "profile_stats_train": {
                        c: {"mean": float(prof_tr[c].mean()),
                            "sd": float(prof_tr[c].std()),
                            "min": float(prof_tr[c].min()),
                            "max": float(prof_tr[c].max())}
                        for c in PROFILE_COLS},
                    "within_client_sd_median": {
                        c: float(w_tr.groupby("client_id")[c].std().median())
                        for c in PROFILE_COLS},
                    "partitions": {}}

    assignments: dict[str, dict[str, int]] = {}
    for K in (5, 3):
        km = KMeans(n_clusters=K, random_state=42, n_init=10).fit(Z)
        # etiquetas estables: ordenar clusters por media del centroide compuesto
        comp = km.cluster_centers_.mean(axis=1)
        order = np.argsort(comp)
        remap = {int(old): int(new) for new, old in enumerate(order)}
        lab_tr = np.array([remap[int(x)] for x in km.labels_])
        assignments[f"noniid_K{K}_train"] = dict(zip(prof_tr.index, lab_tr.tolist()))
        for key in ("cal", "ben_test_b", "ben_test_v"):
            w = windows(BLOCK_NAMES[key])
            prof = profiles(w)
            Zx = (prof[PROFILE_COLS].to_numpy(float) - pmean) / pstd
            raw = km.predict(Zx)
            assignments[f"noniid_K{K}_{key}"] = dict(
                zip(prof.index, [remap[int(x)] for x in raw]))

        part = {"sizes": np.bincount(lab_tr, minlength=K).tolist(), "nodes": {}}
        groups_by_node = {}
        for k in range(K):
            mask = lab_tr == k
            ids = prof_tr.index[mask]
            sub = prof_tr.loc[ids]
            g = sub.to_numpy(float)
            groups_by_node[k] = g
            part["nodes"][str(k)] = {
                "n_clients": int(mask.sum()),
                "n_windows": int(n_win_tr.loc[ids].sum()),
                "hours": float(hours_tr.loc[ids].sum()),
                "client_median": {c: float(sub[c].median()) for c in SHOW_COLS},
                "client_mean": {c: float(sub[c].mean()) for c in SHOW_COLS},
                "client_sd": {c: float(sub[c].std()) for c in SHOW_COLS},
            }
        het = {}
        for j, c in enumerate(SHOW_COLS):
            gs = [groups_by_node[k][:, j] for k in range(K)]
            try:
                _, p = kruskal(*gs)
            except ValueError:
                p = float("nan")
            het[c] = {"eta2": eta2(gs), "kruskal_p": float(p)}
        part["heterogeneity"] = het
        # asignacion de calibracion/prueba por centroide
        part["assigned_counts"] = {
            key: np.bincount(list(assignments[f"noniid_K{K}_{key}"].values()),
                             minlength=K).tolist()
            for key in ("cal", "ben_test_b", "ben_test_v")}
        result["partitions"][f"noniid_K{K}"] = part

    # control IID: round-robin por client_id ordenado (K=5)
    ids = sorted(prof_tr.index.tolist())
    rr = {c: i % 5 for i, c in enumerate(ids)}
    assignments["iid_rr_K5_train"] = rr
    part = {"sizes": [], "nodes": {}}
    lab_rr = np.array([rr[c] for c in prof_tr.index])
    nodes = {}
    for k in range(5):
        ids_k = prof_tr.index[lab_rr == k]
        sub = prof_tr.loc[ids_k]
        nodes[str(k)] = {
            "n_clients": int(len(ids_k)),
            "n_windows": int(n_win_tr.loc[ids_k].sum()),
            "hours": float(hours_tr.loc[ids_k].sum()),
            "client_median": {c: float(sub[c].median()) for c in SHOW_COLS},
            "client_mean": {c: float(sub[c].mean()) for c in SHOW_COLS},
            "client_sd": {c: float(sub[c].std()) for c in SHOW_COLS},
        }
    het = {}
    for c in SHOW_COLS:
        gs = [prof_tr.loc[prof_tr.index[lab_rr == k], c].to_numpy(float)
              for k in range(5)]
        try:
            _, p = kruskal(*gs)
        except ValueError:
            p = float("nan")
        het[c] = {"eta2": eta2(gs), "kruskal_p": float(p)}
    part["sizes"] = np.bincount(lab_rr, minlength=5).tolist()
    part["nodes"] = nodes
    part["heterogeneity"] = het
    result["partitions"]["iid_rr_K5"] = part
    # calibracion/prueba en round-robin: round-robin por client_id ordenado
    for key in ("cal", "ben_test_b", "ben_test_v"):
        prof = profiles(windows(BLOCK_NAMES[key]))
        ids_k = sorted(prof.index.tolist())
        assignments[f"iid_rr_K5_{key}"] = {c: i % 5 for i, c in enumerate(ids_k)}

    result["assignments"] = assignments
    (OUT / "partition.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    for name, part in result["partitions"].items():
        print(f"\n=== {name} sizes={part['sizes']} ===")
        hdr = ["node", "clients", "win", "hours"] + SHOW_COLS[:4]
        print(" | ".join(hdr))
        for k, v in part["nodes"].items():
            print(" | ".join([k, str(v["n_clients"]), str(v["n_windows"]),
                              f"{v['hours']:.1f}"] +
                             [f"{v['client_median'][c]:.3f}" for c in SHOW_COLS[:4]]))
        print("eta2:", {c: round(part["heterogeneity"][c]["eta2"], 3)
                        for c in SHOW_COLS[:4]})
        if "assigned_counts" in part:
            print("assigned:", part["assigned_counts"])


if __name__ == "__main__":
    main()
