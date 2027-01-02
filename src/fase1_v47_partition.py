"""Enmienda 47: particiones FL (v47) y tabla de heterogeneidad sin valores p.

NO entrena ni puntua ventanas de ataque con ningun modelo. Solo define y mide:
- Perfil benigno por cliente = medianas de publish_rate, payload_len_mean y
  topic_entropy en sus ventanas benignas.
- NO-IID K=5 y K=3: KMeans(random_state=42, n_init=10) sobre el perfil
  estandarizado con media/desv de los 128 clientes de conf42_ben_a.
- IID control K=5: round-robin por client_id ordenado.
- Calibracion (conf42_ben_c) y prueba benigna (conf42_ben_b): asignacion al
  centroide mas cercano del KMeans de entrenamiento (cada bloque se perfila
  con sus propios datos); IID: round-robin por client_id.
- Atacantes (`attack_conf47`, 90): nodo = centroide mas cercano usando SOLO
  sus ventanas anteriores al primer evento de ataque; IID control:
  round-robin de client_id (k = idx mod 5).
- Solapes = 0; horas por nodo; alarmas que sostienen tau_k (0.8 FA/h).
- eta^2 sin valores p (se eliminan Kruskal-Wallis y p de la Enmienda 46),
  tambien para el control IID.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from .fase1_tau_protocol import exposure_hours
from .fase1_v44_features import BLOCKS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "fase1_v47_fl"
ATTACK_DIR = ROOT / "out" / "fase1_v47_capture" / "attack_conf47"
PROFILE_COLS = ["publish_rate", "payload_len_mean", "topic_entropy"]
SHOW_COLS = ["publish_rate", "payload_len_mean", "distinct_topics", "topic_entropy",
             "inter_arrival_mean_ms", "qos_mean", "subscribe_rate"]
BLOCK_NAMES = {"train": "conf42_ben_a", "cal": "conf42_ben_c", "test": "conf42_ben_b"}
TARGET_FAH = 0.8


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


def attack_table() -> pd.DataFrame:
    w = pd.read_csv(ATTACK_DIR / "windows_stride50.csv")
    meta = json.loads((ATTACK_DIR / "summary_conf47.json").read_text(encoding="utf-8"))
    pre = meta["pre_publishes"]
    w["client_id"] = w["client_id"].astype(str)
    w = w.sort_values(["client_id", "window_start_ms"]).reset_index(drop=True)
    w["window_index"] = w.groupby("client_id").cumcount()
    f_idx = {c: int(pre[c]) + (int(pre[c]) - 1) // 25 for c in pre}
    w["f_idx"] = w["client_id"].map(f_idx).fillna(-1).astype(int)
    w["pre_end"] = w["f_idx"] // 50
    w["is_post"] = (w["window_index"] >= w["pre_end"]) & (w["f_idx"] >= 0)
    return w


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    w_tr = windows(BLOCK_NAMES["train"])
    w_cal = windows(BLOCK_NAMES["cal"])
    w_test = windows(BLOCK_NAMES["test"])
    prof_tr = profiles(w_tr)
    P = prof_tr[PROFILE_COLS].to_numpy(float)
    pmean, pstd = P.mean(0), P.std(0)
    pstd_safe = np.where(pstd < 1e-12, 1.0, pstd)
    Z = (P - pmean) / pstd_safe

    result: dict = {
        "enmienda": 47, "profile_features": PROFILE_COLS,
        "train_block": BLOCK_NAMES["train"], "cal_block": BLOCK_NAMES["cal"],
        "test_benign_block": BLOCK_NAMES["test"],
        "excluded": ["val11", "attack_val8..12", "attack_test", "cal10*", "val9/10"],
        "clients_train": int(len(prof_tr)),
        "profile_stats_train": {
            c: {"mean": float(prof_tr[c].mean()), "sd": float(prof_tr[c].std()),
                "min": float(prof_tr[c].min()), "max": float(prof_tr[c].max())}
            for c in PROFILE_COLS},
        "partitions": {},
    }
    assignments: dict[str, dict[str, int]] = {}

    # atacantes: perfil SOLO con ventanas anteriores al primer evento de ataque
    wa = attack_table()
    attack_meta = (wa[wa["role"] == "attack"][["client_id", "family", "variant"]]
                   .drop_duplicates().set_index("client_id"))
    pre_a = wa[~wa["is_post"] & (wa["role"] == "attack")]
    prof_a = pre_a.groupby("client_id")[SHOW_COLS].median()
    n_pre_a = pre_a.groupby("client_id").size()
    n_post_a = wa[wa["is_post"]].groupby("client_id").size()
    Za = ((prof_a[PROFILE_COLS].to_numpy(float) - pmean) / pstd_safe)
    result["attack"] = {
        "block": "attack_conf47", "n_attackers": int(len(attack_meta)),
        "pre_windows_total": int(len(pre_a)), "post_windows_total": int(wa["is_post"].sum()),
        "pre_windows_min": int(n_pre_a.min()), "pre_windows_max": int(n_pre_a.max()),
        "post_windows_min": int(n_post_a.min()), "post_windows_max": int(n_post_a.max()),
        "primary_excludes": "compromised L2 (control nulo)",
        "primary_clients": int((attack_meta["variant"].ne("L2") |
                                attack_meta["family"].ne("compromised")).sum()),
    }

    kmodels: dict[int, KMeans] = {}
    remaps: dict[int, dict[int, int]] = {}
    for K in (5, 3):
        km = KMeans(n_clusters=K, random_state=42, n_init=10).fit(Z)
        comp = km.cluster_centers_.mean(axis=1)
        order = np.argsort(comp)
        remap = {int(old): int(new) for new, old in enumerate(order)}
        kmodels[K] = km
        remaps[K] = remap
        lab_tr = np.array([remap[int(x)] for x in km.labels_])
        assignments[f"noniid_K{K}_train"] = dict(zip(prof_tr.index, lab_tr.tolist()))
        for key in ("cal", "test"):
            w = windows(BLOCK_NAMES[key])
            prof = profiles(w)
            Zx = (prof[PROFILE_COLS].to_numpy(float) - pmean) / pstd_safe
            raw = km.predict(Zx)
            assignments[f"noniid_K{K}_{key}"] = dict(
                zip(prof.index, [remap[int(x)] for x in raw]))
        raw_a = km.predict(Za)
        la = np.array([remap[int(x)] for x in raw_a])
        assignments[f"noniid_K{K}_attack"] = dict(zip(prof_a.index, la.tolist()))

        part: dict = {"sizes": np.bincount(lab_tr, minlength=K).tolist(), "nodes": {}}
        groups_by_node = {}
        for k in range(K):
            mask = lab_tr == k
            ids = prof_tr.index[mask]
            sub = prof_tr.loc[ids]
            g = sub.to_numpy(float)
            groups_by_node[k] = g
            # cal / test / attack por nodo
            cal_ids = [c for c, v in assignments[f"noniid_K{K}_cal"].items() if v == k]
            test_ids = [c for c, v in assignments[f"noniid_K{K}_test"].items() if v == k]
            att_ids = [c for c, v in assignments[f"noniid_K{K}_attack"].items() if v == k]
            cal_w = w_cal[w_cal["client_id"].isin(cal_ids)]
            test_w = w_test[w_test["client_id"].isin(test_ids)]
            att_rows = wa[wa["client_id"].isin(att_ids)]
            att_post = att_rows[att_rows["is_post"]]
            prim = att_rows[att_rows["client_id"].isin(
                attack_meta.index[(attack_meta["variant"] != "L2") |
                                  (attack_meta["family"] != "compromised")])]
            cal_h = float(exposure_hours(cal_w))
            part["nodes"][str(k)] = {
                "n_clients": int(mask.sum()),
                "n_windows": int(w_tr[w_tr["client_id"].isin(ids)].shape[0]),
                "hours": float(exposure_hours(w_tr[w_tr["client_id"].isin(ids)])),
                "client_median": {c: float(sub[c].median()) for c in SHOW_COLS},
                "client_mean": {c: float(sub[c].mean()) for c in SHOW_COLS},
                "client_sd": {c: float(sub[c].std()) for c in SHOW_COLS},
                "cal_clients": int(len(cal_ids)), "cal_windows": int(len(cal_w)),
                "cal_hours": cal_h,
                "tau_k_alarms_supported_0p8": int(np.floor(TARGET_FAH * cal_h)),
                "test_clients": int(len(test_ids)), "test_windows": int(len(test_w)),
                "test_hours": float(exposure_hours(test_w)),
                "attack_clients": int(len(att_ids)),
                "attack_post_windows": int(len(att_post)),
                "attack_post_labeled": int((att_post["label"] == 1).sum()),
                "primary_clients": int(prim["client_id"].nunique()),
                "primary_post_windows": int(prim["is_post"].sum()),
                "primary_post_labeled": int(((prim["label"] == 1) & prim["is_post"]).sum()),
                "primary_attack_clients": {
                    f"{f}|{v}": int(n) for (f, v), n in
                    attack_meta.loc[prim["client_id"].unique()]
                    .groupby(["family", "variant"]).size().items()},
            }
        het = {c: {"eta2": eta2([groups_by_node[k][:, SHOW_COLS.index(c)]
                                 for k in range(K)])}
               for c in SHOW_COLS}
        part["heterogeneity_eta2"] = het
        part["assigned_counts"] = {
            key: np.bincount(list(assignments[f"noniid_K{K}_{key}"].values()),
                             minlength=K).tolist()
            for key in ("cal", "test", "attack")}
        result["partitions"][f"noniid_K{K}"] = part

    # control IID round-robin por client_id ordenado (K=5)
    ids = sorted(prof_tr.index.tolist())
    rr = {c: i % 5 for i, c in enumerate(ids)}
    assignments["iid_rr_K5_train"] = rr
    lab_rr = np.array([rr[c] for c in prof_tr.index])
    part = {"sizes": np.bincount(lab_rr, minlength=5).tolist(), "nodes": {}}
    for key in ("cal", "test"):
        prof = profiles(windows(BLOCK_NAMES[key]))
        ids_k = sorted(prof.index.tolist())
        assignments[f"iid_rr_K5_{key}"] = {c: i % 5 for i, c in enumerate(ids_k)}
    ids_k = sorted(attack_meta.index.tolist())
    assignments["iid_rr_K5_attack"] = {c: i % 5 for i, c in enumerate(ids_k)}
    for k in range(5):
        ids_tr = prof_tr.index[lab_rr == k]
        sub = prof_tr.loc[ids_tr]
        cal_ids = [c for c, v in assignments["iid_rr_K5_cal"].items() if v == k]
        test_ids = [c for c, v in assignments["iid_rr_K5_test"].items() if v == k]
        att_ids = [c for c, v in assignments["iid_rr_K5_attack"].items() if v == k]
        cal_w = w_cal[w_cal["client_id"].isin(cal_ids)]
        test_w = w_test[w_test["client_id"].isin(test_ids)]
        att_rows = wa[wa["client_id"].isin(att_ids)]
        att_post = att_rows[att_rows["is_post"]]
        prim = att_rows[att_rows["client_id"].isin(
            attack_meta.index[(attack_meta["variant"] != "L2") |
                              (attack_meta["family"] != "compromised")])]
        cal_h = float(exposure_hours(cal_w))
        part["nodes"][str(k)] = {
            "n_clients": int(len(ids_tr)),
            "n_windows": int(w_tr[w_tr["client_id"].isin(ids_tr)].shape[0]),
            "hours": float(exposure_hours(w_tr[w_tr["client_id"].isin(ids_tr)])),
            "client_median": {c: float(sub[c].median()) for c in SHOW_COLS},
            "client_mean": {c: float(sub[c].mean()) for c in SHOW_COLS},
            "client_sd": {c: float(sub[c].std()) for c in SHOW_COLS},
            "cal_clients": int(len(cal_ids)), "cal_windows": int(len(cal_w)),
            "cal_hours": cal_h,
            "tau_k_alarms_supported_0p8": int(np.floor(TARGET_FAH * cal_h)),
            "test_clients": int(len(test_ids)), "test_windows": int(len(test_w)),
            "test_hours": float(exposure_hours(test_w)),
            "attack_clients": int(len(att_ids)),
            "attack_post_windows": int(len(att_post)),
            "attack_post_labeled": int((att_post["label"] == 1).sum()),
            "primary_clients": int(prim["client_id"].nunique()),
            "primary_post_windows": int(prim["is_post"].sum()),
            "primary_post_labeled": int(((prim["label"] == 1) & prim["is_post"]).sum()),
            "primary_attack_clients": {
                f"{f}|{v}": int(n) for (f, v), n in
                attack_meta.loc[prim["client_id"].unique()]
                .groupby(["family", "variant"]).size().items()},
        }
    het = {c: {"eta2": eta2([prof_tr.loc[prof_tr.index[lab_rr == k], c].to_numpy(float)
                             for k in range(5)])}
           for c in SHOW_COLS}
    part["heterogeneity_eta2"] = het
    part["assigned_counts"] = {
        key: np.bincount(list(assignments[f"iid_rr_K5_{key}"].values()),
                         minlength=5).tolist()
        for key in ("cal", "test", "attack")}
    result["partitions"]["iid_rr_K5"] = part

    # verificaciones de solape = 0 (train/cal/test benignos y ataque)
    tr_ids = set(prof_tr.index)
    cal_ids_all = set(assignments["noniid_K5_cal"])
    test_ids_all = set(assignments["noniid_K5_test"])
    att_ids_all = set(attack_meta.index)
    result["overlap_checks"] = {
        "train_cal": len(tr_ids & cal_ids_all),
        "train_test": len(tr_ids & test_ids_all),
        "cal_test": len(cal_ids_all & test_ids_all),
        "train_attack": len(tr_ids & att_ids_all),
        "cal_attack": len(cal_ids_all & att_ids_all),
        "test_attack": len(test_ids_all & att_ids_all),
        "all_zero": (not (tr_ids & cal_ids_all) and not (tr_ids & test_ids_all)
                     and not (cal_ids_all & test_ids_all)
                     and not (tr_ids & att_ids_all)
                     and not (cal_ids_all & att_ids_all)
                     and not (test_ids_all & att_ids_all)),
    }
    result["assignments"] = assignments
    (OUT / "partition_v47.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    # copia ligera sin assignments para el reporte
    light = {k: v for k, v in result.items() if k != "assignments"}
    (OUT / "partition_v47_summary.json").write_text(
        json.dumps(light, indent=2, ensure_ascii=False), encoding="utf-8")

    for name, p in result["partitions"].items():
        print(f"\n=== {name} sizes={p['sizes']} ===")
        print("node | cli | cal cli/win/h | test cli/win/h | att cli/post/lab | prim cli/post/lab | tau_k sost")
        for k, v in p["nodes"].items():
            print(f"{k} | {v['n_clients']} | {v['cal_clients']}/{v['cal_windows']}/{v['cal_hours']:.2f} | "
                  f"{v['test_clients']}/{v['test_windows']}/{v['test_hours']:.2f} | "
                  f"{v['attack_clients']}/{v['attack_post_windows']}/{v['attack_post_labeled']} | "
                  f"{v['primary_clients']}/{v['primary_post_windows']}/{v['primary_post_labeled']} | "
                  f"{v['tau_k_alarms_supported_0p8']}")
        print("eta2:", {c: round(p["heterogeneity_eta2"][c]["eta2"], 3) for c in SHOW_COLS[:4]},
              "| assigned:", p["assigned_counts"])
    print("\noverlap:", result["overlap_checks"])
    print("attack:", result["attack"])
    tot = sum(p["nodes"][k]["tau_k_alarms_supported_0p8"] for p in result["partitions"].values() for k in p["nodes"])
    print("alarms by partition:", {
        n: [v["tau_k_alarms_supported_0p8"] for v in p["nodes"].values()]
        for n, p in result["partitions"].items()})


if __name__ == "__main__":
    main()
