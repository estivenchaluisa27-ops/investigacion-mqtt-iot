"""Enmienda 48: reconstruccion determinista de los 2 modelos FL elegidos.

SOLO reconstruye (mismo codigo/datos/semillas/hiperparametros de la Enmienda
47, sin variantes):
- FedAvg: noniid_K5, semilla 45, escalador agregado.
- Local: noniid_K5, semilla 42, nodo 0, escalador del nodo 0.
Guarda pesos, escalador, tau_k por nodo y hashes SHA-256 inmediatamente; luego
verifica alarmas por cliente contra out/fase1_v47_fl/per_seed_rows.csv y tau_k
contra tau_k.csv. Si algo no coincide, devuelve codigo != 0 y NO sigue.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd

from .fase1_tau_protocol import exposure_hours
from .fase1_v47_fl import (
    F,
    ROUNDS_FEDAVG,
    aggregate_scaler_stats,
    client_coverage,
    client_fa_rate,
    load_data,
    node_arrays,
    per_client_hours,
    scaler_fit,
    scaler_stats,
    score_model,
    standardize,
    thresholds_for_nodes,
    train_fedavg_model,
    train_local_model,
)

ROOT = Path(__file__).resolve().parents[1]
FL = ROOT / "out" / "fase1_v47_fl"
OUT = ROOT / "out" / "fase1_v48_deploy"
PARTITION = FL / "partition_v47.json"
FEDAVG = {"partition": "noniid_K5", "seed": 45, "method": "fedavg", "name": "fedavg_s45"}
LOCAL = {"partition": "noniid_K5", "seed": 42, "method": "local", "node": 0,
         "name": "local_s42_n0"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def weights_sha256(model) -> str:
    h = hashlib.sha256()
    for w in model.get_weights():
        arr = np.ascontiguousarray(np.asarray(w, dtype="<f4"))
        h.update(str(arr.shape).encode("ascii"))
        h.update(arr.tobytes())
    return h.hexdigest()


def save_weights_npz(model, path: Path) -> None:
    np.savez(path, **{f"w{i}": np.asarray(w) for i, w in enumerate(model.get_weights())})


def save_common(out_dir: Path, name: str, model, mean, var, scale, tau: dict,
                extra: dict) -> dict:
    models_dir = out_dir / "models"
    weights_dir = out_dir / "weights"
    scalers_dir = out_dir / "scalers"
    taus_dir = out_dir / "tau_k"
    for d in (models_dir, weights_dir, scalers_dir, taus_dir):
        d.mkdir(parents=True, exist_ok=True)
    keras_path = models_dir / f"{name}.keras"
    model.save(keras_path)
    wnpz = weights_dir / f"{name}_weights.npz"
    save_weights_npz(model, wnpz)
    scaler = {
        "model": name,
        "features": F,
        "mean": {F[i]: float(mean[i]) for i in range(len(F))},
        "var": {F[i]: float(var[i]) for i in range(len(F))},
        "scale": {F[i]: float(scale[i]) for i in range(len(F))},
        "mean_array": [float(v) for v in mean],
        "var_array": [float(v) for v in var],
        "scale_array": [float(v) for v in scale],
        "n_params": int(model.count_params()),
        **extra,
    }
    sc_path = scalers_dir / f"{name}_scaler.json"
    sc_path.write_text(json.dumps(scaler, indent=2, ensure_ascii=False), encoding="utf-8")
    tau_path = taus_dir / f"{name}_tau_k.json"
    tau_path.write_text(json.dumps(tau, indent=2, ensure_ascii=False), encoding="utf-8")
    hashes = {
        "model": name,
        "keras_file": {"path": str(keras_path), "sha256": sha256_file(keras_path),
                       "bytes": keras_path.stat().st_size},
        "weights_npz": {"path": str(wnpz), "sha256": sha256_file(wnpz)},
        "weights_logical": {"sha256": weights_sha256(model),
                            "shapes": [list(map(int, w.shape)) for w in model.get_weights()]},
        "scaler_file": {"path": str(sc_path), "sha256": sha256_file(sc_path)},
        "tau_k_file": {"path": str(tau_path), "sha256": sha256_file(tau_path)},
    }
    (out_dir / f"hashes_{name}.json").write_text(
        json.dumps(hashes, indent=2, ensure_ascii=False), encoding="utf-8")
    return hashes


def verify_rows(out_dir: Path, name: str, recomputed: pd.DataFrame,
                partition: str, seed: int, method: str, node_filter: int | None) -> dict:
    saved = pd.read_csv(FL / "per_seed_rows.csv")
    saved = saved[(saved["partition"] == partition) & (saved["seed"] == seed)
                  & (saved["method"] == method)]
    if node_filter is not None:
        saved = saved[saved["node"] == node_filter]
    saved = saved[["client_id", "cell", "node", "metric", "value", "hours"]].copy()
    rec = recomputed[["client_id", "cell", "node", "metric", "value", "hours"]].copy()
    saved["key"] = saved["client_id"].astype(str) + "|" + saved["metric"].astype(str)
    rec["key"] = rec["client_id"].astype(str) + "|" + rec["metric"].astype(str)
    m = saved.merge(rec, on="key", suffixes=("_saved", "_rec"))
    missing_saved = sorted(set(rec["key"]) - set(saved["key"]))
    missing_rec = sorted(set(saved["key"]) - set(rec["key"]))
    diff = np.abs(m["value_saved"].to_numpy(float) - m["value_rec"].to_numpy(float))
    mism = m[diff > 1e-12]
    result = {
        "model": name, "partition": partition, "seed": seed, "method": method,
        "node_filter": node_filter,
        "rows_saved": int(len(saved)), "rows_recomputed": int(len(rec)),
        "rows_matched_keys": int(len(m)),
        "missing_in_recomputed": missing_saved[:20],
        "missing_in_saved": missing_rec[:20],
        "n_mismatch_value": int(len(mism)),
        "max_abs_diff": float(diff.max()) if len(diff) else None,
        "mismatches": mism[["client_id_saved", "metric_saved", "value_saved",
                            "value_rec"]].head(20).to_dict("records"),
        "pass": bool(len(mism) == 0 and not missing_saved and not missing_rec
                     and len(m) == len(saved) == len(rec)),
    }
    (out_dir / f"verify_{name}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def verify_tau(out_dir: Path, name: str, tau_rows: list[dict]) -> dict:
    saved = pd.read_csv(FL / "tau_k.csv")
    saved = saved[(saved["partition"] == tau_rows[0]["partition"])
                  & (saved["seed"] == tau_rows[0]["seed"])
                  & (saved["method"] == tau_rows[0]["method"])]
    diffs = []
    for r in tau_rows:
        s = saved[saved["node"] == r["node"]].iloc[0]
        diffs.append({
            "node": int(r["node"]),
            "tau_saved": float(s["tau_tie_0p8"]), "tau_rec": float(r["tau_tie_0p8"]),
            "diff": abs(float(s["tau_tie_0p8"]) - float(r["tau_tie_0p8"])),
            "p95_saved": float(s["tau_p95"]), "p95_rec": float(r["tau_p95"]),
        })
    res = {"model": name, "rows": diffs,
           "max_abs_diff_tau": float(max(d["diff"] for d in diffs)),
           "pass": bool(all(d["diff"] <= 1e-12 for d in diffs))}
    (out_dir / f"verify_tau_{name}.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res


def reconstruct_fedavg(data, part) -> bool:
    assign = {k: part["assignments"][f"noniid_K5_{k}"]
              for k in ("train", "cal", "test", "attack")}
    nodes = node_arrays(data["train"], data["cal"], data["test"], data["attack"], assign)
    K = nodes["K"]
    stats = [scaler_stats(nodes["nodes"][k]["T"]) for k in range(K)]
    agg_mean, agg_var, agg_scale = aggregate_scaler_stats(stats)
    node_Z = [standardize(nodes["nodes"][k]["T"], agg_mean, agg_scale) for k in range(K)]
    node_n = [len(nodes["nodes"][k]["T"]) for k in range(K)]
    model = train_fedavg_model(node_Z, node_n, FEDAVG["seed"])
    # tau_k y scores por nodo (mismo procedimiento que run_study)
    cal_scores, b_scores, a_scores = [], [], []
    for k in range(K):
        cal_scores.append(score_model(model, standardize(nodes["nodes"][k]["C"], agg_mean, agg_scale)))
        b_scores.append(score_model(model, standardize(nodes["nodes"][k]["B"], agg_mean, agg_scale)))
        a_scores.append(score_model(model, standardize(nodes["nodes"][k]["A"], agg_mean, agg_scale)))
    cal = data["cal"]
    cal_hours = [float(exposure_hours(cal.loc[cal["client_id"].isin(nodes["nodes"][k]["cal_ids"])]))
                 for k in range(K)]
    th = thresholds_for_nodes(cal_scores, cal_hours)
    tau = {"model": FEDAVG["name"], "partition": "noniid_K5", "seed": FEDAVG["seed"],
           "method": "fedavg", "target_fah": 0.8, "cal_block": "conf42_ben_c",
           "rows": [{"node": k, "tau_tie_0p8": th["tau_tie_0p8"][k],
                     "tau_p95": th["tau_p95"][k],
                     "alarms_supported": th["alarms_supported"][k],
                     "cal_hours": cal_hours[k]} for k in range(K)]}
    extra = {"type": "fedavg", "partition": "noniid_K5", "seed": FEDAVG["seed"],
             "rounds": ROUNDS_FEDAVG, "node_n": node_n,
             "node_stats_mean": [float(s["mean"][0]) for s in stats],
             "scaler_agg": "estadisticos suficientes n_k, mu_k, var_k"}
    hashes = save_common(OUT, FEDAVG["name"], model, agg_mean, agg_var, agg_scale,
                         tau, extra)
    # verificacion de tau_k
    tau_rows = [{"partition": "noniid_K5", "seed": FEDAVG["seed"], "method": "fedavg",
                 "node": k, "tau_tie_0p8": th["tau_tie_0p8"][k],
                 "tau_p95": th["tau_p95"][k]} for k in range(K)]
    vt = verify_tau(OUT, FEDAVG["name"], tau_rows)
    # filas por cliente recomputadas con _eval_method
    from .fase1_v47_fl import _eval_method
    hours_test = per_client_hours(data["test"])
    cov_rows, fa_rows, _ = _eval_method("fedavg", "noniid_K5", FEDAVG["seed"],
                                        cal_scores, b_scores, a_scores, K, data["cal"],
                                        data["test"], data["attack"], assign, nodes,
                                        hours_test)
    rec = pd.DataFrame(cov_rows + fa_rows).rename(
        columns={"partition": "partition", "seed": "seed", "method": "method"})
    v = verify_rows(OUT, FEDAVG["name"], rec, "noniid_K5", FEDAVG["seed"], "fedavg", None)
    ok = v["pass"] and vt["pass"]
    print(f"[{FEDAVG['name']}] hashes={hashes['weights_logical']['sha256'][:16]}... "
          f"verify_rows pass={v['pass']} maxdiff={v['max_abs_diff']} "
          f"verify_tau pass={vt['pass']}", flush=True)
    return ok


def reconstruct_local(data, part) -> bool:
    assign = {k: part["assignments"][f"noniid_K5_{k}"]
              for k in ("train", "cal", "test", "attack")}
    nodes = node_arrays(data["train"], data["cal"], data["test"], data["attack"], assign)
    k = LOCAL["node"]
    T = nodes["nodes"][k]["T"]
    mean, var, scale = scaler_fit(T)
    Ztr = standardize(T, mean, scale)
    model = train_local_model(Ztr, LOCAL["seed"])
    C, B, A = (nodes["nodes"][k]["C"], nodes["nodes"][k]["B"], nodes["nodes"][k]["A"])
    c_s = score_model(model, standardize(C, mean, scale))
    b_s = score_model(model, standardize(B, mean, scale))
    a_s = score_model(model, standardize(A, mean, scale))
    cal = data["cal"]
    cal_ids = nodes["nodes"][k]["cal_ids"]
    cal_h = float(exposure_hours(cal.loc[cal["client_id"].isin(cal_ids)]))
    th = thresholds_for_nodes([c_s], [cal_h])
    tau = {"model": LOCAL["name"], "partition": "noniid_K5", "seed": LOCAL["seed"],
           "method": "local", "node": k, "target_fah": 0.8,
           "cal_block": "conf42_ben_c",
           "rows": [{"node": k, "tau_tie_0p8": th["tau_tie_0p8"][0],
                     "tau_p95": th["tau_p95"][0],
                     "alarms_supported": th["alarms_supported"][0],
                     "cal_hours": cal_h}]}
    extra = {"type": "local", "partition": "noniid_K5", "seed": LOCAL["seed"],
             "node": k, "epochs": 20}
    hashes = save_common(OUT, LOCAL["name"], model, mean, var, scale, tau, extra)
    tau_rows = [{"partition": "noniid_K5", "seed": LOCAL["seed"], "method": "local",
                 "node": k, "tau_tie_0p8": th["tau_tie_0p8"][0],
                 "tau_p95": th["tau_p95"][0]}]
    vt = verify_tau(OUT, LOCAL["name"], tau_rows)
    # filas por cliente del nodo k
    test = data["test"]
    test_sub = test[test["client_id"].isin(nodes["nodes"][k]["test_ids"])]
    att_ids = set(nodes["nodes"][k]["attack_ids"])
    att = data["attack"]
    mask_post = att["client_id"].isin(att_ids) & att["is_post"].to_numpy()
    post_sub = att[mask_post].reset_index(drop=True)
    a_post_scores = score_model(model, standardize(post_sub[F].to_numpy(float), mean, scale))
    cov = client_coverage(post_sub, a_post_scores, th["tau_tie_0p8"], assign["attack"])
    fa = client_fa_rate(test_sub, b_s, th["tau_tie_0p8"], assign["test"])
    rec = pd.DataFrame(
        [{"client_id": r.client_id, "cell": r.cell, "node": int(r.node),
          "metric": "coverage", "value": float(r.coverage), "hours": np.nan}
         for r in cov.itertuples()] +
        [{"client_id": r.client_id, "cell": "benign", "node": int(r.node),
          "metric": "fa_rate", "value": float(r.fa_rate), "hours": float(r.hours)}
         for r in fa.itertuples()])
    v = verify_rows(OUT, LOCAL["name"], rec, "noniid_K5", LOCAL["seed"], "local", k)
    ok = v["pass"] and vt["pass"]
    print(f"[{LOCAL['name']}] hashes={hashes['weights_logical']['sha256'][:16]}... "
          f"verify_rows pass={v['pass']} maxdiff={v['max_abs_diff']} "
          f"verify_tau pass={vt['pass']}", flush=True)
    return ok


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    part = json.loads(PARTITION.read_text(encoding="utf-8"))
    data = load_data()
    ok_f = reconstruct_fedavg(data, part)
    if not ok_f:
        print("STOP: verificacion FedAvg fallo", flush=True)
        return 2
    ok_l = reconstruct_local(data, part)
    if not ok_l:
        print("STOP: verificacion local fallo", flush=True)
        return 3
    print("OK: ambos modelos reconstruidos, guardados y verificados", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
