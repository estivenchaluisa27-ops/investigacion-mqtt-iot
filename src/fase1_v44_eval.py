"""Enmienda 44: evaluacion exploratoria AE 9 senales vs AE12 vs Alt-Z4 vs HSD.

Solo datos quemados. Puntos de operacion con umbral elegido SOLO en
calibracion (conf42_ben_c+d):
  - OP-iguala (comparacion principal): threshold_at_fa_per_hour a 0.8 FA/h
    realizada en calibracion, igual para todos.
  - OP-0.8b: cluster bootstrap (procedimiento HSD) a objetivo 0.8 FA/h.
Evaluacion benigna: conf42_ben_b + val11. Evaluacion de ataque:
attack_val8..12 + conf42_attack (clientes disjuntos de train/cal/seleccion).
Salida en out/fase1_v44_ae/eval/.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
from scipy.stats import chi2

from .fase1_tau_protocol import exposure_hours
from .fase1_v44_signals import SIGNAL_NAMES, scorable_mask

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "fase1_v44_ae"
SIG = OUT / "signals"
EVAL = OUT / "eval"
TRAIN_SUMMARY = OUT / "train_summary.json"
SCALER = OUT / "scaler_ae9.json"
V3 = ROOT / "out" / "fase1_v3_train"

SEEDS = (42, 43, 44)
ARCHS = ("ae9_s", "ae9_m", "ae9_l")
TRAIN_BLOCK = "conf42_ben_a"
CAL_BLOCKS = ("conf42_ben_c", "conf42_ben_d")
SELECT_BLOCKS = ("val9", "val10")
BENIGN_EVAL = ("conf42_ben_b", "val11")
ATTACK_EVAL = ("attack_val8", "attack_val9", "attack_val10",
               "attack_val11", "attack_val12", "conf42_attack")
DETECT = ("L2-seq", "L2-cond", "L2-drift", "L2-takeover")
CONTROL = "L2-0"
B_BOOT = 10000
B_BOOT_FA = 2000
BOOT_SEED = 20270101
BASE12 = [
    "publish_rate", "subscribe_rate", "inter_arrival_mean_ms",
    "inter_arrival_std_ms", "topic_len_mean", "topic_depth_mean",
    "distinct_topics", "topic_entropy", "qos_mean", "retain_ratio",
    "payload_len_mean", "payload_len_std",
]


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(SIG / f"{name}.csv")


def score_ae(model, X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    Z = (X.astype(float) - mean) / std
    rec = model.predict(Z, batch_size=1024, verbose=0)
    return np.mean((Z - rec) ** 2, axis=1)


def poisson_ci(k: int, hours: float) -> tuple[float, float]:
    lo = 0.0 if k == 0 else float(chi2.ppf(0.025, 2 * k) / 2.0 / hours)
    hi = float(chi2.ppf(0.975, 2 * (k + 1)) / 2.0 / hours)
    return lo, hi


def bootstrap_rate_ci(fa: np.ndarray, hr: np.ndarray, b: int = B_BOOT_FA,
                      seed: int = BOOT_SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(fa), size=(b, len(fa)))
    r = fa[idx].sum(1) / hr[idx].sum(1)
    return float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))


def paired_ci(d: np.ndarray, b: int = B_BOOT, seed: int = BOOT_SEED) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float)
    idx = rng.integers(0, len(d), size=(b, len(d)))
    m = d[idx].mean(1)
    return {"n_clients": int(len(d)), "mean": float(d.mean()),
            "median": float(np.median(d)),
            "ci95_low": float(np.quantile(m, 0.025)),
            "ci95_high": float(np.quantile(m, 0.975)),
            "n_pos": int((d > 0).sum()), "n_zero": int((d == 0).sum()),
            "n_neg": int((d < 0).sum())}


def paired_rate_ci(fa_a: np.ndarray, fa_b: np.ndarray, hr: np.ndarray,
                   b: int = B_BOOT_FA, seed: int = BOOT_SEED) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(hr), size=(b, len(hr)))
    ra = fa_a[idx].sum(1) / hr[idx].sum(1)
    rb = fa_b[idx].sum(1) / hr[idx].sum(1)
    d = ra - rb
    return {"point_a": float(fa_a.sum() / hr.sum()),
            "point_b": float(fa_b.sum() / hr.sum()),
            "point_diff": float(fa_a.sum() / hr.sum() - fa_b.sum() / hr.sum()),
            "ci95_low": float(np.quantile(d, 0.025)),
            "ci95_high": float(np.quantile(d, 0.975))}


def main() -> None:
    EVAL.mkdir(parents=True, exist_ok=True)
    import keras

    ts = json.loads(TRAIN_SUMMARY.read_text(encoding="utf-8"))
    selected = ts["selection"]["selected"]
    scal = json.loads(SCALER.read_text(encoding="utf-8"))
    mean9 = np.asarray(scal["mean"], float)
    std9 = np.asarray(scal["std"], float)
    sc12 = json.loads((V3 / "scalers.json").read_text(encoding="utf-8"))["raw12"]
    m12 = np.asarray(sc12["mean"], float)
    s12 = np.asarray(sc12["std"], float)
    s12 = np.where(s12 < 1e-8, 1.0, s12)

    ben = pd.concat([load(b).assign(block=b) for b in BENIGN_EVAL], ignore_index=True)
    ben = ben[scorable_mask(ben)].reset_index(drop=True)
    ben = ben.sort_values(["client_id", "window_index"]).reset_index(drop=True)
    atk = pd.concat([load(b).assign(block=b) for b in ATTACK_EVAL], ignore_index=True)
    atk = atk[scorable_mask(atk)].reset_index(drop=True)
    atk = atk.sort_values(["client_id", "window_index"]).reset_index(drop=True)
    print(f"benign scorable={len(ben)} clients={ben.client_id.nunique()}; "
          f"attack scorable={len(atk)} clients={atk.client_id.nunique()}", flush=True)

    # ---------- scores de todos los modelos ----------
    scores_ben: dict[str, np.ndarray] = {}
    scores_atk: dict[str, np.ndarray] = {}
    for arch in ARCHS:
        for seed in SEEDS:
            key = f"{arch}__seed{seed}"
            model = keras.models.load_model(OUT / "models" / f"{arch}_seed{seed}.keras")
            scores_ben[key] = score_ae(model, ben[list(SIGNAL_NAMES)].to_numpy(float),
                                       mean9, std9)
            scores_atk[key] = score_ae(model, atk[list(SIGNAL_NAMES)].to_numpy(float),
                                       mean9, std9)
            del model
    for seed in SEEDS:
        key = f"old_ae12__seed{seed}"
        model = keras.models.load_model(V3 / "models" / f"ae12_seed{seed}.keras")
        scores_ben[key] = score_ae(model, ben[BASE12].to_numpy(float), m12, s12)
        scores_atk[key] = score_ae(model, atk[BASE12].to_numpy(float), m12, s12)
        del model

    # ---------- umbrales (de calibracion, ya calculados en train) ----------
    # metodos: nombre -> {op -> (score_key o columna, tau)}
    methods: dict[str, dict[str, Any]] = {}
    for arch in ARCHS:
        for seed in SEEDS:
            thr = ts["architectures"][arch][str(seed)]["thresholds"]
            methods[f"{arch}__seed{seed}"] = {
                "kind": "ae_new", "arch": arch, "seed": seed,
                "ben": scores_ben[f"{arch}__seed{seed}"],
                "atk": scores_atk[f"{arch}__seed{seed}"],
                "tau_iguala": thr["tau_iguala"], "tau_bootstrap": thr["tau_bootstrap"]}
    for seed in SEEDS:
        thr = ts["old_ae12"][str(seed)]["thresholds"]
        methods[f"old_ae12__seed{seed}"] = {
            "kind": "ae_old", "arch": "ae12", "seed": seed,
            "ben": scores_ben[f"old_ae12__seed{seed}"],
            "atk": scores_atk[f"old_ae12__seed{seed}"],
            "tau_iguala": thr["tau_iguala"], "tau_bootstrap": thr["tau_bootstrap"]}
    # Alt-Z4 y HSD: deterministas (score unico)
    for name, col in (("altz4", "alt4"), ("hsd", "u_comb")):
        thr = ts["hsd_altz4_copy"][name]["thresholds"]
        methods[name] = {
            "kind": name, "arch": name, "seed": None,
            "ben": pd.to_numeric(ben[col], errors="coerce").to_numpy(float),
            "atk": pd.to_numeric(atk[col], errors="coerce").to_numpy(float),
            "tau_iguala": thr["tau_iguala"], "tau_bootstrap": thr["tau_bootstrap"]}
    # tau congelado V1 de Alt-Z4/HSD (solo contexto)
    th41 = json.loads((ROOT / "out" / "fase1_v41_eval" / "thresholds_frozen.json")
                      .read_text(encoding="utf-8"))
    pair = json.loads((ROOT / "out" / "fase1_v41_audit" / "pair_z4.json")
                      .read_text(encoding="utf-8"))
    frozen_tau = {"hsd": float(th41["tau_comb"]),
                  "altz4": float(pair["method_AltZ4"]["threshold"])}

    rule_ben = ben["foreign_namespace_share"].astype(float).to_numpy() > 0
    rule_atk = atk["foreign_namespace_share"].astype(float).to_numpy() > 0

    # ---------- evaluacion benigna ----------
    ben_clients = sorted(ben["client_id"].unique())
    ben_idx = {c: np.flatnonzero(ben["client_id"].to_numpy() == c) for c in ben_clients}
    ben_hr = np.array([exposure_hours(ben.iloc[i]) for i in ben_idx.values()])
    hours_ben = float(ben_hr.sum())
    fa_rows: list[dict[str, Any]] = []
    fa_by_method: dict[str, dict[str, Any]] = {}
    for mname, m in methods.items():
        row = {"method": mname, "kind": m["kind"], "arch": m["arch"], "seed": m["seed"]}
        for op, tkey in (("iguala", "tau_iguala"), ("0.8b", "tau_bootstrap")):
            tau = m[tkey]
            alarm = (m["ben"] >= tau) | rule_ben
            fa = int(alarm.sum())
            fa_c = np.array([int(alarm[i].sum()) for i in ben_idx.values()], float)
            lo, hi = poisson_ci(fa, hours_ben)
            blo, bhi = bootstrap_rate_ci(fa_c, ben_hr)
            row[op] = {"tau": float(tau), "fa": fa, "hours": hours_ben,
                       "fa_per_hour": float(fa / hours_ben),
                       "poisson95": [lo, hi], "boot_client95": [blo, bhi],
                       "clients_with_fa": int((fa_c > 0).sum()),
                       "fa_by_block": {b: int(alarm[ben["block"].to_numpy() == b].sum())
                                       for b in BENIGN_EVAL}}
            fa_by_method.setdefault(mname, {"iguala": fa_c, "0.8b": fa_c})[op] = fa_c
        fa_rows.append(row)

    # frozen-context FA/h (solo HSD/Alt-Z4, tau congelado V1)
    frozen_rows = {}
    for name in ("hsd", "altz4"):
        tau = frozen_tau[name]
        m = methods[name]
        alarm = (m["ben"] >= tau) | rule_ben
        fa = int(alarm.sum())
        lo, hi = poisson_ci(fa, hours_ben)
        frozen_rows[name] = {"tau": tau, "fa": fa, "hours": hours_ben,
                             "fa_per_hour": float(fa / hours_ben),
                             "poisson95": [lo, hi]}

    # ---------- evaluacion de ataque ----------
    atk_attack = atk["role"].astype(str).eq("attack").to_numpy()
    post = atk["post_change"].astype(bool).to_numpy()
    pre = atk["pre_change"].astype(bool).to_numpy()
    variant = atk["ladder_variant"].astype(str).to_numpy()
    cid_atk = atk["client_id"].astype(str).to_numpy()
    # clientes de ataque
    atk_clients = sorted(set(cid_atk[atk_attack]))
    client_variant = {}
    client_first_post: dict[str, int] = {}
    client_post_mask: dict[str, np.ndarray] = {}
    for c in atk_clients:
        m = atk_attack & (cid_atk == c)
        client_variant[c] = str(variant[m][0])
        pm = m & post
        client_post_mask[c] = pm
        if pm.any():
            client_first_post[c] = int(atk.loc[pm, "window_index"].min())
    detectable = [c for c in atk_clients if client_variant[c] != CONTROL]

    # matriz de alarmas por metodo/seed
    alarm_atk: dict[str, dict[str, np.ndarray]] = {}
    for mname, m in methods.items():
        alarm_atk[mname] = {}
        for op, tkey in (("iguala", "tau_iguala"), ("0.8b", "tau_bootstrap")):
            s = m["atk"]
            # NaN -> sin alarma
            alarm_atk[mname][op] = (np.nan_to_num(s, nan=-np.inf) >= m[tkey]) | rule_atk

    def per_client_table(op: str) -> pd.DataFrame:
        rows = []
        for c in atk_clients:
            pm = client_post_mask[c]
            base = {"client_id": c, "variant": client_variant[c],
                    "n_post_windows": int(pm.sum())}
            for mname in methods:
                a = alarm_atk[mname][op]
                cov = float(a[pm].mean()) if pm.any() else float("nan")
                base[f"cov__{mname}"] = cov
                al = np.flatnonzero(pm & a)
                base[f"det__{mname}"] = bool(len(al) > 0)
                if len(al):
                    first_idx = int(atk.loc[pm, "window_index"].min())
                    base[f"delay__{mname}"] = float(
                        int(atk.loc[al[0], "window_index"]) - first_idx)
                else:
                    base[f"delay__{mname}"] = np.nan
            rows.append(base)
        return pd.DataFrame(rows)

    def agg_coverage(pc: pd.DataFrame, cols: list[str], variant_filter=None) -> dict:
        d = pc if variant_filter is None else pc[pc["variant"].isin(variant_filter)]
        out = {}
        for col in cols:
            vals = d[col].to_numpy(float)
            out[col] = {"client_mean_coverage": float(np.nanmean(vals)),
                        "n_clients": int(len(vals))}
        return out

    # AE nuevo (arquitectura seleccionada) y AE antiguo: media de semillas por cliente
    def add_seedmean(pc: pd.DataFrame, prefix: str, key: str) -> list[str]:
        cols = [f"cov__{prefix}__seed{s}" for s in SEEDS]
        pc[f"cov__{key}"] = pc[cols].mean(axis=1)
        dcols = [f"det__{prefix}__seed{s}" for s in SEEDS]
        pc[f"det__{key}"] = pc[dcols].any(axis=1)
        delay_cols = [f"delay__{prefix}__seed{s}" for s in SEEDS]
        pc[f"delay__{key}"] = pc[delay_cols].min(axis=1)
        return [f"cov__{key}"]
    pc_ig = per_client_table("iguala")
    add_seedmean(pc_ig, selected, "ae_new")
    add_seedmean(pc_ig, "old_ae12", "ae_old")
    pc_b = per_client_table("0.8b")
    add_seedmean(pc_b, selected, "ae_new")
    add_seedmean(pc_b, "old_ae12", "ae_old")

    pc_ig.to_csv(EVAL / "per_client_iguala.csv", index=False)
    pc_b.to_csv(EVAL / "per_client_0p8b.csv", index=False)

    # resumen por metodo/op (todas las arquitecturas y semillas)
    summary_rows = []
    for op, pc in (("iguala", pc_ig), ("0.8b", pc_b)):
        for mname, m in methods.items():
            col = f"cov__{mname}"
            row = {"op": op, "method": mname, "kind": m["kind"], "arch": m["arch"],
                   "seed": m["seed"], "tau": float(m["tau_iguala" if op == "iguala" else "tau_bootstrap"])}
            for vf, label in ((DETECT, "global_excl_L2_0"), (("L2-seq",), "L2-seq"),
                              (("L2-cond",), "L2-cond"), (("L2-drift",), "L2-drift"),
                              (("L2-takeover",), "L2-takeover"), ((CONTROL,), "L2-0")):
                d = pc[pc["variant"].isin(list(vf))]
                vals = d[col].to_numpy(float)
                row[f"cov_{label}"] = float(np.nanmean(vals)) if len(vals) else float("nan")
                if label not in ("L2-0",):
                    row[f"clients_{label}"] = int(len(vals))
                row[f"detclients_{label}"] = int(d[f"det__{mname}"].sum()) if len(d) else 0
            # delay: todos los clientes detectables (NaN si no detectado)
            dd = pc[pc["variant"].isin(DETECT)][f"delay__{mname}"].to_numpy(float)
            row["delay_median_detected"] = float(np.nanmedian(dd)) if np.isfinite(dd).any() else float("nan")
            row["delay_detected_clients"] = int(np.isfinite(dd).sum())
            row["delay_undetected"] = int((~np.isfinite(dd)).sum())
            # benignos dentro de bloques de ataque (secundario)
            benm = atk["role"].astype(str).isin(["benign_matched", "benign_base"]).to_numpy()
            a = alarm_atk[mname][op]
            row["attackblock_benign_fa"] = int(a[benm].sum())
            row["attackblock_benign_hours"] = float(exposure_hours(atk[benm]))
            row["attackblock_benign_fa_per_hour"] = float(
                row["attackblock_benign_fa"] / row["attackblock_benign_hours"])
            fa = fa_by_method.get(mname, {}).get(op)
            if fa is not None:
                fb = next(r for r in fa_rows if r["method"] == mname)[op]
                row["benign_fa"] = fb["fa"]
                row["benign_hours"] = fb["hours"]
                row["benign_fa_per_hour"] = fb["fa_per_hour"]
                row["benign_poisson_lo"], row["benign_poisson_hi"] = fb["poisson95"]
                row["benign_boot_lo"], row["benign_boot_hi"] = fb["boot_client95"]
            else:
                row["benign_fa_per_hour"] = np.nan
            summary_rows.append(row)
    table = pd.DataFrame(summary_rows)
    table.to_csv(EVAL / "table_methods.csv", index=False)

    # ---------- comparaciones pareadas (OP-iguala principal; tambien 0.8b) ----------
    def paired_for(pc: pd.DataFrame, a: str, b: str) -> dict:
        da = pc.loc[pc["variant"].isin(DETECT), f"cov__{a}"].to_numpy(float)
        db = pc.loc[pc["variant"].isin(DETECT), f"cov__{b}"].to_numpy(float)
        out = paired_ci(da - db)
        out["mean_a"] = float(np.nanmean(da))
        out["mean_b"] = float(np.nanmean(db))
        out["by_variant"] = {}
        for v in DETECT:
            m = pc["variant"].to_numpy() == v
            out["by_variant"][v] = paired_ci(pc.loc[m, f"cov__{a}"].to_numpy(float)
                                             - pc.loc[m, f"cov__{b}"].to_numpy(float))
        return out

    paired = {}
    for op, pc in (("iguala", pc_ig), ("0.8b", pc_b)):
        paired[op] = {
            "ae_new_vs_altz4": paired_for(pc, "ae_new", "altz4"),
            "ae_new_vs_hsd": paired_for(pc, "ae_new", "hsd"),
            "ae_new_vs_ae_old": paired_for(pc, "ae_new", "ae_old"),
            "ae_old_vs_altz4": paired_for(pc, "ae_old", "altz4"),
            "altz4_vs_hsd": paired_for(pc, "altz4", "hsd"),
        }
        for arch in ARCHS:
            for seed in SEEDS:
                paired[op][f"{arch}__seed{seed}_vs_altz4"] = paired_for(
                    pc, f"{arch}__seed{seed}", "altz4")

    # FA/h pareada (bootstrap por cliente) en evaluacion benigna
    fa_paired = {}
    for op in ("iguala", "0.8b"):
        fa_paired[op] = {}
        for a, b in (("ae_new", "altz4"), ("ae_new", "hsd"), ("ae_new", "ae_old"),
                     ("ae_old", "altz4"), ("altz4", "hsd")):
            def get_fa(key: str) -> np.ndarray:
                if key == "ae_new":
                    cols = [fa_by_method[f"{selected}__seed{s}"][op] for s in SEEDS]
                    return np.mean(np.vstack(cols), axis=0)
                if key == "ae_old":
                    cols = [fa_by_method[f"old_ae12__seed{s}"][op] for s in SEEDS]
                    return np.mean(np.vstack(cols), axis=0)
                return fa_by_method[key][op]
            fa_paired[op][f"{a}_vs_{b}"] = paired_rate_ci(get_fa(a), get_fa(b), ben_hr)
    # FA/h pareada por semilla AE nuevo vs Alt-Z4
    for op in ("iguala", "0.8b"):
        for s in SEEDS:
            fa_paired[op][f"{selected}__seed{s}_vs_altz4"] = paired_rate_ci(
                fa_by_method[f"{selected}__seed{s}"][op], fa_by_method["altz4"][op], ben_hr)

    # ---------- decision predefinida (OP-iguala) ----------
    cov_cmp = paired["iguala"]["ae_new_vs_altz4"]
    fa_cmp = fa_paired["iguala"]["ae_new_vs_altz4"]
    # AE nuevo: FA/h media de semillas (para el chequeo de presupuesto)
    ae_fa_cols = [fa_by_method[f"{selected}__seed{s}"]["iguala"] for s in SEEDS]
    ae_fa_h = float(np.sum(np.mean(np.vstack(ae_fa_cols), axis=0)) / hours_ben)
    alt_fa_h = float(fa_by_method["altz4"]["iguala"].sum() / hours_ben)
    checks = {
        "coverage_ci95_low_ge_minus5pp": bool(cov_cmp["ci95_low"] >= -0.05),
        "ae_fa_per_hour_le_1": bool(ae_fa_h <= 1.0),
        "delta_fa_upper_ci_le_plus0p25": bool(fa_cmp["ci95_high"] <= 0.25),
    }
    checks["competitive"] = bool(checks["coverage_ci95_low_ge_minus5pp"]
                                and checks["ae_fa_per_hour_le_1"]
                                and checks["delta_fa_upper_ci_le_plus0p25"])
    decision = {
        "selected_arch": selected,
        "operating_point_primary": "iguala",
        "coverage_ae_new_mean": cov_cmp["mean_a"],
        "coverage_altz4_mean": cov_cmp["mean_b"],
        "coverage_diff_mean": cov_cmp["mean"],
        "coverage_diff_ci95": [cov_cmp["ci95_low"], cov_cmp["ci95_high"]],
        "ae_new_fa_per_hour": ae_fa_h,
        "altz4_fa_per_hour": alt_fa_h,
        "delta_fa_per_hour": fa_cmp["point_diff"],
        "delta_fa_ci95": [fa_cmp["ci95_low"], fa_cmp["ci95_high"]],
        "checks": checks,
        "verdict": "competitivo" if checks["competitive"] else "no competitivo",
    }

    summary = {
        "plan": "fase1_v44_ae_eval",
        "enmienda": 44,
        "exploratory_burned_data": True,
        "selected_arch": selected,
        "selection": ts["selection"],
        "scales_cal_conf42_ben_c_d": json.loads(
            (OUT / "signals_meta.json").read_text(encoding="utf-8"))["scales_cal_conf42_ben_c_d"],
        "benign_eval": {"blocks": list(BENIGN_EVAL), "hours_scorable": hours_ben,
                        "clients": int(ben["client_id"].nunique()),
                        "rows": int(len(ben))},
        "attack_eval": {"blocks": list(ATTACK_EVAL),
                        "clients_attack": len(atk_clients),
                        "clients_detectable": len(detectable),
                        "by_variant": {v: int(sum(1 for c in atk_clients if client_variant[c] == v))
                                       for v in (*DETECT, CONTROL)}},
        "frozen_v1_context_fa": frozen_rows,
        "benign_fa": fa_rows,
        "paired_coverage": paired,
        "paired_fa_per_hour": fa_paired,
        "decision": decision,
    }
    (EVAL / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float),
        encoding="utf-8")
    print(json.dumps(decision, indent=2, default=float), flush=True)


if __name__ == "__main__":
    main()
