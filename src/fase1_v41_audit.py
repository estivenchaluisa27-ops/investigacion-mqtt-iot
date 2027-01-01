"""Auditoria E7 (Enmienda 41) - solo lectura de detector/features/tau.

No modifica el detector, las features ni tau. Usa los bloques ya capturados
(cal10i-l, val11, attack_val12, todos quemados) para corregir cifras,
cuantificar incertidumbre, comparar con max|z|_12 + regla de topico y hacer
ablaciones con tau congelado. Salida: out/fase1_v41_audit/summary.json.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2

from .fase1_tau_protocol import exposure_hours, threshold_cluster_bootstrap
from .fase1_v41_eval import DETECTABLE_MIN, GLOBAL_MIN, VARIANTS
from .fase1_v41_capture import DRIFT_BASELINE_WINDOWS, DRIFT_CLIP, DRIFT_FEATURES

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "out" / "fase1_v41_eval"
OUT = ROOT / "out" / "fase1_v41_audit"
TAU = None  # se llena desde thresholds_frozen.json
N_BOOT = 2000
SEED = 20270101

BASE12 = ("publish_rate", "subscribe_rate", "inter_arrival_mean_ms",
          "inter_arrival_std_ms", "topic_len_mean", "topic_depth_mean",
          "distinct_topics", "topic_entropy", "qos_mean", "retain_ratio",
          "payload_len_mean", "payload_len_std")


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    cal = pd.read_csv(EVAL / "cal_all_features.csv")
    val = pd.read_csv(EVAL / "val11_features.csv")
    atk = pd.read_csv(EVAL / "attack_val12_features.csv")
    th = json.loads((EVAL / "thresholds_frozen.json").read_text(encoding="utf-8"))
    return cal, val, atk, th


def poisson_ci(k: int, hours: float) -> tuple[float, float]:
    if k == 0:
        lo = 0.0
    else:
        lo = float(chi2.ppf(0.025, 2 * k) / 2.0)
    hi = float(chi2.ppf(0.975, 2 * (k + 1)) / 2.0)
    return lo / hours, hi / hours


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def client_bootstrap_fa(val: pd.DataFrame, col: str, n_boot: int = N_BOOT,
                        seed: int = SEED) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    clients = np.array(sorted(val["client_id"].unique()))
    stats = []
    for c in clients:
        g = val[val["client_id"] == c]
        stats.append((int(g[col].sum()), exposure_hours(g)))
    fa = np.array([s[0] for s in stats], dtype=float)
    hrs = np.array([s[1] for s in stats], dtype=float)
    idx = rng.integers(0, len(clients), size=(n_boot, len(clients)))
    rates = fa[idx].sum(axis=1) / hrs[idx].sum(axis=1)
    return {"point": float(fa.sum() / hrs.sum()),
            "boot_low": float(np.quantile(rates, 0.025)),
            "boot_high": float(np.quantile(rates, 0.975)),
            "boot_median": float(np.median(rates)),
            "boot_frac_le_1": float(np.mean(rates <= 1.0))}


def _bootstrap_cluster_recall(df: pd.DataFrame, alarm_col: str, mask: pd.DataFrame,
                              n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, Any]:
    """Bootstrap por cliente estratificado por variante (para global y familias)."""
    rng = np.random.default_rng(seed)
    sub = df.loc[mask].copy()
    variant = sub["ladder_variant"].astype(str).to_numpy()
    cid = sub["client_id"].astype(str).to_numpy()
    y = sub[alarm_col].astype(float).to_numpy()
    # unidades = cliente dentro de variante
    units = []
    for v in sorted(set(variant)):
        for c in sorted(set(cid[variant == v])):
            m = (variant == v) & (cid == c)
            units.append((v, c, int(m.sum()), int(y[m].sum())))
    by_variant: dict[str, np.ndarray] = {}
    for v in sorted(set(variant)):
        arr = np.array([[n, k] for vv, c, n, k in units if vv == v], dtype=float)
        idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
        ns = arr[idx, 0].sum(axis=1)
        ks = arr[idx, 1].sum(axis=1)
        by_variant[v] = ks / ns
    # global estratificado (misma composicion de variantes que la muestra)
    tot_n = {}
    tot_k = {}
    for v, c, n, k in units:
        tot_n[v] = tot_n.get(v, 0) + n
        tot_k[v] = tot_k.get(v, 0) + k
    rec_boot = np.zeros(n_boot)
    n_tot = sum(tot_n.values())
    for v in sorted(set(variant)):
        rec_boot += by_variant[v] * tot_n[v]
    rec_boot = rec_boot / n_tot
    point = float(y.mean())
    return {
        "point": point,
        "boot_low": float(np.quantile(rec_boot, 0.025)),
        "boot_high": float(np.quantile(rec_boot, 0.975)),
        "by_variant": {v: {"point": float(tot_k[v] / tot_n[v]),
                           "boot_low": float(np.quantile(by_variant[v], 0.025)),
                           "boot_high": float(np.quantile(by_variant[v], 0.975))}
                       for v in sorted(set(variant))},
    }


def _client_bootstrap_recall(df: pd.DataFrame, alarm_col: str, mask: pd.DataFrame,
                             n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, Any]:
    """Bootstrap por cliente de la proporcion de clientes con >=1 alarma."""
    rng = np.random.default_rng(seed)
    sub = df.loc[mask].copy()
    per = sub.groupby("client_id")[alarm_col].max().astype(float)
    arr = per.to_numpy()
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boot = arr[idx].mean(axis=1)
    k = int(arr.sum())
    n = len(arr)
    lo, hi = wilson_ci(k, n)
    return {"detected_clients": k, "clients": n, "point": float(k / n),
            "wilson_low": lo, "wilson_high": hi,
            "boot_low": float(np.quantile(boot, 0.025)),
            "boot_high": float(np.quantile(boot, 0.975))}


def _delay(atk: pd.DataFrame, alarm_col: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    post = atk[atk["role"] == "attack"].copy()
    for v in VARIANTS:
        dv = post[(post["ladder_variant"] == v)]
        delays_w, delays_s = [], []
        detected = 0
        for cid, g in dv.groupby("client_id"):
            g = g.sort_values("window_index")
            gp = g[g["post_change"]]
            if len(gp) == 0:
                continue
            alarms = gp[gp[alarm_col].astype(bool)]
            if len(alarms) == 0:
                continue
            detected += 1
            first_post = gp.iloc[0]
            first_alarm = alarms.iloc[0]
            delays_w.append(int(first_alarm["window_index"] - first_post["window_index"]))
            delays_s.append(float((first_alarm["window_end_ms"] - first_post["window_start_ms"]) / 1000.0))
        out[v] = {
            "clients": int(dv["client_id"].nunique()),
            "clients_detected": int(detected),
            "delay_windows_median": float(np.median(delays_w)) if delays_w else None,
            "delay_windows_q25": float(np.quantile(delays_w, 0.25)) if delays_w else None,
            "delay_windows_q75": float(np.quantile(delays_w, 0.75)) if delays_w else None,
            "delay_windows_max": float(np.max(delays_w)) if delays_w else None,
            "delay_seconds_median": float(np.median(delays_s)) if delays_s else None,
            "delay_seconds_q25": float(np.quantile(delays_s, 0.25)) if delays_s else None,
            "delay_seconds_q75": float(np.quantile(delays_s, 0.75)) if delays_s else None,
        }
    return out


def _paired_diff(y_det: np.ndarray, y_cmp: np.ndarray, variant: np.ndarray,
                  cid: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, Any]:
    """Diferencia pareada de recall (detector - comparador) con bootstrap por
    cliente estratificado por variante."""
    rng = np.random.default_rng(seed)
    d = y_det - y_cmp
    point = float(d.mean())
    units = []
    for v in sorted(set(variant)):
        for c in sorted(set(cid[variant == v])):
            m = (variant == v) & (cid == c)
            units.append((v, int(m.sum()), float(d[m].sum())))
    by_v: dict[str, np.ndarray] = {}
    n_by_v: dict[str, int] = {}
    for v in sorted(set(variant)):
        arr = np.array([[n, s] for vv, n, s in units if vv == v], dtype=float)
        n_by_v[v] = int(arr[:, 0].sum())
        idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
        by_v[v] = arr[idx, 1].sum(axis=1) / arr[idx, 0].sum(axis=1)
    n_tot = sum(n_by_v.values())
    boot = np.zeros(n_boot)
    for v in sorted(set(variant)):
        boot += by_v[v] * n_by_v[v]
    boot /= n_tot
    return {
        "point": point,
        "boot_low": float(np.quantile(boot, 0.025)),
        "boot_high": float(np.quantile(boot, 0.975)),
        "by_variant": {v: {"point": float(d[variant == v].mean()),
                           "boot_low": float(np.quantile(by_v[v], 0.025)),
                           "boot_high": float(np.quantile(by_v[v], 0.975))}
                       for v in sorted(set(variant))},
    }


def _max_abs_z_fit_cal(cal: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    X = cal[list(BASE12)].to_numpy(float)
    mu = X.mean(axis=0)
    sd = X.std(axis=0, ddof=1)
    sd[sd == 0] = 1.0
    return mu, sd


def _max_abs_z(df: pd.DataFrame, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    X = df[list(BASE12)].to_numpy(float)
    Z = np.abs((X - mu) / sd)
    return Z.max(axis=1)


def run() -> dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    cal, val, atk, th = load()
    tau = float(th["tau_comb"])
    target = float(th["target_fa_per_hour"])

    for d in (cal, val, atk):
        d["alarm_cond"] = d["u_cond"] >= tau
        d["alarm_seq"] = d["u_seq"] >= tau
        d["alarm_drift"] = d["u_drift"] >= tau
        d["alarm_comb"] = d["u_comb"] >= tau
        d["alarm_rule"] = pd.to_numeric(d["foreign_namespace_share"],
                                        errors="coerce").fillna(0.0) > 0
        d["alarm_total"] = d["alarm_comb"] | d["alarm_rule"]

    audit: dict[str, Any] = {"tau": tau, "target_fa_per_hour_cal": target,
                             "enmienda": 41}

    # ---------- A1: L2-0 contado como ataque ----------
    post = atk[(atk["role"] == "attack") & atk["post_change"]].copy()
    pre = atk[(atk["role"] == "attack") & atk["pre_change"]].copy()
    rows = {}
    for v in VARIANTS:
        g = post[post["ladder_variant"] == v]
        rows[v] = {
            "windows": int(len(g)),
            "clients": int(g["client_id"].nunique()),
            "detected_windows": int(g["alarm_total"].sum()),
            "recall_windows": float(g["alarm_total"].mean()),
            "detected_clients": int(g.groupby("client_id")["alarm_total"].max().sum()),
        }
    excl = post[post["ladder_variant"] != "L2-0"]
    all_post = post
    audit["A1_l2_0_counts_as_attack"] = {
        "L2-0_role_values": sorted(atk.loc[atk["ladder_variant"] == "L2-0", "role"].unique().tolist()),
        "L2-0_windows_post": int(len(post[post["ladder_variant"] == "L2-0"])),
        "L2-0_clients": int(post[post["ladder_variant"] == "L2-0"]["client_id"].nunique()),
        "global_including_L2_0": {
            "windows": int(len(all_post)),
            "detected_windows": int(all_post["alarm_total"].sum()),
            "recall_windows": float(all_post["alarm_total"].mean()),
            "clients": int(all_post["client_id"].nunique()),
            "detected_clients": int(all_post.groupby("client_id")["alarm_total"].max().sum()),
        },
        "global_excluding_L2_0": {
            "windows": int(len(excl)),
            "detected_windows": int(excl["alarm_total"].sum()),
            "recall_windows": float(excl["alarm_total"].mean()),
            "clients": int(excl["client_id"].nunique()),
            "detected_clients": int(excl.groupby("client_id")["alarm_total"].max().sum()),
        },
        "L2-0_null_control": rows["L2-0"],
        "L2-0_windows_alarmed": post[(post["ladder_variant"] == "L2-0") & post["alarm_total"]][
            ["client_id", "window_index", "alarm_cond", "alarm_seq", "alarm_drift", "alarm_rule"]
        ].to_dict(orient="records"),
        "per_variant": rows,
        "pre_change_windows": int(len(pre)),
        "pre_change_fa_windows": int(pre["alarm_total"].sum()),
    }

    # ---------- A2: episodios ----------
    eps = 0
    for _, g in val.sort_values(["client_id", "window_index"]).groupby("client_id"):
        a = g["alarm_total"].astype(bool).to_numpy().astype(int)
        eps += int(a[0]) + int(((a[1:] == 1) & (a[:-1] == 0)).sum())
    hrs_val = exposure_hours(val)
    audit["A2_episodes"] = {
        "alarm_windows": int(val["alarm_total"].sum()),
        "episodes": int(eps),
        "hours": float(hrs_val),
        "episodes_per_hour": float(eps / hrs_val),
        "alarm_windows_per_hour": float(val["alarm_total"].sum() / hrs_val),
        "clients_with_alarm": int(val.groupby("client_id")["alarm_total"].any().sum()),
        "clients": int(val["client_id"].nunique()),
    }

    # ---------- A3: IC FA/h ----------
    k_fa = int(val["alarm_total"].sum())
    plo, phi = poisson_ci(k_fa, hrs_val)
    boot_fa = client_bootstrap_fa(val, "alarm_total")
    k_cal = int(cal["u_comb"].ge(tau).sum() + (cal["foreign_namespace_share"] > 0).sum() -
                (cal["u_comb"].ge(tau) & (cal["foreign_namespace_share"] > 0)).sum())
    hrs_cal = exposure_hours(cal)
    cal_lo, cal_hi = poisson_ci(k_cal, hrs_cal)
    audit["A3_fa_ci"] = {
        "val11": {"fa": k_fa, "hours": float(hrs_val),
                  "fa_per_hour": float(k_fa / hrs_val),
                  "poisson_ci95": [plo, phi],
                  "cluster_bootstrap": boot_fa,
                  "claim_rate_le_1": False,
                  "note": "0.827 es la tasa observada; IC95 de Poisson y bootstrap cruzan 1; no se afirma <=1 FA/h"},
        "calibracion": {"fa": k_cal, "hours": float(hrs_cal),
                        "fa_per_hour": float(k_cal / hrs_cal),
                        "poisson_ci95": [cal_lo, cal_hi]},
    }

    # ---------- A4: IC recall por cliente/familia y retardo ----------
    mask_excl = (atk["role"] == "attack") & atk["post_change"] & (atk["ladder_variant"] != "L2-0")
    mask_all = (atk["role"] == "attack") & atk["post_change"]
    rec_excl = _bootstrap_cluster_recall(atk, "alarm_total", mask_excl)
    rec_all = _bootstrap_cluster_recall(atk, "alarm_total", mask_all)
    cli_excl = _client_bootstrap_recall(atk, "alarm_total", mask_excl)
    cli_all = _client_bootstrap_recall(atk, "alarm_total", mask_all)
    win_wilson = {}
    cli_wilson = {}
    for v in VARIANTS:
        m = (atk["role"] == "attack") & atk["post_change"] & (atk["ladder_variant"] == v)
        g = atk.loc[m]
        k = int(g["alarm_total"].sum()); n = int(len(g))
        wlo, whi = wilson_ci(k, n)
        per = g.groupby("client_id")["alarm_total"].max()
        ck = int(per.sum()); cn = int(len(per))
        clo, chi = wilson_ci(ck, cn)
        win_wilson[v] = {"windows": n, "detected": k, "recall": float(k / n),
                         "wilson_low": wlo, "wilson_high": whi}
        cli_wilson[v] = {"clients": cn, "detected": ck, "recall": float(ck / cn),
                         "wilson_low": clo, "wilson_high": chi}
    audit["A4_recall_ci"] = {
        "excluding_L2_0": {"cluster_bootstrap_windows": rec_excl,
                           "client_level": cli_excl,
                           "per_window_wilson": win_wilson,
                           "per_client_wilson": cli_wilson},
        "including_L2_0": {"cluster_bootstrap_windows": rec_all,
                           "client_level": cli_all},
        "detection_delay_excluding_L2_0": _delay(post[post["ladder_variant"] != "L2-0"], "alarm_total"),
        "detection_delay_including_L2_0": _delay(post, "alarm_total"),
        "by_layer_windows_recall": {
            v: {layer: float(post.loc[post["ladder_variant"] == v, f"alarm_{layer}"].mean())
                for layer in ("cond", "seq", "drift", "rule")}
            for v in VARIANTS
        },
    }

    # ---------- A5: por que 0.8 -> 0.53 cal -> 0.83 val11 ----------
    rng = np.random.default_rng(SEED)
    cal_clients = sorted(cal["client_id"].unique())
    per = []
    for c in cal_clients:
        g = cal[cal["client_id"] == c]
        per.append((int((g["u_comb"].ge(tau) | (g["foreign_namespace_share"] > 0)).sum()),
                    exposure_hours(g)))
    fa_vec = np.array([p[0] for p in per], dtype=float)
    h_vec = np.array([p[1] for p in per], dtype=float)
    idx = rng.integers(0, len(cal_clients), size=(1000, len(cal_clients)))
    rates_cal = fa_vec[idx].sum(axis=1) / h_vec[idx].sum(axis=1)
    audit["A5_calibration_gap"] = {
        "target_fa_per_hour": target,
        "expected_fa_at_target_cal": float(target * hrs_cal),
        "observed_fa_cal": k_cal,
        "observed_rate_cal": float(k_cal / hrs_cal),
        "bootstrap_cal_at_tau": {
            "median": float(np.median(rates_cal)),
            "q95": float(np.quantile(rates_cal, 0.95)),
            "q975": float(np.quantile(rates_cal, 0.975)),
            "frac_le_target": float(np.mean(rates_cal <= target)),
            "frac_le_1": float(np.mean(rates_cal <= 1.0)),
        },
        "observed_val11": {"fa": k_fa, "hours": float(hrs_val),
                           "rate": float(k_fa / hrs_val),
                           "expected_fa_at_target_val11": float(target * hrs_val)},
        "explanation": ("El bootstrap de clientes exige que el cuantil 0.95 de la tasa "
                        "FA/h remuestreada sea <=0.8, no que la tasa puntual sea 0.8; "
                        "por eso la tasa completa de cal es 0.53 (20 FA). En val11 la tasa "
                        "observada es 0.83 (8 FA), consistente con el objetivo dentro de "
                        "la variacion muestral (IC95 Poisson 0.36-1.63)."),
    }

    # ---------- B6: que aporta cada capa; sin autoencoder; computo/RAM ----------
    cal_u_full = {
        "cond_cdf_values": int(cal["roll_mean_4"].notna().sum()),
        "cond_unique": int(cal["roll_mean_4"].dropna().nunique()),
        "seq_unique": int(cal["topic_repeat_run_mean_frac"].nunique()),
        "drift_cdf_values": int(cal["drift_win"].notna().sum()),
        "drift_unique": int(cal["drift_win"].dropna().nunique()),
    }
    # CDF arrays: cond y drift guardan valores ordenados (float32 4 B); seq valores unicos
    cdf_bytes_full = 4 * (cal_u_full["cond_cdf_values"] + cal_u_full["drift_cdf_values"] + cal_u_full["seq_unique"])
    cdf_bytes_q1024 = 4 * 1024 * 3
    audit["B6_layers_resources"] = {
        "layers": {
            "cond": "eta^2 de payload_len agrupado por topico canonizado; media movil de 4 ventanas; detecta acoplamiento payload-topico (L2-cond); usa solo metadatos de longitud, no contenido.",
            "seq": "fraccion media de publicaciones consecutivas en racha sobre el mismo topico dentro de la ventana; detecta L2-seq.",
            "drift": "desviacion de publish_rate y payload_len_mean respecto a la mediana de las primeras 20 ventanas del cliente, normalizada por escala global, clip 4, media movil 4; detecta L2-drift.",
            "rule": "foreign_namespace_share > 0: publicar en topico fuera del namespace permitido del cliente; detecta L2-takeover (requiere mapa de topics permitidos).",
        },
        "uses_autoencoder": False,
        "autoencoder_check": "src/fase1_v41_eval.py y src/fase1_v41_capture.py no importan keras/tensorflow/tflite ni cargan modelos; las alarmas usan solo u_cond, u_seq, u_drift y foreign_namespace_share.",
        "calibration_arrays": {
            **cal_u_full,
            "cdf_bytes_full_float32": int(cdf_bytes_full),
            "cdf_bytes_if_quantile_table_1024": int(cdf_bytes_q1024),
            "thresholds": {"tau": tau, "scales": [th["scale_publish_rate"], th["scale_payload_len_mean"]]},
        },
        "per_client_state_estimate": {
            "note": "estimacion teorica de diseno, no medida en placa (no hay firmware del detector hibrido)",
            "drift_baseline_20_windows_x_2_float32_B": 20 * 2 * 4,
            "drift_rolling_4_float32_B": 4 * 4,
            "last_topic_and_run_counter_B": 8,
            "window_messages_50_x_(topic_id_u16+payload_len_u16)_B": 50 * 4,
            "client_misc_counters_B": 32,
            "total_per_client_B": 20 * 2 * 4 + 4 * 4 + 8 + 50 * 4 + 32,
            "total_64_clients_B": 64 * (20 * 2 * 4 + 4 * 4 + 8 + 50 * 4 + 32),
            "compute_per_window": ("O(50) para acumular por topico (conteo, suma y suma de cuadrados de payload y rachas) "
                                   "+ O(k) para eta^2 con k topicos activos + O(1) para medias moviles y umbral; "
                                   "sin multiplicaciones de matrices ni red neuronal."),
        },
    }

    # ---------- B7: comparador max|z|_12 + regla ----------
    mu, sd = _max_abs_z_fit_cal(cal)
    cal_z = _max_abs_z(cal, mu, sd)
    val_z = _max_abs_z(val, mu, sd)
    atk_z = _max_abs_z(atk, mu, sd)
    cal["mz"] = cal_z; val["mz"] = val_z; atk["mz"] = atk_z
    tau_mz = float(threshold_cluster_bootstrap(cal.reset_index(drop=True), cal_z,
                                               target, alpha=0.95, n_boot=400, seed=0))
    val["alarm_mz"] = val_z >= tau_mz
    val["alarm_mz_rule"] = val["alarm_mz"] | val["alarm_rule"]
    atk["alarm_mz"] = atk_z >= tau_mz
    atk["alarm_mz_rule"] = atk["alarm_mz"] | atk["alarm_rule"]
    cal["alarm_mz"] = cal_z >= tau_mz
    cal["alarm_mz_rule"] = cal["alarm_mz"] | cal["alarm_rule"]
    fa_mz = int(val["alarm_mz"].sum()); fa_mzr = int(val["alarm_mz_rule"].sum())
    comp_fa = {
        "tau_mz": tau_mz,
        "cal_fa_mz": int(cal["alarm_mz"].sum()),
        "cal_fa_mz_rule": int(cal["alarm_mz_rule"].sum()),
        "val11_mz": {"fa": fa_mz, "hours": float(hrs_val), "fa_per_hour": float(fa_mz / hrs_val),
                     "poisson_ci95": list(poisson_ci(fa_mz, hrs_val)),
                     "bootstrap": client_bootstrap_fa(val, "alarm_mz")},
        "val11_mz_rule": {"fa": fa_mzr, "hours": float(hrs_val), "fa_per_hour": float(fa_mzr / hrs_val),
                          "poisson_ci95": list(poisson_ci(fa_mzr, hrs_val)),
                          "bootstrap": client_bootstrap_fa(val, "alarm_mz_rule")},
    }
    rec_cmp = {}
    for v in VARIANTS:
        m = (atk["role"] == "attack") & atk["post_change"] & (atk["ladder_variant"] == v)
        g = atk.loc[m]
        rec_cmp[v] = {
            "n": int(len(g)),
            "mz": float(g["alarm_mz"].mean()),
            "mz_rule": float(g["alarm_mz_rule"].mean()),
            "hsd": float(g["alarm_total"].mean()),
        }
    m_excl = (atk["role"] == "attack") & atk["post_change"] & (atk["ladder_variant"] != "L2-0")
    g_excl = atk.loc[m_excl]
    rec_cmp["global_excluding_L2_0"] = {
        "n": int(len(g_excl)), "mz": float(g_excl["alarm_mz"].mean()),
        "mz_rule": float(g_excl["alarm_mz_rule"].mean()),
        "hsd": float(g_excl["alarm_total"].mean())}
    m_all = (atk["role"] == "attack") & atk["post_change"]
    g_all = atk.loc[m_all]
    rec_cmp["global_including_L2_0"] = {
        "n": int(len(g_all)), "mz": float(g_all["alarm_mz"].mean()),
        "mz_rule": float(g_all["alarm_mz_rule"].mean()),
        "hsd": float(g_all["alarm_total"].mean())}
    # diferencias pareadas (detector - comparador) sobre post-cambio excluyendo L2-0 y por variante
    sub = atk.loc[m_excl].copy()
    paired_mz = _paired_diff(sub["alarm_total"].to_numpy(float),
                             sub["alarm_mz_rule"].to_numpy(float),
                             sub["ladder_variant"].to_numpy(), sub["client_id"].to_numpy())
    paired_mz_only = _paired_diff(sub["alarm_total"].to_numpy(float),
                                  sub["alarm_mz"].to_numpy(float),
                                  sub["ladder_variant"].to_numpy(), sub["client_id"].to_numpy())
    # por variante (excluyendo L2-0, que se reporta como control)
    paired_by_v = {}
    for v in VARIANTS:
        mv = (atk["role"] == "attack") & atk["post_change"] & (atk["ladder_variant"] == v)
        gv = atk.loc[mv]
        if len(gv) == 0:
            continue
        paired_by_v[v] = _paired_diff(gv["alarm_total"].to_numpy(float),
                                      gv["alarm_mz_rule"].to_numpy(float),
                                      gv["ladder_variant"].to_numpy(),
                                      gv["client_id"].to_numpy())
    audit["B7_comparator_maxz_rule"] = {
        "fit": {"features": list(BASE12), "mean": mu.tolist(), "std": sd.tolist()},
        "fa": comp_fa,
        "recall": rec_cmp,
        "paired_diff_vs_mz_rule_excluding_L2_0": paired_mz,
        "paired_diff_vs_mz_only_excluding_L2_0": paired_mz_only,
        "paired_diff_by_variant_vs_mz_rule": paired_by_v,
        "note": "Diferencia = recall MQTT-HSD - recall max|z|_12+regla; IC95 bootstrap por cliente estratificado.",
    }

    # ---------- B8: ablaciones con tau congelado ----------
    def eval_alarm(df: pd.DataFrame, alarm: pd.Series, mask: pd.Series | None = None) -> dict[str, Any]:
        if mask is None:
            mask = df["role"].isin(["benign_matched", "benign_base"])
        hrs = exposure_hours(df[mask])
        fa = int(alarm[mask].sum())
        return {"fa": fa, "fa_per_hour": float(fa / hrs) if hrs else float("nan"),
                "recall_by_variant": {
                    v: float(alarm[(df["role"] == "attack") & df["post_change"]
                                   & (df["ladder_variant"] == v)].mean())
                    for v in VARIANTS},
                "global_excluding_L2_0": float(alarm[(df["role"] == "attack") & df["post_change"]
                                                     & (df["ladder_variant"] != "L2-0")].mean()),
                "global_including_L2_0": float(alarm[(df["role"] == "attack") & df["post_change"]].mean()),
            }

    ablation = {}
    combos = {
        "full": ("cond", "seq", "drift", "rule"),
        "no_cond": ("seq", "drift", "rule"),
        "no_seq": ("cond", "drift", "rule"),
        "no_drift": ("cond", "seq", "rule"),
        "no_rule": ("cond", "seq", "drift"),
        "only_cond": ("cond",),
        "only_seq": ("seq",),
        "only_drift": ("drift",),
        "only_rule": ("rule",),
        "cond_seq": ("cond", "seq"),
        "cond_drift": ("cond", "drift"),
        "seq_drift": ("seq", "drift"),
    }
    for name, layers in combos.items():
        v_alarm = pd.Series(False, index=val.index)
        a_alarm = pd.Series(False, index=atk.index)
        for lay in layers:
            v_alarm = v_alarm | val[f"alarm_{lay}"].astype(bool)
            a_alarm = a_alarm | atk[f"alarm_{lay}"].astype(bool)
        v_eval = {"fa": int(v_alarm.sum()),
                  "fa_per_hour": float(v_alarm.sum() / hrs_val),
                  "poisson_ci95": list(poisson_ci(int(v_alarm.sum()), hrs_val))}
        ben_mask = atk["role"].isin(["benign_matched", "benign_base"])
        atk_hrs = exposure_hours(atk[ben_mask])
        a_eval = {
            "benign_fa": int(a_alarm[ben_mask].sum()),
            "benign_fa_per_hour": float(a_alarm[ben_mask].sum() / atk_hrs),
            "recall_by_variant": {
                v: float(a_alarm[(atk["role"] == "attack") & atk["post_change"]
                                 & (atk["ladder_variant"] == v)].mean())
                for v in VARIANTS},
            "global_excluding_L2_0": float(a_alarm[(atk["role"] == "attack") & atk["post_change"]
                                                   & (atk["ladder_variant"] != "L2-0")].mean()),
            "global_including_L2_0": float(a_alarm[(atk["role"] == "attack") & atk["post_change"]].mean()),
        }
        ablation[name] = {"layers": list(layers), "val11": v_eval, "attack_val12": a_eval}
    audit["B8_ablation_frozen_tau"] = {
        "note": ("Ablacion con tau congelado; al quitar capas la FA baja y no se recalibra "
                 "para no modificar tau; mide contribucion marginal bajo el mismo umbral."),
        "configs": ablation,
    }

    (OUT / "summary.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    return audit


if __name__ == "__main__":
    res = run()
    print("[v41-audit] escrito en", OUT)
