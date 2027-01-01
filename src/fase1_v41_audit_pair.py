"""Auditoria E7 - comparacion pareada por cliente: MQTT-HSD vs Alt-Z4 (|z|max
con media movil de 4 ventanas por senal + regla).

No modifica MQTT-HSD, sus features ni su tau. Solo anade un metodo alternativo
de diagnostico, calibra SU umbral unicamente en cal10i-l (igualando la tasa
FA/h realizada de HSD en cal) y evalua en val11/attack_val12 quemados.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .fase1_tau_protocol import exposure_hours, threshold_at_fa_per_hour
from .fase1_v41_audit import wilson_ci

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "out" / "fase1_v41_eval"
OUT = ROOT / "out" / "fase1_v41_audit"
BASEW = 20
ROLL = 4
FIRST_VALID = BASEW + ROLL - 1  # 23
SIG_RAW = ("payload_topic_eta2", "topic_repeat_run_mean_frac",
           "publish_rate", "payload_len_mean")
N_BOOT = 2000
SEED = 20270102


def _scales(cal: pd.DataFrame) -> dict[str, float]:
    sc = {}
    for s in SIG_RAW:
        res = []
        for _, g in cal.groupby("client_id"):
            x = g[s].astype(float)
            res.append((x - x.median()).dropna().to_numpy())
        sc[s] = float(np.nanstd(np.concatenate(res), ddof=1))
    return sc


def _alt4_score(d: pd.DataFrame, scales: dict[str, float]) -> pd.Series:
    """|z| por senal: baseline mediana primeras 20 ventanas; z=|x-base|/scale;
    z_raw[:20]=NaN; media movil 4 de z; score = max de las 4 senales."""
    out = pd.Series(np.nan, index=d.index, dtype=float)
    for _, g in d.sort_values(["client_id", "window_index"]).groupby("client_id"):
        zs = []
        for s in SIG_RAW:
            x = g[s].astype(float).to_numpy()
            base = np.nanmedian(x[:BASEW])
            z = np.abs(x - base) / scales[s]
            z = np.where(np.isfinite(z), z, np.nan)
            z[:BASEW] = np.nan
            sm = pd.Series(z).rolling(ROLL, min_periods=ROLL).mean().to_numpy()
            zs.append(sm)
        Z = np.vstack(zs)
        with np.errstate(all="ignore"):
            score = np.nanmax(Z, axis=0)
        out.loc[g.index] = score
    return out


def _boot_single_fa(df: pd.DataFrame, alarm: np.ndarray, n_boot: int = N_BOOT,
                    seed: int = SEED) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    clients = sorted(df["client_id"].unique())
    fa, hr = [], []
    for c in clients:
        m = df["client_id"].to_numpy() == c
        fa.append(int(alarm[m].sum()))
        hr.append(exposure_hours(df[m]))
    fa = np.array(fa, float); hr = np.array(hr, float)
    idx = rng.integers(0, len(clients), size=(n_boot, len(clients)))
    rates = fa[idx].sum(1) / hr[idx].sum(1)
    return {"fa": int(fa.sum()), "hours": float(hr.sum()),
            "fa_per_hour": float(fa.sum() / hr.sum()),
            "boot_low": float(np.quantile(rates, 0.025)),
            "boot_high": float(np.quantile(rates, 0.975))}


def _client_window_frac(atk: pd.DataFrame, alarm: np.ndarray, mask: pd.Series) -> pd.DataFrame:
    sub = atk.loc[mask, ["client_id", "window_index", "ladder_variant"]].copy()
    sub["a"] = alarm[mask]
    rows = []
    for cid, g in sub.groupby("client_id"):
        rows.append({"client_id": cid, "variant": g["ladder_variant"].iloc[0],
                     "n": int(len(g)), "k": int(g["a"].sum()),
                     "frac": float(g["a"].mean())})
    return pd.DataFrame(rows)


def _delay_per_client(atk: pd.DataFrame, alarm: np.ndarray) -> pd.DataFrame:
    sub = atk.copy()
    sub["_alarm"] = alarm
    rows = []
    post = sub[(sub["role"] == "attack") & sub["post_change"]].sort_values(["client_id", "window_index"])
    for cid, g in post.groupby("client_id"):
        first = g.iloc[0]
        al = g[g["_alarm"]]
        if len(al) == 0:
            rows.append({"client_id": cid, "variant": g["ladder_variant"].iloc[0],
                         "detected": False, "delay_windows": np.nan, "delay_seconds": np.nan})
        else:
            fa = al.iloc[0]
            rows.append({"client_id": cid, "variant": g["ladder_variant"].iloc[0],
                         "detected": True,
                         "delay_windows": float(fa["window_index"] - first["window_index"]),
                         "delay_seconds": float((fa["window_end_ms"] - first["window_start_ms"]) / 1000.0)})
    return pd.DataFrame(rows)


def _paired_mean_ci(diff: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    d = np.asarray(diff, float)
    n = len(d)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = d[idx].mean(1)
    return {"n_clients": int(n), "mean": float(d.mean()),
            "median": float(np.median(d)),
            "boot_low": float(np.quantile(boot, 0.025)),
            "boot_high": float(np.quantile(boot, 0.975)),
            "n_pos": int((d > 0).sum()), "n_zero": int((d == 0).sum()),
            "n_neg": int((d < 0).sum())}


def run() -> dict[str, Any]:
    cal = pd.read_csv(EVAL / "cal_all_features.csv")
    val = pd.read_csv(EVAL / "val11_features.csv")
    atk = pd.read_csv(EVAL / "attack_val12_features.csv")
    th = json.loads((EVAL / "thresholds_frozen.json").read_text(encoding="utf-8"))
    tau_hsd = float(th["tau_comb"])
    scales = _scales(cal)
    for d in (cal, val, atk):
        d["alt4"] = _alt4_score(d, scales)
        d["rule"] = d["foreign_namespace_share"].fillna(0.0) > 0
        d["hsd"] = (d["u_comb"].to_numpy(float) >= tau_hsd) | d["rule"].to_numpy()
    # subconjunto comun: ventanas donde alt4 tiene score valido (>=23)
    common = lambda d: d[d["window_index"] >= FIRST_VALID].reset_index(drop=True)
    cc, vc, ac = common(cal), common(val), common(atk)
    hrs_cal, hrs_val = exposure_hours(cc), exposure_hours(vc)

    # HSD: tau congelado, solo se mide su FA/h en cal comun
    hsd_cal_fa = int(cc["hsd"].sum())
    hsd_cal_rate = float(hsd_cal_fa / hrs_cal)
    # Alt-Z4: umbral calibrado SOLO en cal10i-l para igualar la FA/h realizada de HSD
    alt_vals = cc["alt4"].to_numpy(float)
    ok = np.isfinite(alt_vals)
    tau_alt = float(threshold_at_fa_per_hour(alt_vals[ok], hrs_cal, hsd_cal_rate))
    for d in (cc, vc, ac):
        d["alt_alarm"] = (d["alt4"].to_numpy(float) >= tau_alt) | d["rule"].to_numpy()

    out: dict[str, Any] = {
        "note": ("Diagnostico con datos quemados; no confirma ni afirma superioridad. "
                 "MQTT-HSD y su tau no se modificaron."),
        "common_subset": {"baseline_windows": BASEW, "roll_windows": ROLL,
                          "first_valid_window_index": FIRST_VALID,
                          "rows_cal": int(len(cc)), "rows_val": int(len(vc)),
                          "rows_atk": int(len(ac)),
                          "hours_cal": float(hrs_cal), "hours_val": float(hrs_val)},
        "methods": {
            "MQTT-HSD": {"tau": tau_hsd, "description": "congelado Enmienda 41"},
            "Alt-Z4": {
                "signals": list(SIG_RAW), "baseline": "mediana primeras 20 ventanas por cliente",
                "scale": scales, "transform": "z=|x-base|/scale; z[:20]=NaN; media movil 4; max de 4 senales; OR regla",
                "threshold": tau_alt,
                "threshold_procedure": "threshold_at_fa_per_hour sobre cal10i-l igualando FA/h realizada de HSD en el subconjunto comun",
            },
        },
        "calibration_equal_fa": {
            "hours": float(hrs_cal),
            "HSD": {"fa": hsd_cal_fa, "fa_per_hour": hsd_cal_rate},
            "Alt-Z4": {"fa": int(cc["alt_alarm"].sum()),
                       "fa_per_hour": float(cc["alt_alarm"].sum() / hrs_cal),
                       "n_scored": int(ok.sum())},
        },
    }
    # FA en val11
    out["val11_fa"] = {
        "hours": float(hrs_val),
        "HSD": _boot_single_fa(vc, vc["hsd"].to_numpy(bool)),
        "Alt-Z4": _boot_single_fa(vc, vc["alt_alarm"].to_numpy(bool)),
    }

    # ---- comparacion pareada por cliente en attack_val12 ----
    post = (ac["role"] == "attack") & ac["post_change"]
    excl = post & (ac["ladder_variant"] != "L2-0")
    for method, col in (("HSD", "hsd"), ("Alt-Z4", "alt_alarm")):
        alarm = ac[col].to_numpy(bool)
        rec = _client_window_frac(ac, alarm, excl)
        cli = rec.groupby("client_id")["k"].sum()
        det = int((cli > 0).sum())
        wlo, whi = wilson_ci(det, len(cli))
        out.setdefault("attack_val12", {})[method] = {
            "window_recall_excl_L2_0": float(rec["k"].sum() / rec["n"].sum()),
            "client_recall_excl_L2_0": {"detected": det, "clients": int(len(cli)),
                                        "recall": float(det / len(cli)),
                                        "wilson_low": wlo, "wilson_high": whi},
            "per_variant_client": {v: {"detected": int((g["k"] > 0).sum()),
                                       "clients": int(len(g))}
                                   for v, g in rec.groupby("variant")},
            "L2_0_control": {
                "windows": int((post & (ac["ladder_variant"] == "L2-0")).sum()),
                "detected_windows": int(alarm[post & (ac["ladder_variant"] == "L2-0")].sum()),
                "detected_clients": int((ac.loc[post & (ac["ladder_variant"] == "L2-0")]
                                         .assign(a=alarm[post & (ac["ladder_variant"] == "L2-0")])
                                         .groupby("client_id")["a"].max()).sum()),
                "clients": int(ac.loc[post & (ac["ladder_variant"] == "L2-0"), "client_id"].nunique()),
            },
        }

    # paired window fraction (client unit), excluding L2-0
    rec_h = _client_window_frac(ac, ac["hsd"].to_numpy(bool), excl).set_index("client_id")
    rec_a = _client_window_frac(ac, ac["alt_alarm"].to_numpy(bool), excl).set_index("client_id")
    frac = pd.DataFrame({"hsd": rec_h["frac"], "alt": rec_a["frac"]}).dropna()
    frac["diff"] = frac["hsd"] - frac["alt"]
    out["paired_window_fraction_excl_L2_0"] = {
        "mean_HSD": float(frac["hsd"].mean()), "mean_AltZ4": float(frac["alt"].mean()),
        "paired_diff_HSD_minus_AltZ4": _paired_mean_ci(frac["diff"].to_numpy()),
        "client_bootstrap_ci95": "en paired_diff_HSD_minus_AltZ4 (remuestreo de clientes)",
        "by_variant": {v: {"mean_HSD": float(g["hsd"].mean()),
                           "mean_AltZ4": float(g["alt"].mean()),
                           "n_clients": int(len(g)),
                           "paired_diff_mean": float(g["diff"].mean())}
                       for v, g in frac.join(rec_h["variant"]).groupby("variant")},
    }

    # paired delay among clients detected by both, excluding L2-0
    dh = _delay_per_client(ac[ac["ladder_variant"] != "L2-0"], ac.loc[ac["ladder_variant"] != "L2-0", "hsd"].to_numpy(bool)).set_index("client_id")
    da = _delay_per_client(ac[ac["ladder_variant"] != "L2-0"], ac.loc[ac["ladder_variant"] != "L2-0", "alt_alarm"].to_numpy(bool)).set_index("client_id")
    both = pd.DataFrame({
        "hsd_w": dh["delay_windows"], "alt_w": da["delay_windows"],
        "hsd_s": dh["delay_seconds"], "alt_s": da["delay_seconds"],
    }).dropna()
    diff_w = (both["hsd_w"] - both["alt_w"]).to_numpy()
    diff_s = (both["hsd_s"] - both["alt_s"]).to_numpy()
    out["paired_detection_delay_excl_L2_0"] = {
        "definition": "retardo = ventana/tiempo desde primera ventana post-cambio hasta primera alarma; se comparan clientes detectados por ambos; IC95 bootstrap por cliente",
        "clients_detected_by_both": int(len(both)),
        "HSD_delay_windows_median": float(both["hsd_w"].median()),
        "AltZ4_delay_windows_median": float(both["alt_w"].median()),
        "HSD_delay_seconds_median": float(both["hsd_s"].median()),
        "AltZ4_delay_seconds_median": float(both["alt_s"].median()),
        "paired_diff_windows_HSD_minus_AltZ4": _paired_mean_ci(diff_w),
        "paired_diff_seconds_HSD_minus_AltZ4": _paired_mean_ci(diff_s),
        "clients_HSD_faster_windows": int((diff_w < 0).sum()),
        "clients_equal_windows": int((diff_w == 0).sum()),
        "clients_HSD_slower_windows": int((diff_w > 0).sum()),
    }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pair.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float),
                                   encoding="utf-8")
    return out


if __name__ == "__main__":
    r = run()
    print("[v41-pair] escrito en", OUT)
