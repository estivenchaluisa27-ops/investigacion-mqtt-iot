"""Auditoria E7 - Alt-Z4 fiel al suavizado de HSD (diagnostico, datos quemados).

Alt-Z4: |z| por cliente con baseline mediana de las primeras 20 ventanas y
escala global de cal10i-l, aplicando a cada senal la misma media movil que
HSD usa en esa senal:
  - cond (payload_topic_eta2): roll_mean_4 (MA4) ya aplicada antes del |z|;
  - drift (publish_rate, payload_len_mean): |z| y luego media movil 4;
  - seq (topic_repeat_run_mean_frac): sin media movil (igual que HSD);
  - score = max de las 4 senales |z|; alarma = score >= tau_AltZ4 OR regla.
tau_AltZ4 se calibra SOLO en cal10i-l igualando la FA/h realizada de HSD
(tau congelado de Enmienda 41, sin modificar) en el subconjunto comun.
No modifica MQTT-HSD, sus features ni su tau.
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
FIRST_VALID = 23
SIG = ("roll_mean_4", "topic_repeat_run_mean_frac", "publish_rate", "payload_len_mean")
N_BOOT = 2000
SEED = 20270103


def _scales(cal: pd.DataFrame) -> dict[str, float]:
    sc = {}
    for s in SIG:
        res = []
        for _, g in cal.groupby("client_id"):
            x = g[s].astype(float)
            res.append((x - x.median()).dropna().to_numpy())
        sc[s] = float(np.nanstd(np.concatenate(res), ddof=1))
    return sc


def _alt_z4(d: pd.DataFrame, scales: dict[str, float]) -> pd.Series:
    out = pd.Series(np.nan, index=d.index, dtype=float)
    for _, g in d.sort_values(["client_id", "window_index"]).groupby("client_id"):
        # cond: roll_mean_4 ya es MA4 de eta2; z por cliente, sin otra MA
        x = g["roll_mean_4"].astype(float).to_numpy()
        base = np.nanmedian(x[:BASEW])
        zc = np.abs(x - base) / scales["roll_mean_4"]
        zc[:BASEW] = np.nan
        # drift: rate y payload, z por cliente y luego MA4
        zr = []
        for s in ("publish_rate", "payload_len_mean"):
            x = g[s].astype(float).to_numpy()
            base = np.nanmedian(x[:BASEW])
            z = np.abs(x - base) / scales[s]
            z[:BASEW] = np.nan
            zr.append(pd.Series(z).rolling(ROLL, min_periods=ROLL).mean().to_numpy())
        # seq: sin MA (HSD no usa MA en seq)
        x = g["topic_repeat_run_mean_frac"].astype(float).to_numpy()
        base = np.nanmedian(x[:BASEW])
        zq = np.abs(x - base) / scales["topic_repeat_run_mean_frac"]
        zq[:BASEW] = np.nan
        Z = np.vstack([zc, zr[0], zr[1], zq])
        with np.errstate(all="ignore"):
            zmax = np.full(Z.shape[1], np.nan)
            any_ok = np.isfinite(Z).any(axis=0)
            zmax[any_ok] = np.nanmax(Z[:, any_ok], axis=0)
        out.loc[g.index] = zmax
    return out


def _boot_fa(df: pd.DataFrame, alarm: np.ndarray, n_boot: int = N_BOOT,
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
    r = fa[idx].sum(1) / hr[idx].sum(1)
    return {"fa": int(fa.sum()), "hours": float(hr.sum()), "fa_per_hour": float(fa.sum() / hr.sum()),
            "boot_low": float(np.quantile(r, .025)), "boot_high": float(np.quantile(r, .975))}


def _paired(diff: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    d = np.asarray(diff, float); n = len(d)
    idx = rng.integers(0, n, size=(n_boot, n))
    b = d[idx].mean(1)
    return {"n_clients": int(n), "mean": float(d.mean()), "median": float(np.median(d)),
            "boot_low": float(np.quantile(b, .025)), "boot_high": float(np.quantile(b, .975)),
            "n_pos": int((d > 0).sum()), "n_zero": int((d == 0).sum()), "n_neg": int((d < 0).sum())}


def run() -> dict[str, Any]:
    cal = pd.read_csv(EVAL / "cal_all_features.csv")
    val = pd.read_csv(EVAL / "val11_features.csv")
    atk = pd.read_csv(EVAL / "attack_val12_features.csv")
    th = json.loads((EVAL / "thresholds_frozen.json").read_text(encoding="utf-8"))
    tau_hsd = float(th["tau_comb"])
    scales = _scales(cal)
    for d in (cal, val, atk):
        d["alt4"] = _alt_z4(d, scales)
        d["rule"] = d["foreign_namespace_share"].fillna(0.0) > 0
        d["hsd"] = (d["u_comb"].to_numpy(float) >= tau_hsd) | d["rule"].to_numpy()
    common = lambda d: d[d["window_index"] >= FIRST_VALID].reset_index(drop=True)
    cc, vc, ac = common(cal), common(val), common(atk)
    h_cal, h_val = exposure_hours(cc), exposure_hours(vc)
    hsd_fa = int(cc["hsd"].sum())
    hsd_rate = hsd_fa / h_cal
    ok = np.isfinite(cc["alt4"].to_numpy(float))
    tau_alt = float(threshold_at_fa_per_hour(cc["alt4"].to_numpy(float)[ok], h_cal, hsd_rate))
    for d in (cc, vc, ac):
        d["alt_alarm"] = (d["alt4"].to_numpy(float) >= tau_alt) | d["rule"].to_numpy()

    out: dict[str, Any] = {
        "note": "Diagnostico con datos quemados; no confirma ni afirma superioridad. MQTT-HSD y su tau no se modificaron.",
        "common_subset": {"baseline_windows": BASEW, "roll_windows": ROLL,
                          "first_valid_window_index": FIRST_VALID,
                          "rows_cal": int(len(cc)), "rows_val": int(len(vc)),
                          "rows_atk": int(len(ac)),
                          "hours_cal": float(h_cal), "hours_val": float(h_val)},
        "method_AltZ4": {
            "smoothing_per_signal": {"payload_topic_eta2": "roll_mean_4 (MA4 ya aplicada)",
                                     "publish_rate": "|z| y media movil 4",
                                     "payload_len_mean": "|z| y media movil 4",
                                     "topic_repeat_run_mean_frac": "sin media movil (igual que HSD)"},
            "signals": list(SIG),
            "baseline": "mediana primeras 20 ventanas por cliente",
            "scales_cal10i_l": scales,
            "threshold": tau_alt,
            "threshold_procedure": "threshold_at_fa_per_hour solo en cal10i-l igualando la FA/h realizada de HSD en el subconjunto comun",
        },
        "calibration_equal_fa": {"hours": float(h_cal),
                                  "HSD": {"fa": hsd_fa, "fa_per_hour": hsd_rate},
                                  "AltZ4": {"fa": int(cc["alt_alarm"].sum()),
                                            "fa_per_hour": float(cc["alt_alarm"].sum() / h_cal)}},
        "val11_fa": {"HSD": _boot_fa(vc, vc["hsd"].to_numpy(bool)),
                     "AltZ4": _boot_fa(vc, vc["alt_alarm"].to_numpy(bool))},
    }
    post = (ac["role"] == "attack") & ac["post_change"]
    excl = post & (ac["ladder_variant"] != "L2-0")
    for m, col in (("HSD", "hsd"), ("AltZ4", "alt_alarm")):
        alarm = ac[col].to_numpy(bool)
        per = ac.loc[excl].assign(a=alarm[excl]).groupby("client_id")["a"].max()
        det, n = int(per.sum()), int(len(per))
        lo, hi = wilson_ci(det, n)
        l2 = ac.loc[post & (ac["ladder_variant"] == "L2-0")].assign(a=alarm[post & (ac["ladder_variant"] == "L2-0")])
        out.setdefault("attack_val12", {})[m] = {
            "window_recall_excl_L2_0": float(alarm[excl].mean()),
            "client_recall_excl_L2_0": {"detected": det, "clients": n, "recall": det / n,
                                        "wilson_low": lo, "wilson_high": hi},
            "by_variant_client": {v: {"detected": int(g["a"].sum()), "clients": int(len(g))}
                                  for v, g in (ac.loc[excl, ["client_id", "ladder_variant"]]
                                               .assign(a=alarm[excl])
                                               .groupby(["ladder_variant", "client_id"])["a"]
                                               .max().reset_index()
                                               .groupby("ladder_variant"))},
            "L2_0_control": {"windows": int(len(l2)), "detected_windows": int(l2["a"].sum()),
                             "detected_clients": int(l2.groupby("client_id")["a"].max().sum()),
                             "clients": int(l2["client_id"].nunique())},
        }
    # paired per-client window fraction
    rows = []
    for c, g in ac.loc[excl].groupby("client_id"):
        rows.append({"cid": c, "var": g["ladder_variant"].iloc[0],
                     "h": float(ac.loc[g.index, "hsd"].mean()),
                     "a": float(ac.loc[g.index, "alt_alarm"].mean())})
    fr = pd.DataFrame(rows)
    fr["d"] = fr["h"] - fr["a"]
    out["paired_window_fraction_excl_L2_0"] = {
        "mean_HSD": float(fr["h"].mean()), "mean_AltZ4": float(fr["a"].mean()),
        "paired_diff_HSD_minus_AltZ4": _paired(fr["d"].to_numpy()),
        "by_variant": {v: {"n_clients": int(len(g)), "mean_HSD": float(g["h"].mean()),
                           "mean_AltZ4": float(g["a"].mean()),
                           "paired_diff_mean": float(g["d"].mean())}
                       for v, g in fr.groupby("var")}}
    # delay per client detected by both
    def dl(d: pd.DataFrame, col: str) -> pd.DataFrame:
        rows = []
        for c, g in d.loc[(d["role"] == "attack") & d["post_change"]].groupby("client_id"):
            a = g[g[col]]
            if len(a) == 0:
                rows.append({"cid": c, "w": np.nan, "s": np.nan})
            else:
                f = a.iloc[0]
                rows.append({"cid": c, "w": float(f["window_index"] - g.iloc[0]["window_index"]),
                             "s": float((f["window_end_ms"] - g.iloc[0]["window_start_ms"]) / 1000.0)})
        return pd.DataFrame(rows).set_index("cid")
    dsub = ac.loc[ac["ladder_variant"] != "L2-0"]
    dh = dl(dsub, "hsd"); da = dl(dsub, "alt_alarm")
    both = pd.DataFrame({"hw": dh["w"], "aw": da["w"], "hs": dh["s"], "as": da["s"]}).dropna()
    out["paired_detection_delay_excl_L2_0"] = {
        "clients_detected_by_both": int(len(both)),
        "HSD_delay_windows_median": float(both["hw"].median()),
        "AltZ4_delay_windows_median": float(both["aw"].median()),
        "HSD_delay_seconds_median": float(both["hs"].median()),
        "AltZ4_delay_seconds_median": float(both["as"].median()),
        "paired_diff_windows_HSD_minus_AltZ4": _paired((both["hw"] - both["aw"]).to_numpy()),
        "paired_diff_seconds_HSD_minus_AltZ4": _paired((both["hs"] - both["as"]).to_numpy()),
        "clients_HSD_faster_windows": int((both["hw"] < both["aw"]).sum()),
        "clients_equal_windows": int((both["hw"] == both["aw"]).sum()),
        "clients_HSD_slower_windows": int((both["hw"] > both["aw"]).sum()),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pair_z4.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float),
                                      encoding="utf-8")
    return out


if __name__ == "__main__":
    run()
    print("[v41-pair-z4] escrito en", OUT)
