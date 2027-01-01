"""Fase 1 v4.2 - evaluacion unica de la campana Enmienda 42/43.

Solo se ejecuta cuando existen los 5 bloques (4 benignos + ataque) y pasan la
verificacion de integridad. Usa MQTT-HSD y Alt-Z4 congelados de Enmienda 42:
- HSD: recalcula u_cond/u_seq/u_drift con CDF y escalas de cal10i-l (referencia
  congelada Enmienda 41), tau_S de thresholds_frozen.json; alarma OR regla.
- Alt-Z4: escalas y tau_AltZ4 congelados de pair_z4.json; alarma OR regla.
Metrica principal: diferencia pareada por cliente en fraccion de ventanas
post-cambio detectadas (excluyendo L2-0), IC95 bootstrap de clientes B=10000.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2

from .fase1_tau_protocol import exposure_hours
from .fase1_v37_eval import build_frame
from .fase1_v41_eval import add_scores
from .fase1_v41_audit import wilson_ci
from .fase1_v41_audit_pair_z4 import _alt_z4

ROOT = Path(__file__).resolve().parents[1]
CAP = ROOT / "out" / "fase1_v42_capture"
OUT = ROOT / "out" / "fase1_v42_eval"
EVAL41 = ROOT / "out" / "fase1_v41_eval"
BENIGN = ("conf42_ben_a", "conf42_ben_b", "conf42_ben_c", "conf42_ben_d")
ATTACK = "conf42_attack"
BLOCKS = (*BENIGN, ATTACK)
B_BOOT = 10000
SEED = 20270101
DETECT = ("L2-seq", "L2-cond", "L2-drift", "L2-takeover")


def poisson_ci(k: int, hours: float) -> tuple[float, float]:
    lo = 0.0 if k == 0 else float(chi2.ppf(0.025, 2 * k) / 2.0 / hours)
    hi = float(chi2.ppf(0.975, 2 * (k + 1)) / 2.0 / hours)
    return lo, hi


def verify_integrity() -> dict[str, Any]:
    out: dict[str, Any] = {}
    ok_all = True
    for b in BLOCKS:
        s_path = CAP / b / "summary.json"
        if not s_path.exists():
            out[b] = {"ok": False, "reason": "summary.json ausente"}
            ok_all = False
            continue
        s = json.loads(s_path.read_text(encoding="utf-8"))
        flags = {
            "capture_ok": bool(s.get("capture_ok")),
            "pub_exact": s.get("expected_publishes") == s.get("captured_publishes"),
            "sub_exact": s.get("expected_subscribes") == s.get("captured_subscribes"),
            "recovery_pub_1": float(s.get("publish_recovery_frac", 0)) == 1.0,
            "recovery_sub_1": float(s.get("subscribe_recovery_frac", 0)) == 1.0,
            "parity_0": float(s.get("feature_parity_max_abs_diff", 1)) == 0.0,
            "no_worker_errors": len(s.get("worker_errors") or []) == 0,
            "no_tap_errors": len(s.get("tap_errors") or []) == 0,
            "no_alignment_mismatches": int(s.get("alignment_mismatches", 1)) == 0,
        }
        # exposure (horas) solo como integridad de exposicion; no es puntaje
        win_path = CAP / b / "windows_stride50.csv"
        hrs = None
        if win_path.exists():
            w = pd.read_csv(win_path, usecols=["window_start_ms", "window_end_ms"])
            hrs = float(exposure_hours(w))
        flags["hours_ge_75" if b in BENIGN else "hours_ge_0"] = (
            bool(hrs is not None and hrs >= 75.0) if b in BENIGN else True)
        blk_ok = all(flags.values())
        out[b] = {"ok": blk_ok, "flags": flags, "hours": hrs,
                  "clients": s.get("clients"), "messages_per_client": s.get("messages_per_client"),
                  "expected_publishes": s.get("expected_publishes"),
                  "captured_publishes": s.get("captured_publishes"),
                  "expected_subscribes": s.get("expected_subscribes"),
                  "captured_subscribes": s.get("captured_subscribes"),
                  "publish_recovery_frac": s.get("publish_recovery_frac"),
                  "subscribe_recovery_frac": s.get("subscribe_recovery_frac"),
                  "feature_parity_max_abs_diff": s.get("feature_parity_max_abs_diff"),
                  "worker_errors": s.get("worker_errors"),
                  "tap_errors": s.get("tap_errors"),
                  "alignment_mismatches": s.get("alignment_mismatches"),
                  "windows_stride50": s.get("windows_stride50")}
        ok_all = ok_all and blk_ok
    return {"all_ok": ok_all, "blocks": out}


def _boot_paired_frac(df: pd.DataFrame, n_boot: int = B_BOOT, seed: int = SEED) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    d = df["diff"].to_numpy(float)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    b = d[idx].mean(1)
    return {"n_clients": int(len(d)), "mean_HSD": float(df["hsd"].mean()),
            "mean_AltZ4": float(df["alt"].mean()), "diff_mean": float(d.mean()),
            "diff_median": float(np.median(d)),
            "ci95_low": float(np.quantile(b, 0.025)),
            "ci95_high": float(np.quantile(b, 0.975)),
            "n_pos": int((d > 0).sum()), "n_zero": int((d == 0).sum()),
            "n_neg": int((d < 0).sum())}


def _boot_paired_fa(df: pd.DataFrame, n_boot: int = B_BOOT, seed: int = SEED) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    fa_h = df["fa_hsd"].to_numpy(float)
    fa_a = df["fa_alt"].to_numpy(float)
    hr = df["hours"].to_numpy(float)
    idx = rng.integers(0, len(df), size=(n_boot, len(df)))
    rates_h = fa_h[idx].sum(1) / hr[idx].sum(1)
    rates_a = fa_a[idx].sum(1) / hr[idx].sum(1)
    diff = rates_h - rates_a
    return {"diff_point": float(fa_h.sum() / hr.sum() - fa_a.sum() / hr.sum()),
            "ci95_low": float(np.quantile(diff, 0.025)),
            "ci95_high": float(np.quantile(diff, 0.975)),
            "boot_HSD_rate": {
                "median": float(np.median(rates_h)),
                "ci95_low": float(np.quantile(rates_h, 0.025)),
                "ci95_high": float(np.quantile(rates_h, 0.975))},
            "boot_AltZ4_rate": {
                "median": float(np.median(rates_a)),
                "ci95_low": float(np.quantile(rates_a, 0.025)),
                "ci95_high": float(np.quantile(rates_a, 0.975))}}


def _delay(ac: pd.DataFrame, col: str) -> pd.DataFrame:
    rows = []
    post = ac[(ac["role"] == "attack") & ac["label"] == 1]
    for cid, g in post.groupby("client_id"):
        g = g.sort_values("window_index")
        first = g.iloc[0]
        al = g[g[col]]
        if len(al) == 0:
            rows.append({"client_id": cid, "variant": g["ladder_variant"].iloc[0],
                         "detected": False, "delay_windows": np.nan, "delay_seconds": np.nan})
        else:
            f = al.iloc[0]
            rows.append({"client_id": cid, "variant": g["ladder_variant"].iloc[0],
                         "detected": True,
                         "delay_windows": float(f["window_index"] - first["window_index"]),
                         "delay_seconds": float((f["window_end_ms"] - first["window_start_ms"]) / 1000.0)})
    return pd.DataFrame(rows).set_index("client_id")


def _paired_delay(dh: pd.Series, da: pd.Series, n_boot: int = B_BOOT,
                  seed: int = SEED) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    both = np.minimum(dh.notna(), da.notna())
    common = pd.DataFrame({"h": dh[both], "a": da[both]}).dropna()
    dw = (common["h"] - common["a"]).to_numpy(float)
    idx = rng.integers(0, len(dw), size=(n_boot, len(dw)))
    b = dw[idx].mean(1)
    return {"clients_detected_by_both": int(len(common)),
            "HSD_delay_windows_median": float(common["h"].median()),
            "AltZ4_delay_windows_median": float(common["a"].median()),
            "paired_diff_windows_mean": float(dw.mean()),
            "ci95_low": float(np.quantile(b, 0.025)),
            "ci95_high": float(np.quantile(b, 0.975)),
            "HSD_faster": int((dw < 0).sum()), "equal": int((dw == 0).sum()),
            "HSD_slower": int((dw > 0).sum())}


def run() -> dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    integ = verify_integrity()
    (OUT / "integrity.json").write_text(json.dumps(integ, indent=2, ensure_ascii=False, default=float),
                                        encoding="utf-8")
    if not integ["all_ok"]:
        raise RuntimeError("integridad fallida; no se evalua")

    frames: dict[str, pd.DataFrame] = {}
    pars: dict[str, float] = {}
    for b in BLOCKS:
        d, par = build_frame(CAP / b, b == ATTACK)
        frames[b] = d
        pars[b] = float(par)
    ben = pd.concat([frames[b] for b in BENIGN], ignore_index=True)
    atk = frames[ATTACK].copy()

    # HSD congelado: CDF/escalas de cal10i-l, tau de Enmienda 41
    cal_ref = pd.read_csv(EVAL41 / "cal_all_features.csv")
    add_scores(cal_ref, ben, atk)
    th41 = json.loads((EVAL41 / "thresholds_frozen.json").read_text(encoding="utf-8"))
    tau_hsd = float(th41["tau_comb"])
    # Alt-Z4 congelado
    pair = json.loads((ROOT / "out" / "fase1_v41_audit" / "pair_z4.json").read_text(encoding="utf-8"))
    scales = pair["method_AltZ4"]["scales_cal10i_l"]
    tau_alt = float(pair["method_AltZ4"]["threshold"])
    for d in (ben, atk):
        d["rule"] = pd.to_numeric(d["foreign_namespace_share"], errors="coerce").fillna(0.0) > 0
        d["alarm_hsd"] = (pd.to_numeric(d["u_comb"], errors="coerce") >= tau_hsd) | d["rule"]
        d["alt_z4"] = _alt_z4(d, scales)
        d["alarm_alt"] = (pd.to_numeric(d["alt_z4"], errors="coerce") >= tau_alt) | d["rule"]

    # ---------- validacion benigna ----------
    hrs = float(exposure_hours(ben))
    cli = []
    for cid, g in ben.groupby("client_id"):
        cli.append({"client_id": cid, "hours": float(exposure_hours(g)),
                    "fa_hsd": int(g["alarm_hsd"].sum()),
                    "fa_alt": int(g["alarm_alt"].sum())})
    cl = pd.DataFrame(cli)
    fa_h = int(cl["fa_hsd"].sum()); fa_a = int(cl["fa_alt"].sum())
    rate_h = fa_h / hrs; rate_a = fa_a / hrs
    ci_h = poisson_ci(fa_h, hrs); ci_a = poisson_ci(fa_a, hrs)
    boot_fa = _boot_paired_fa(cl)
    benign_res = {
        "hours": hrs, "clients": int(ben["client_id"].nunique()),
        "windows": int(len(ben)),
        "HSD": {"fa": fa_h, "fa_per_hour": rate_h, "poisson_ci95": list(ci_h),
                "boot_ci95": [boot_fa["boot_HSD_rate"]["ci95_low"], boot_fa["boot_HSD_rate"]["ci95_high"]],
                "fa_clients": int((cl["fa_hsd"] > 0).sum())},
        "AltZ4": {"fa": fa_a, "fa_per_hour": rate_a, "poisson_ci95": list(ci_a),
                  "boot_ci95": [boot_fa["boot_AltZ4_rate"]["ci95_low"], boot_fa["boot_AltZ4_rate"]["ci95_high"]],
                  "fa_clients": int((cl["fa_alt"] > 0).sum())},
        "delta_fa_per_hour_HSD_minus_AltZ4": boot_fa["diff_point"],
        "delta_fa_ci95_bootstrap_clientes": [boot_fa["ci95_low"], boot_fa["ci95_high"]],
        "margen_aceptable_delta_fa": 0.25,
        "cumple_fa_poisson_cada_uno": bool(ci_h[1] <= 1.0 and ci_a[1] <= 1.0),
        "cumple_margen_delta_fa": bool(boot_fa["ci95_high"] <= 0.25),
    }

    # ---------- ataque ----------
    att = atk[(atk["role"] == "attack") & (atk["ladder_variant"] != "L2-0") & (atk["label"] == 1)].copy()
    rows = []
    for cid, g in att.groupby("client_id"):
        rows.append({"client_id": cid, "variant": g["ladder_variant"].iloc[0],
                     "n": int(len(g)),
                     "hsd": float(g["alarm_hsd"].mean()),
                     "alt": float(g["alarm_alt"].mean())})
    cf = pd.DataFrame(rows)
    cf["diff"] = cf["hsd"] - cf["alt"]
    glob = _boot_paired_frac(cf)
    by_var = {}
    for v in DETECT:
        g = cf[cf["variant"] == v]
        by_var[v] = _boot_paired_frac(g)
    drift = by_var["L2-drift"]
    # client recall
    rec_cli = {}
    for name, col in (("HSD", "alarm_hsd"), ("AltZ4", "alarm_alt")):
        per = att.assign(a=att[col].astype(bool)).groupby("client_id")["a"].max()
        k, n = int(per.sum()), int(len(per))
        lo, hi = wilson_ci(k, n)
        rec_cli[name] = {"detected": k, "clients": n, "recall": k / n,
                         "wilson_low": lo, "wilson_high": hi}
    # L2-0 control
    l2 = atk[(atk["role"] == "attack") & (atk["ladder_variant"] == "L2-0") & (atk["label"] == 1)]
    l2_ctrl = {}
    for name, col in (("HSD", "alarm_hsd"), ("AltZ4", "alarm_alt")):
        l2_ctrl[name] = {"windows": int(len(l2)), "detected_windows": int(l2[col].sum()),
                         "recall": float(l2[col].mean()) if len(l2) else float("nan"),
                         "clients": int(l2["client_id"].nunique()),
                         "detected_clients": int(l2.assign(a=l2[col]).groupby("client_id")["a"].max().sum())}
    # delays excl L2-0
    dh = _delay(atk[atk["ladder_variant"] != "L2-0"], "alarm_hsd")
    da = _delay(atk[atk["ladder_variant"] != "L2-0"], "alarm_alt")
    delay = _paired_delay(dh["delay_windows"], da["delay_windows"]) if len(dh) else {}
    # criteria
    cov_ok = bool(glob["diff_mean"] >= 0.05 and glob["ci95_low"] > 0.0)
    fa_ok = bool(benign_res["cumple_fa_poisson_cada_uno"] and benign_res["cumple_margen_delta_fa"])
    success = bool(cov_ok and fa_ok)
    out = {
        "plan": "fase1_v42_eval", "enmienda": [42, 43],
        "integrity": integ,
        "parity": pars,
        "thresholds": {"tau_S": tau_hsd, "tau_AltZ4": tau_alt},
        "benign_validation": benign_res,
        "attack_primary": {
            "windows_post_excl_L2_0": int(len(att)),
            "clients_post_excl_L2_0": int(att["client_id"].nunique()),
            "window_recall_HSD": float(att["alarm_hsd"].mean()),
            "window_recall_AltZ4": float(att["alarm_alt"].mean()),
            "primary_coverage_paired": glob,
            "drift_secondary_paired": drift,
            "by_variant_paired": by_var,
            "client_recall": rec_cli,
            "L2_0_control": l2_ctrl,
            "detection_delay_excl_L2_0": delay,
        },
        "criteria": {
            "coverage_diff_ge_5pp": bool(glob["diff_mean"] >= 0.05),
            "coverage_ci95_low_gt_0": bool(glob["ci95_low"] > 0.0),
            "fa_poisson_le_1_both": benign_res["cumple_fa_poisson_cada_uno"],
            "fa_delta_margin_le_0.25": benign_res["cumple_margen_delta_fa"],
            "coverage_success": cov_ok,
            "fa_success": fa_ok,
            "success": success,
            "conclusion": ("confirmacion_nueva" if success else
                           "cobertura_sin_superioridad_demostrada; drift queda como hallazgo secundario"),
        },
    }
    (OUT / "summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float),
                                     encoding="utf-8")
    return out


if __name__ == "__main__":
    r = run()
    print(json.dumps(r["criteria"], indent=2, ensure_ascii=False))
