"""Analisis post hoc EXPLORATORIO de falsas alarmas de MQTT-HSD v1.

Usa los 4 bloques benignos nuevos de Enmienda 42/43 y los umbrales congelados
de Enmienda 41 (tau_S = 0.9997430230765277, CDF/escalas de cal10i-l). No
modifica metodos, umbrales ni resultados. Salida: out/fase1_v42_posthoc/.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .fase1_tau_protocol import exposure_hours
from .fase1_v37_eval import build_frame
from .fase1_v41_eval import add_scores

ROOT = Path(__file__).resolve().parents[1]
CAP = ROOT / "out" / "fase1_v42_capture"
OUT = ROOT / "out" / "fase1_v42_posthoc"
EVAL41 = ROOT / "out" / "fase1_v41_eval"
BENIGN = ("conf42_ben_a", "conf42_ben_b", "conf42_ben_c", "conf42_ben_d")


def _classify(d: pd.DataFrame) -> pd.Series:
    """Categoria exclusiva por prioridad: rule > cond+seq+drift combos."""
    out = []
    for r in d.itertuples(index=False):
        layers = []
        if r.alarm_cond: layers.append("cond")
        if r.alarm_seq: layers.append("seq")
        if r.alarm_drift: layers.append("drift")
        if r.alarm_rule: layers.append("rule")
        out.append("+".join(layers) if layers else "none")
    return pd.Series(out, index=d.index)


def run() -> dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    cal_ref = pd.read_csv(EVAL41 / "cal_all_features.csv")
    th41 = json.loads((EVAL41 / "thresholds_frozen.json").read_text(encoding="utf-8"))
    tau = float(th41["tau_comb"])
    frames = []
    pars = {}
    for b in BENIGN:
        d, par = build_frame(CAP / b, False)
        add_scores(cal_ref, d)
        d["block"] = b
        d["alarm_cond"] = pd.to_numeric(d["u_cond"], errors="coerce") >= tau
        d["alarm_seq"] = pd.to_numeric(d["u_seq"], errors="coerce") >= tau
        d["alarm_drift"] = pd.to_numeric(d["u_drift"], errors="coerce") >= tau
        d["alarm_comb"] = pd.to_numeric(d["u_comb"], errors="coerce") >= tau
        d["alarm_rule"] = pd.to_numeric(d["foreign_namespace_share"], errors="coerce").fillna(0.0) > 0
        d["alarm"] = d["alarm_comb"] | d["alarm_rule"]
        # tramo de sesion: cuartiles por posicion relativa dentro de la sesion del cliente
        maxw = d.groupby("client_id")["window_index"].transform("max")
        frac = d["window_index"] / maxw.clip(lower=1)
        d["session_quartile"] = pd.cut(frac, bins=[-1, 0.25, 0.5, 0.75, 2.0],
                                       labels=["Q1", "Q2", "Q3", "Q4"])
        d["warmup"] = d["window_index"] < 20
        d["cause"] = _classify(d)
        frames.append(d)
        pars[b] = float(par)
    ben = pd.concat(frames, ignore_index=True)
    hrs = float(exposure_hours(ben))

    res: dict[str, Any] = {
        "exploratory_posthoc": True,
        "note": ("Analisis post hoc EXPLORATORIO sobre los 4 bloques benignos de Enmienda 42/43; "
                 "no modifica metodos, umbrales ni resultados; no es confirmatorio."),
        "method": "MQTT-HSD v1 con tau_S congelado de Enmienda 41",
        "tau": tau, "hours": hrs, "windows": int(len(ben)),
        "clients": int(ben["client_id"].nunique()),
        "fa_total": int(ben["alarm"].sum()),
        "fa_per_hour": float(ben["alarm"].sum() / hrs),
        "parity": pars,
    }

    # por bloque
    res["by_block"] = {}
    for b, g in ben.groupby("block"):
        h = exposure_hours(g)
        res["by_block"][b] = {
            "hours": float(h), "windows": int(len(g)),
            "fa": int(g["alarm"].sum()), "fa_per_hour": float(g["alarm"].sum() / h),
            "fa_cond": int(g["alarm_cond"].sum()), "fa_seq": int(g["alarm_seq"].sum()),
            "fa_drift": int(g["alarm_drift"].sum()), "fa_comb": int(g["alarm_comb"].sum()),
            "fa_rule": int(g["alarm_rule"].sum()),
            "clients_with_fa": int(g.groupby("client_id")["alarm"].any().sum()),
            "clients": int(g["client_id"].nunique()),
        }

    # por capa (no exclusiva) y causa exclusiva
    res["by_layer_nonexclusive"] = {
        "cond": int(ben["alarm_cond"].sum()),
        "seq": int(ben["alarm_seq"].sum()),
        "drift": int(ben["alarm_drift"].sum()),
        "rule": int(ben["alarm_rule"].sum()),
        "comb": int(ben["alarm_comb"].sum()),
        "total_alarm": int(ben["alarm"].sum()),
        "frac_cond_of_total": float(ben["alarm_cond"].sum() / max(1, ben["alarm"].sum())),
        "frac_seq_of_total": float(ben["alarm_seq"].sum() / max(1, ben["alarm"].sum())),
        "frac_drift_of_total": float(ben["alarm_drift"].sum() / max(1, ben["alarm"].sum())),
        "frac_rule_of_total": float(ben["alarm_rule"].sum() / max(1, ben["alarm"].sum())),
    }
    cause = ben.loc[ben["alarm"], "cause"].value_counts().to_dict()
    res["by_exclusive_cause"] = {str(k): int(v) for k, v in cause.items()}

    # por tramo de sesion (cuartiles)
    res["by_session_quartile"] = {}
    for q, g in ben.groupby("session_quartile", observed=True):
        h = exposure_hours(g)
        res["by_session_quartile"][str(q)] = {
            "hours": float(h), "windows": int(len(g)),
            "fa": int(g["alarm"].sum()), "fa_per_hour": float(g["alarm"].sum() / h),
            "fa_cond": int(g["alarm_cond"].sum()), "fa_seq": int(g["alarm_seq"].sum()),
            "fa_drift": int(g["alarm_drift"].sum()), "fa_rule": int(g["alarm_rule"].sum()),
            "window_index_min": int(g["window_index"].min()),
            "window_index_max": int(g["window_index"].max()),
        }
    # warmup vs scored (window_index <20 vs >=20), solo como referencia
    for name, mask in (("warmup_window_index_lt20", ben["warmup"]),
                       ("scored_window_index_ge20", ~ben["warmup"])):
        g = ben[mask]
        h = exposure_hours(g)
        res[name] = {"windows": int(len(g)), "hours": float(h),
                     "fa": int(g["alarm"].sum()),
                     "fa_per_hour": float(g["alarm"].sum() / h) if h else float("nan"),
                     "fa_cond": int(g["alarm_cond"].sum()),
                     "fa_seq": int(g["alarm_seq"].sum()),
                     "fa_drift": int(g["alarm_drift"].sum()),
                     "fa_rule": int(g["alarm_rule"].sum())}

    # por cliente: concentracion
    pc = ben.groupby("client_id").agg(
        block=("block", "first"), hours=("window_end_ms", "size"),
        fa=("alarm", "sum"), fa_cond=("alarm_cond", "sum"), fa_seq=("alarm_seq", "sum"),
        fa_drift=("alarm_drift", "sum"), fa_rule=("alarm_rule", "sum"))
    pc["hours"] = [exposure_hours(g) for _, g in ben.groupby("client_id")]
    pc["fa_per_hour"] = pc["fa"] / pc["hours"]
    fa_counts = pc["fa"].astype(int)
    res["by_client"] = {
        "clients": int(len(pc)),
        "clients_with_fa": int((fa_counts > 0).sum()),
        "fa_distribution": {str(k): int(v) for k, v in fa_counts.value_counts().sort_index().items()},
        "top_10": pc.sort_values("fa", ascending=False).head(10).reset_index()[
            ["client_id", "block", "hours", "fa", "fa_cond", "fa_seq", "fa_drift", "fa_rule", "fa_per_hour"]
        ].to_dict(orient="records"),
        "share_top10_of_all_fa": float(pc.sort_values("fa", ascending=False).head(10)["fa"].sum() / max(1, fa_counts.sum())),
        "share_top1pct_of_all_fa": float(pc.sort_values("fa", ascending=False).head(max(1, len(pc) // 100))["fa"].sum() / max(1, fa_counts.sum())),
        "max_fa_single_client": int(fa_counts.max()),
    }
    pc.to_csv(OUT / "per_client_fa.csv", index=False)
    res["by_block_x_layer"] = {}
    for b, g in ben.groupby("block"):
        res["by_block_x_layer"][b] = {
            "cond": int(g["alarm_cond"].sum()), "seq": int(g["alarm_seq"].sum()),
            "drift": int(g["alarm_drift"].sum()), "rule": int(g["alarm_rule"].sum()),
            "comb": int(g["alarm_comb"].sum()), "total": int(g["alarm"].sum())}

    (OUT / "summary.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float),
                                      encoding="utf-8")
    return res


if __name__ == "__main__":
    run()
    print("[v42-posthoc] escrito en", OUT)
