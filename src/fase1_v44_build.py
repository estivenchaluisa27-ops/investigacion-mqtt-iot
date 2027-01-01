"""Enmienda 44: construye senales, escalas y scores de HSD/Alt-Z4 por bloque.

Entrada: out/fase1_v44_ae/features/{block}.csv (extraidos con build_frame).
Salida: out/fase1_v44_ae/signals/{block}.csv con las 9 senales del AE,
u_comb de MQTT-HSD congelado (CDF/escalas cal10i-l), alt4 (Alt-Z4 congelado)
y escala global por feature estimada SOLO en conf42_ben_c+d.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .fase1_v41_audit_pair_z4 import _alt_z4
from .fase1_v41_eval import add_scores
from .fase1_tau_protocol import exposure_hours
from .fase1_v44_signals import SIGNAL_NAMES, add_signals, fit_scales, scorable_mask

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "fase1_v44_ae"
FEAT = OUT / "features"
SIG = OUT / "signals"
EVAL41 = ROOT / "out" / "fase1_v41_eval"

BLOCKS = [
    "conf42_ben_a", "conf42_ben_b", "conf42_ben_c", "conf42_ben_d",
    "val9", "val10", "val11",
    "attack_val8", "attack_val9", "attack_val10", "attack_val11",
    "attack_val12", "conf42_attack",
]
CAL_BLOCKS = ("conf42_ben_c", "conf42_ben_d")
TRAIN_BLOCK = "conf42_ben_a"
SELECT_BLOCKS = ("val9", "val10")
BENIGN_EVAL = ("conf42_ben_b", "val11")
ATTACK_EVAL = ("attack_val8", "attack_val9", "attack_val10",
               "attack_val11", "attack_val12", "conf42_attack")

KEEP = [
    "client_id", "label", "role", "ladder_variant",
    "window_start_ms", "window_end_ms", "window_index",
    "post_change", "pre_change", "foreign_namespace_share",
    # 12 features base (para AE antiguo)
    "publish_rate", "subscribe_rate", "inter_arrival_mean_ms",
    "inter_arrival_std_ms", "topic_len_mean", "topic_depth_mean",
    "distinct_topics", "topic_entropy", "qos_mean", "retain_ratio",
    "payload_len_mean", "payload_len_std",
    # senales AE nuevas
    *SIGNAL_NAMES,
    # scores congelados
    "u_cond", "u_seq", "u_drift", "u_comb", "alt4",
]


def load_features(blk: str) -> pd.DataFrame:
    """Features extraidas + 4 features base que no estaban en la lista NEEDED."""
    from .fase1_v44_features import BLOCKS as CAP_BLOCKS
    d = pd.read_csv(FEAT / f"{blk}.csv")
    extra = ["inter_arrival_std_ms", "topic_len_mean", "topic_depth_mean",
             "payload_len_std"]
    cap_dir, sub, _ = CAP_BLOCKS[blk]
    w = pd.read_csv(ROOT / "out" / cap_dir / sub / "windows_stride50.csv",
                    usecols=["client_id", "window_start_ms", "window_end_ms", *extra])
    same = (len(w) == len(d)
            and bool((w["client_id"].astype(str).to_numpy()
                      == d["client_id"].astype(str).to_numpy()).all())
            and bool(np.allclose(w["window_start_ms"].to_numpy(float),
                                 d["window_start_ms"].to_numpy(float))))
    if same:
        for c in extra:
            if c not in d.columns:
                d[c] = w[c].to_numpy()
    else:
        d = d.merge(w, on=["client_id", "window_start_ms", "window_end_ms"],
                    how="left", validate="one_to_one")
    derived = set(SIGNAL_NAMES) | {"u_cond", "u_seq", "u_drift", "u_comb", "alt4"}
    missing = [c for c in KEEP if c not in d.columns and c not in derived]
    if missing:
        raise RuntimeError(f"{blk}: faltan columnas {missing}")
    return d


def main() -> None:
    SIG.mkdir(parents=True, exist_ok=True)
    frames = {b: load_features(b) for b in BLOCKS}
    cal = pd.concat([frames[b] for b in CAL_BLOCKS], ignore_index=True)

    scales = fit_scales(cal)
    print("scales:", json.dumps(scales, indent=2), flush=True)

    cal_ref = pd.read_csv(EVAL41 / "cal_all_features.csv")
    pair = json.loads((ROOT / "out" / "fase1_v41_audit" / "pair_z4.json")
                      .read_text(encoding="utf-8"))
    scales_alt = pair["method_AltZ4"]["scales_cal10i_l"]

    meta: dict = {"scales_cal_conf42_ben_c_d": scales,
                  "scales_altz4_cal10i_l": scales_alt, "blocks": {}}
    for b in BLOCKS:
        d = add_signals(frames[b], scales)
        add_scores(cal_ref, d)
        d["alt4"] = _alt_z4(d, scales_alt)
        d["rule"] = pd.to_numeric(d["foreign_namespace_share"],
                                  errors="coerce").fillna(0.0) > 0
        m = scorable_mask(d)
        meta["blocks"][b] = {
            "rows": int(len(d)), "clients": int(d["client_id"].nunique()),
            "scorable_rows": int(m.sum()),
            "hours_total": float(exposure_hours(d)),
            "hours_scorable": float(exposure_hours(d[m])),
            "prefix4": sorted({c[:4] for c in d["client_id"].astype(str).unique()}),
        }
        out = d.loc[:, KEEP].copy()
        out.to_csv(SIG / f"{b}.csv", index=False)
        print(f"[sig] {b}: rows={len(out)} scorable={int(m.sum())} "
              f"hours_scorable={meta['blocks'][b]['hours_scorable']:.3f}", flush=True)

    (OUT / "signals_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
