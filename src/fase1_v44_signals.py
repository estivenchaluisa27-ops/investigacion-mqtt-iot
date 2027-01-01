"""Enmienda 44: 9 senales por ventana y cliente para el AE de prueba corta.

Senales (todas sobre filas puntuables window_index >= 23):
  s_cond      = roll_mean_4(payload_topic_eta2)
  s_seq       = topic_repeat_run_mean_frac
  s_rate      = MA4(clip4(|publish_rate - base20| / sigma))
  s_payload   = MA4(clip4(|payload_len_mean - base20| / sigma))
  s_interval  = MA4(clip4(|inter_arrival_mean_ms - base20| / sigma))
  s_qos       = MA4(clip4(|qos_mean - base20| / sigma))
  s_retain    = MA4(clip4(|retain_ratio - base20| / sigma))
  s_subscribe = MA4(clip4(|subscribe_rate - base20| / sigma))
  s_topics    = MA4(mean(clip4(|distinct_topics - base20|/sigma),
                         clip4(|topic_entropy - base20|/sigma)))

`base20` = mediana por cliente de las primeras 20 ventanas (indices 0..19).
`sigma` = std combinada (ddof=1) de los residuos x - mediana_cliente(x) de
todas las ventanas de calibracion (misma definicion que HSD/Alt-Z4).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BASEW = 20
ROLL = 4
FIRST_VALID = 23
CLIP = 4.0

DEVIATION_FEATURES = (
    "publish_rate", "payload_len_mean", "inter_arrival_mean_ms",
    "qos_mean", "retain_ratio", "subscribe_rate",
)
TOPIC_FEATURES = ("distinct_topics", "topic_entropy")

SIGNAL_NAMES = (
    "s_cond", "s_seq", "s_rate", "s_payload", "s_interval",
    "s_qos", "s_retain", "s_subscribe", "s_topics",
)


def fit_scales(cal: pd.DataFrame) -> dict[str, float]:
    """Escalas globales por feature: std combinada (ddof=1) de residuos."""
    scales: dict[str, float] = {}
    for f in (*DEVIATION_FEATURES, *TOPIC_FEATURES):
        res = []
        for _, g in cal.groupby("client_id"):
            x = pd.to_numeric(g[f], errors="coerce").to_numpy(float)
            res.append(x - np.nanmedian(x))
        scales[f] = float(np.nanstd(np.concatenate(res), ddof=1))
    return scales


def _roll_mean(x: np.ndarray, k: int = ROLL) -> np.ndarray:
    return np.array(pd.Series(x).rolling(k, min_periods=k).mean().to_numpy(float),
                    dtype=float, copy=True)


def compute_signals(df: pd.DataFrame, scales: dict[str, float]) -> pd.DataFrame:
    """Devuelve copia con las 9 senales; NaN en ventanas < FIRST_VALID."""
    d = df.sort_values(["client_id", "window_index"]).copy()
    out = pd.DataFrame(np.nan, index=d.index, columns=list(SIGNAL_NAMES),
                       dtype=float)
    for cid, g in d.groupby("client_id", sort=False):
        idx = g.index
        n = len(g)
        # cond: MA4 de eta2 (como HSD), solo valida desde FIRST_VALID
        x = pd.to_numeric(g["payload_topic_eta2"], errors="coerce").to_numpy(float)
        s_cond = _roll_mean(x, ROLL)
        # seq: cruda, sin MA (como HSD)
        s_seq = pd.to_numeric(g["topic_repeat_run_mean_frac"],
                              errors="coerce").to_numpy(float).copy()

        def _z(f: str) -> np.ndarray:
            xf = pd.to_numeric(g[f], errors="coerce").to_numpy(float)
            base = np.nanmedian(xf[:BASEW])
            sig = float(scales[f])
            diff = np.abs(xf - base)
            if not np.isfinite(sig) or sig <= 1e-12:
                # feature constante en calibracion (p. ej. retain_ratio=0):
                # igual a la linea base -> 0; distinto -> saturado a CLIP
                z = np.where(np.isfinite(diff), np.where(diff <= 0, 0.0, CLIP), np.nan)
            else:
                z = np.minimum(diff / sig, CLIP)
            z[:BASEW] = np.nan
            return z

        def _ma(z: np.ndarray) -> np.ndarray:
            r = _roll_mean(z, ROLL)
            r[:BASEW] = np.nan
            return r

        s_rate = _ma(_z("publish_rate"))
        s_payload = _ma(_z("payload_len_mean"))
        s_interval = _ma(_z("inter_arrival_mean_ms"))
        s_qos = _ma(_z("qos_mean"))
        s_retain = _ma(_z("retain_ratio"))
        s_subscribe = _ma(_z("subscribe_rate"))
        z_dt, z_ent = _z("distinct_topics"), _z("topic_entropy")
        both = np.isfinite(z_dt) & np.isfinite(z_ent)
        z_topics = np.where(both, 0.5 * (z_dt + z_ent), np.nan)
        s_topics = _ma(z_topics)

        vals = np.vstack([s_cond, s_seq, s_rate, s_payload, s_interval,
                          s_qos, s_retain, s_subscribe, s_topics])
        vals[:, :FIRST_VALID] = np.nan
        out.loc[idx, list(SIGNAL_NAMES)] = vals.T
    return out


def add_signals(df: pd.DataFrame, scales: dict[str, float]) -> pd.DataFrame:
    """Devuelve df con las 9 senales anadidas (copia)."""
    sig = compute_signals(df, scales)
    out = df.copy()
    for c in SIGNAL_NAMES:
        out[c] = sig[c].to_numpy()
    return out


def scorable_mask(df: pd.DataFrame) -> np.ndarray:
    """Filas puntuables: window_index >= 23 y las 9 senales finitas."""
    m = df["window_index"].to_numpy(int) >= FIRST_VALID
    if all(c in df.columns for c in SIGNAL_NAMES):
        vals = df[list(SIGNAL_NAMES)].to_numpy(float)
        m = m & np.isfinite(vals).all(axis=1)
    return m
