"""Fase 1 v3.5 - E0 auditoria full-tap de attack_val6.

Objetivo: medir separabilidad de L2 contra benigno en attack_val6 usando el
tap crudo, sin reutilizar el contrato de 12 features agregadas como unica
representacion.

El bloque attack_val6 ya fue evaluado en Enmienda 34, por lo que este
analisis es EXPLORATORIO y no confirmatorio. No ajusta umbrales ni afirma
superioridad. Sirve para decidir si L2-0 tiene senal residual explotable o si
solo es detectable por artefactos de nombre/instante.

Features principales:
- 12 features base, calculadas de nuevo para verificar paridad.
- Features extendidas calculadas sobre topics CANONIZADOS por ventana
  (T0, T1, ...): eliminan cualquier atajo por nombre de topic.
- Features de artefacto: sufijo c/d e indice de ventana; se reportan aparte
  como control metodologico, no como modelo.

Controles:
- Ventana completa que contiene el cambio de topic excluida (E0-post).
- Evaluacion global (todos los benignos) y foco post-churn (benigno d*).
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .fase1_pilot import tap_to_envelopes
from .fase1_v2_capture import DEFAULT_OUT as V2_ROOT
from .fase1_v3_data import read_block_windows
from .fase1_v33_hybrid_cusum import (
    fit_mahalanobis_model,
    load_tap_events,
    mahalanobis_scores,
    score_cusum,
)
from .features import FEATURE_NAMES, WINDOW_SIZE, compute_features, parse_envelope

ROOT = Path(__file__).resolve().parents[1]
CAPTURE_ROOT = ROOT / "out" / "fase1_v34_capture"
OUT = ROOT / "out" / "fase1_v35_tap_audit"

EXTENDED_FEATURE_NAMES: tuple[str, ...] = (
    # Cardinalidad, entropia y cola de temas
    "distinct_topics_fraction",       # distinct_topics / n
    "topic_entropy_norm",             # entropia / log2(k)
    "topic_max_share",                # max frecuencia relativa
    "topic_min_share",                # min frecuencia relativa (incluye 0)
    "topic_share_std",                # std de shares sobre topics presentes
    "topic_gini",                     # gini de shares
    # Secuencia de topics
    "topic_transition_rate",          # pares con cambio / (n-1)
    "topic_repeat_run_max_frac",      # racha maxima / n
    "topic_repeat_run_mean_frac",     # duracion media de racha / n
    "topic_repeat_run_std_frac",      # std duracion de racha / n
    "topic_switch_burst_max_frac",    # max switches en 10 eventos / 10
    "topic_transition_unique_frac",   # transiciones distintas / (k*(k-1))
    "topic_transition_entropy_norm",  # entropia de pares / log2(k*k)
    # Estacionariedad dentro de la ventana
    "topic_half_split_l1",            # L1 entre primera y segunda mitad
    "topic_half_split_js",            # JS (bits) entre mitades
    "topic_max_change_split_l1",      # max L1 entre prefijo y sufijo
    # Acoplamiento topic-payload/QoS/retain
    "payload_topic_eta2",             # eta^2 de payload_len por topic
    "payload_topic_mean_span_norm",   # span medias / std global
    "payload_within_topic_std_norm",  # std intra-topic / std global
    "qos_topic_eta2",                 # eta^2 de qos por topic
    "qos_topic_mean_span",            # span medias de qos por topic
    "retain_topic_eta2",              # eta^2 de retain por topic
    "retain_topic_mean_span",         # span medias de retain por topic
    # Tiempo y carga
    "inter_arrival_cv",               # std/mean de intervalos
    "inter_arrival_p95_over_p50",     # p95/p50 de intervalos
    "inter_arrival_mad_over_median",  # MAD/mediana de intervalos
    "inter_arrival_autocorr1",        # autocorrelacion lag-1 de intervalos
    "rate_half_ratio_log",            # log(tasa segunda mitad / primera)
    "payload_interarrival_corr",      # corr(payload_len, intervalo previo)
    "qos_transition_rate",            # cambios de qos / (n-1)
    "retain_transition_rate",         # cambios de retain / (n-1)
)

ARTIFACT_FEATURE_NAMES: tuple[str, ...] = (
    "artifact_topic_suffix_c_share",  # sufijo c* (L2 attack_val6)
    "artifact_topic_suffix_d_share",  # sufijo d* (benign churn)
    "artifact_window_index",          # indice de ventana no solapada del cliente
)

ALL_FEATURE_NAMES: tuple[str, ...] = (
    *FEATURE_NAMES,
    *EXTENDED_FEATURE_NAMES,
    *ARTIFACT_FEATURE_NAMES,
)

assert len(FEATURE_NAMES) == 12
assert len(EXTENDED_FEATURE_NAMES) == 31
assert len(ARTIFACT_FEATURE_NAMES) == 3


def _safe_div(num: float, den: float, default: float = 0.0) -> float:
    return float(num) / float(den) if float(den) != 0.0 else float(default)


def _shares(topics: list[str]) -> dict[str, float]:
    n = len(topics)
    if n == 0:
        return {}
    counts = Counter(topics)
    return {t: c / n for t, c in counts.items()}


def _entropy_from_shares(shares: Iterable[float]) -> float:
    vals = [float(s) for s in shares if float(s) > 0.0]
    if not vals:
        return 0.0
    return -sum(s * math.log2(s) for s in vals)


def _l1_distance(a: dict[str, float], b: dict[str, float]) -> float:
    keys = set(a) | set(b)
    return float(sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in keys))


def _js_divergence(a: dict[str, float], b: dict[str, float]) -> float:
    keys = set(a) | set(b)
    if not keys:
        return 0.0
    m = {k: 0.5 * (a.get(k, 0.0) + b.get(k, 0.0)) for k in keys}
    js = 0.0
    for k in keys:
        pa = a.get(k, 0.0)
        pb = b.get(k, 0.0)
        mk = m[k]
        if pa > 0.0 and mk > 0.0:
            js += 0.5 * pa * math.log2(pa / mk)
        if pb > 0.0 and mk > 0.0:
            js += 0.5 * pb * math.log2(pb / mk)
    return float(js)


def _gini(values: list[float]) -> float:
    vals = sorted(max(0.0, float(v)) for v in values)
    n = len(vals)
    if n == 0 or sum(vals) <= 0.0:
        return 0.0
    cumulative = 0.0
    weighted = 0.0
    for i, v in enumerate(vals, start=1):
        cumulative += v
        weighted += i * v
    return float((2.0 * weighted) / (n * cumulative) - (n + 1.0) / n)


def _eta2(values: np.ndarray, groups: list[str]) -> float:
    n = len(values)
    if n == 0:
        return 0.0
    global_mean = float(np.mean(values))
    total_ss = float(np.sum((values - global_mean) ** 2))
    if total_ss <= 1e-18:
        return 0.0
    group_values: dict[str, list[float]] = defaultdict(list)
    for g, v in zip(groups, values):
        group_values[g].append(float(v))
    within_ss = 0.0
    for vals in group_values.values():
        arr = np.asarray(vals, dtype=float)
        within_ss += float(np.sum((arr - float(np.mean(arr))) ** 2))
    return float(max(0.0, min(1.0, 1.0 - within_ss / total_ss)))


def _topic_mean_span(values: np.ndarray, groups: list[str]) -> float:
    group_values: dict[str, list[float]] = defaultdict(list)
    for g, v in zip(groups, values):
        group_values[g].append(float(v))
    means = [float(np.mean(v)) for v in group_values.values() if v]
    if len(means) < 2:
        return 0.0
    return float(max(means) - min(means))


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or len(b) < 2:
        return 0.0
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa <= 1e-12 or sb <= 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def canonicalize_envelopes(envelopes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Renombra topics a T0, T1, ... EN ORDEN DE PRIMERA APARICION.

    La transformacion es una biyeccion dentro de la ventana: conserva
    cardinalidad, frecuencias, transiciones y acoplamientos, pero elimina
    cualquier informacion de nombre (incluido el sufijo t/c/d).
    """
    mapping: dict[str, str] = {}
    out: list[dict[str, Any]] = []
    for env in envelopes:
        topic = str(env["topic"])
        if topic not in mapping:
            mapping[topic] = f"T{len(mapping)}"
        copy = dict(env)
        copy["topic"] = mapping[topic]
        out.append(copy)
    return out


def extended_features(envelopes: list[dict[str, Any]]) -> dict[str, float]:
    """Calcula las 33 features extendidas; no usa los nombres de topic."""
    pubs = [e for e in envelopes if e.get("session_event", "publish") == "publish"]
    if not pubs:
        pubs = list(envelopes)
    n = len(pubs)
    if n == 0:
        return {name: 0.0 for name in EXTENDED_FEATURE_NAMES}

    topics = [str(e["topic"]) for e in pubs]
    counts = Counter(topics)
    k = len(counts)
    shares_dict = _shares(topics)
    shares = [counts[t] / n for t in counts]
    ent = _entropy_from_shares(shares)
    ent_norm = _safe_div(ent, math.log2(k)) if k > 1 else 0.0

    # Runs de topic consecutivo
    runs: list[int] = []
    cur = 1
    for a, b in zip(topics, topics[1:]):
        if a == b:
            cur += 1
        else:
            runs.append(cur)
            cur = 1
    runs.append(cur)
    run_arr = np.asarray(runs, dtype=float)
    run_max_frac = _safe_div(float(run_arr.max()), n)
    run_mean_frac = _safe_div(float(run_arr.mean()), n)
    run_std_frac = _safe_div(float(run_arr.std()), n)

    # Transiciones
    pairs = list(zip(topics, topics[1:]))
    n_pairs = len(pairs)
    switches = sum(1 for a, b in pairs if a != b)
    transition_rate = _safe_div(switches, n_pairs)
    pair_counts = Counter(pairs)
    transition_unique = _safe_div(len(pair_counts), k * (k - 1)) if k > 1 else 0.0
    trans_ent = _entropy_from_shares(c / n_pairs for c in pair_counts.values()) if n_pairs else 0.0
    trans_ent_norm = _safe_div(trans_ent, math.log2(k * k)) if k > 1 else 0.0

    # Ráfaga de cambios en ventanas de 10 eventos
    burst = 0.0
    if n_pairs >= 10:
        change_flags = [1 if a != b else 0 for a, b in pairs]
        for i in range(0, len(change_flags) - 9):
            burst = max(burst, sum(change_flags[i:i + 10]) / 10.0)
    else:
        burst = transition_rate

    # Estacionariedad
    half = n // 2
    if 0 < half < n:
        a = _shares(topics[:half])
        b = _shares(topics[half:])
        half_l1 = _l1_distance(a, b)
        half_js = _js_divergence(a, b)
    else:
        half_l1 = half_js = 0.0
    max_split_l1 = 0.0
    min_side = max(2, n // 5)
    if n >= 2 * min_side:
        for split in range(min_side, n - min_side + 1):
            a = _shares(topics[:split])
            b = _shares(topics[split:])
            max_split_l1 = max(max_split_l1, _l1_distance(a, b))

    # Acoplamiento topic-payload/QoS/retain
    payload = np.asarray([float(e.get("payload_len", 0)) for e in pubs], dtype=float)
    qos = np.asarray([float(e.get("qos", 0)) for e in pubs], dtype=float)
    retain = np.asarray([float(e.get("retain", 0)) for e in pubs], dtype=float)
    payload_std = float(np.std(payload))
    payload_eta2 = _eta2(payload, topics)
    payload_span_norm = _safe_div(_topic_mean_span(payload, topics), payload_std)
    within_std = 0.0
    group_vals: dict[str, list[float]] = defaultdict(list)
    for t, v in zip(topics, payload):
        group_vals[t].append(float(v))
    weighted = 0.0
    for vals in group_vals.values():
        arr = np.asarray(vals, dtype=float)
        weighted += float(len(arr)) * float(np.std(arr))
    within_std = _safe_div(weighted / max(1, n), payload_std)
    qos_eta2 = _eta2(qos, topics)
    qos_span = _topic_mean_span(qos, topics)
    retain_eta2 = _eta2(retain, topics)
    retain_span = _topic_mean_span(retain, topics)

    # Tiempo
    ts = np.asarray([float(e["ts"]) for e in pubs], dtype=float)
    if n >= 2:
        diffs = np.diff(ts)
        ia_mean = float(np.mean(diffs))
        ia_std = float(np.std(diffs))
        ia_cv = _safe_div(ia_std, ia_mean)
        p50 = float(np.percentile(diffs, 50))
        p95 = float(np.percentile(diffs, 95))
        p95_over_p50 = _safe_div(p95, p50) if p50 > 0 else 0.0
        med = float(np.median(diffs))
        mad = float(np.median(np.abs(diffs - med)))
        mad_over_med = _safe_div(mad, med) if med > 0 else 0.0
        autocorr1 = _corr(diffs[:-1], diffs[1:]) if len(diffs) > 2 else 0.0
    else:
        ia_cv = p95_over_p50 = mad_over_med = autocorr1 = 0.0

    if 0 < half < n:
        dur1 = float(ts[half - 1] - ts[0])
        dur2 = float(ts[-1] - ts[half])
        rate1 = _safe_div(half, dur1) if dur1 > 0 else 0.0
        rate2 = _safe_div(n - half, dur2) if dur2 > 0 else 0.0
        if rate1 > 0.0 and rate2 > 0.0:
            rate_half_ratio_log = math.log(rate2 / rate1)
        else:
            rate_half_ratio_log = 0.0
    else:
        rate_half_ratio_log = 0.0

    if n >= 3:
        ia_prev = np.diff(ts)[:-1]
        payload_prev = payload[1:-1]
        payload_corr = _corr(payload_prev, ia_prev)
    else:
        payload_corr = 0.0
    qos_transition_rate = _safe_div(float(np.sum(qos[1:] != qos[:-1])), n - 1) if n > 1 else 0.0
    retain_transition_rate = _safe_div(float(np.sum(retain[1:] != retain[:-1])), n - 1) if n > 1 else 0.0

    return {
        "distinct_topics_fraction": _safe_div(k, n),
        "topic_entropy_norm": ent_norm,
        "topic_max_share": max(shares) if shares else 0.0,
        "topic_min_share": min(shares) if shares else 0.0,
        "topic_share_std": float(np.std(shares)) if shares else 0.0,
        "topic_gini": _gini(shares),
        "topic_transition_rate": transition_rate,
        "topic_repeat_run_max_frac": run_max_frac,
        "topic_repeat_run_mean_frac": run_mean_frac,
        "topic_repeat_run_std_frac": run_std_frac,
        "topic_switch_burst_max_frac": burst,
        "topic_transition_unique_frac": transition_unique,
        "topic_transition_entropy_norm": trans_ent_norm,
        "topic_half_split_l1": half_l1,
        "topic_half_split_js": half_js,
        "topic_max_change_split_l1": max_split_l1,
        "payload_topic_eta2": payload_eta2,
        "payload_topic_mean_span_norm": payload_span_norm,
        "payload_within_topic_std_norm": within_std,
        "qos_topic_eta2": qos_eta2,
        "qos_topic_mean_span": qos_span,
        "retain_topic_eta2": retain_eta2,
        "retain_topic_mean_span": retain_span,
        "inter_arrival_cv": ia_cv,
        "inter_arrival_p95_over_p50": p95_over_p50,
        "inter_arrival_mad_over_median": mad_over_med,
        "inter_arrival_autocorr1": autocorr1,
        "rate_half_ratio_log": rate_half_ratio_log,
        "payload_interarrival_corr": payload_corr,
        "qos_transition_rate": qos_transition_rate,
        "retain_transition_rate": retain_transition_rate,
    }


def artifact_features(envelopes: list[dict[str, Any]], window_index: int = 0) -> dict[str, float]:
    """Features de artefacto para cuantificar atajos por nombre/indice."""
    pubs = [e for e in envelopes if e.get("session_event", "publish") == "publish"]
    if not pubs:
        pubs = list(envelopes)
    n = max(1, len(pubs))
    segs = [str(e["topic"]).rsplit("/", 1)[-1] for e in pubs]
    c_share = sum(1 for s in segs if s.startswith("c")) / n
    d_share = sum(1 for s in segs if s.startswith("d")) / n
    return {
        "artifact_topic_suffix_c_share": float(c_share),
        "artifact_topic_suffix_d_share": float(d_share),
        "artifact_window_index": float(window_index),
    }


def _client_slices(events: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by_client: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for env in tap_to_envelopes(events):
        by_client[str(env["source_client"])].append(env)
    for cid in list(by_client):
        by_client[cid] = sorted(by_client[cid], key=lambda e: float(e["ts"]))
    return by_client


def _first_post_change_ms(client_envs: list[dict[str, Any]]) -> float | None:
    for env in client_envs:
        if env.get("session_event") != "publish":
            continue
        seg = str(env["topic"]).rsplit("/", 1)[-1]
        if seg.startswith("c") or seg.startswith("d"):
            return float(env["ts"])
    return None


def build_audit_frame(attack_root: Path = CAPTURE_ROOT / "attack_val6") -> tuple[pd.DataFrame, float, int]:
    """Reconstruye features por ventana desde el tap y valida paridad."""
    attack_root = Path(attack_root)
    windows = pd.read_csv(attack_root / "windows_stride50.csv")
    events = load_tap_events(attack_root / "tap_events.jsonl")
    by_client = _client_slices(events)

    expected_keys = [
        (str(row.client_id), round(float(row.window_start_ms), 6),
         round(float(row.window_end_ms), 6))
        for row in windows.itertuples(index=False)
    ]
    if len(set(expected_keys)) != len(expected_keys):
        raise ValueError("claves de ventana duplicadas")

    slices: dict[tuple[str, float, float], tuple[list[dict[str, Any]], int]] = {}
    for cid in sorted(by_client):
        envs = by_client[cid]
        w_idx = 0
        for start in range(0, len(envs) - WINDOW_SIZE + 1, WINDOW_SIZE):
            win = envs[start:start + WINDOW_SIZE]
            if len(win) != WINDOW_SIZE:
                continue
            key = (str(cid), round(float(win[0]["ts"]), 6),
                   round(float(win[-1]["ts"]), 6))
            slices[key] = (win, w_idx)
            w_idx += 1

    missing = [k for k in expected_keys if k not in slices]
    extra = [k for k in slices if k not in set(expected_keys)]
    if missing or extra:
        raise ValueError(
            f"desalineacion tap/windows: faltan={len(missing)} extra={len(extra)}; "
            f"ejemplo={missing[:1] or extra[:1]}"
        )

    change_ms = {cid: _first_post_change_ms(envs)
                 for cid, envs in by_client.items()}
    max_parity = 0.0
    rows: list[dict[str, Any]] = []
    for idx, row in enumerate(windows.itertuples(index=False)):
        cid = str(row.client_id)
        key = expected_keys[idx]
        win, w_idx = slices[key]
        base_vec = compute_features([parse_envelope(e) for e in win])
        base_expected = [float(getattr(row, name)) for name in FEATURE_NAMES]
        max_parity = max(max_parity, max(abs(a - b) for a, b in zip(base_vec, base_expected)))

        canon = canonicalize_envelopes(win)
        ext = extended_features(canon)
        art = artifact_features(win, w_idx)
        change = change_ms.get(cid)
        start_ms = float(row.window_start_ms)
        row_dict: dict[str, Any] = {
            "client_id": cid,
            "label": int(getattr(row, "label")),
            "final_kind": str(getattr(row, "final_kind")),
            "window_start_ms": start_ms,
            "window_end_ms": float(row.window_end_ms),
            "window_index": int(w_idx),
            "post_change": bool(change is not None and start_ms >= change),
        }
        row_dict.update(dict(zip(FEATURE_NAMES, base_vec)))
        row_dict.update(ext)
        row_dict.update(art)
        rows.append(row_dict)

    if max_parity > 1e-9:
        raise ValueError(f"paridad base fallida: max_diff={max_parity}")
    return pd.DataFrame(rows), float(max_parity), len(rows)


def _rank_auc(y: np.ndarray, s: np.ndarray) -> float:
    """AUC por Mann-Whitney con manejo de empates (sin sklearn obligatorio)."""
    n1 = int(np.sum(y == 1))
    n0 = int(np.sum(y == 0))
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=float)
    i = 0
    while i < len(s_sorted):
        j = i + 1
        while j < len(s_sorted) and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        ranks[order[i:j]] = avg_rank
        i = j
    rank_sum_1 = float(np.sum(ranks[y == 1]))
    return float((rank_sum_1 - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _pr_auc(y: np.ndarray, s: np.ndarray) -> float:
    n1 = int(np.sum(y == 1))
    if n1 == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    precision = tp / np.maximum(1, tp + fp)
    recall = tp / n1
    # Average precision (paso) con interpolacion de precisión en cada positivos
    return float(np.sum(precision[y_sorted == 1]) / n1)


def _auc_bootstrap(y: np.ndarray, s: np.ndarray, clients: np.ndarray,
                   n_boot: int, seed: int) -> tuple[float, float, float, float]:
    auc = _rank_auc(y, s)
    pr = _pr_auc(y, s)
    if n_boot <= 0 or not math.isfinite(auc):
        return auc, float("nan"), float("nan"), pr
    attack_clients = np.unique(clients[y == 1])
    benign_clients = np.unique(clients[y == 0])
    rng = np.random.default_rng(seed)
    idx_by_client = {c: np.where(clients == c)[0] for c in np.unique(clients)}
    vals = []
    for _ in range(int(n_boot)):
        a_cl = rng.choice(attack_clients, size=len(attack_clients), replace=True)
        b_cl = rng.choice(benign_clients, size=len(benign_clients), replace=True)
        a_idx = np.concatenate([idx_by_client[c] for c in a_cl])
        b_idx = np.concatenate([idx_by_client[c] for c in b_cl])
        sel = np.concatenate([a_idx, b_idx])
        yb = np.concatenate([np.ones(len(a_idx), dtype=int), np.zeros(len(b_idx), dtype=int)])
        boot_auc = _rank_auc(yb, s[sel])
        if math.isfinite(boot_auc):
            vals.append(boot_auc)
    if not vals:
        return auc, float("nan"), float("nan"), pr
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(auc), float(lo), float(hi), float(pr)


def _scores_from_features(df: pd.DataFrame,
                          feature: str) -> np.ndarray:
    s = pd.to_numeric(df[feature], errors="coerce").to_numpy(dtype=float)
    return np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)


def feature_auc_table(df: pd.DataFrame, n_boot: int = 200,
                      seed: int = 42) -> pd.DataFrame:
    """AUC de cada feature: L2 vs benigno y L1_sub vs benigno."""
    kind = df["final_kind"].astype(str).to_numpy()
    label = df["label"].to_numpy()
    masks = {
        "L2": (label == 1) & (kind == "compromise_L2"),
        "L1_sub": (label == 1) & (kind == "compromise_L1_sub"),
        "benign": (label == 0) & (kind == "benign"),
    }
    clients = df["client_id"].astype(str).to_numpy()
    rows: list[dict[str, Any]] = []
    for feat in ALL_FEATURE_NAMES:
        if feat not in df.columns:
            continue
        s = _scores_from_features(df, feat)
        row: dict[str, Any] = {
            "feature": feat,
            "family": ("artifact" if feat in ARTIFACT_FEATURE_NAMES
                       else "base" if feat in FEATURE_NAMES else "extended"),
        }
        for fam in ("L2", "L1_sub"):
            sel = masks[fam] | masks["benign"]
            y = masks[fam][sel].astype(int)
            auc, lo, hi, pr = _auc_bootstrap(y, s[sel], clients[sel],
                                             n_boot=n_boot, seed=seed)
            row[f"auc_{fam}"] = auc
            row[f"auc_{fam}_ci_low"] = lo
            row[f"auc_{fam}_ci_high"] = hi
            row[f"oracle_gap_{fam}"] = (auc - 0.5) if math.isfinite(auc) else float("nan")
            row[f"pr_auc_{fam}"] = pr
            row[f"n_{fam}"] = int(y.sum())
            row[f"n_benign_{fam}"] = int((y == 0).sum())
        rows.append(row)
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("auc_L2", ascending=False).reset_index(drop=True)
    return out


def _multivariate_auc(sub: pd.DataFrame, feature_cols: list[str],
                      seed: int = 42, n_splits: int = 5) -> dict[str, Any]:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    X = sub[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(float)
    y = sub["_y"].to_numpy(int)
    groups = sub["client_id"].astype(str).to_numpy()
    oof = np.zeros(len(sub), dtype=float)
    fold_auc: list[float] = []
    gkf = GroupKFold(n_splits=n_splits)
    for tr, te in gkf.split(X, y, groups):
        model = HistGradientBoostingClassifier(
            max_iter=80, max_depth=3, learning_rate=0.05,
            l2_regularization=1.0, random_state=seed, early_stopping=False)
        model.fit(X[tr], y[tr])
        oof[te] = model.predict_proba(X[te])[:, 1]
        if len(np.unique(y[te])) > 1:
            fold_auc.append(float(roc_auc_score(y[te], oof[te])))
    return {
        "auc_oof": float(roc_auc_score(y, oof)) if len(np.unique(y)) > 1 else float("nan"),
        "fold_auc_mean": float(np.mean(fold_auc)) if fold_auc else float("nan"),
        "fold_auc_min": float(np.min(fold_auc)) if fold_auc else float("nan"),
        "fold_auc_max": float(np.max(fold_auc)) if fold_auc else float("nan"),
        "n_rows": int(len(sub)),
        "n_features": int(len(feature_cols)),
    }


def multivariate_audit(df: pd.DataFrame, seed: int = 42,
                       n_splits: int = 5) -> dict[str, Any]:
    """AUC out-of-fold de HGB por cliente: L2 post vs benigno puro."""
    kind = df["final_kind"].astype(str).to_numpy()
    label = df["label"].to_numpy()
    attack = (label == 1) & (kind == "compromise_L2")
    benign = (label == 0) & (kind == "benign")
    sub = df[attack | benign].copy()
    sub["_y"] = (label[attack | benign] == 1).astype(int)
    feature_sets = {
        "base_12": list(FEATURE_NAMES),
        "extended_31": list(EXTENDED_FEATURE_NAMES),
        "extended_plus_base": list(FEATURE_NAMES) + list(EXTENDED_FEATURE_NAMES),
        "artifact_controls": list(ARTIFACT_FEATURE_NAMES),
    }
    results: dict[str, Any] = {}
    for name, cols in feature_sets.items():
        res = _multivariate_auc(sub, cols, seed=seed, n_splits=n_splits)
        res["feature_set"] = name
        results[name] = res
    return results


def fitted_baseline_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Anade Mahalanobis y CUSUM a partir del modelo benigno v2."""
    train = read_block_windows("train", V2_ROOT)
    model = fit_mahalanobis_model(train)
    work = df.copy()
    work["mahalanobis_12"] = mahalanobis_scores(work, model)
    work["cusum_12"] = score_cusum(work, model)
    return work


def run(out_dir: Path = OUT, attack_root: Path = CAPTURE_ROOT / "attack_val6",
        n_boot: int = 200) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df, parity, n_rows = build_audit_frame(attack_root)
    df = fitted_baseline_scores(df)
    df.to_csv(out_dir / "features_extended.csv", index=False)

    # Foco post-churn: quitar ventana que contiene el cambio (post_change false)
    post = df[df["post_change"]].copy()
    table_l2 = feature_auc_table(df, n_boot=n_boot)
    table_l2_post = feature_auc_table(post, n_boot=n_boot)
    table_l2.to_csv(out_dir / "auc_features_all.csv", index=False)
    table_l2_post.to_csv(out_dir / "auc_features_post.csv", index=False)

    # AUC de baselines 12 features y CUSUM en el mismo bloque
    baseline_features = list(FEATURE_NAMES) + ["mahalanobis_12", "cusum_12"]
    base_rows = []
    kind = df["final_kind"].astype(str).to_numpy()
    label = df["label"].to_numpy()
    masks = {
        "L2": (label == 1) & (kind == "compromise_L2"),
        "L1_sub": (label == 1) & (kind == "compromise_L1_sub"),
        "benign": (label == 0) & (kind == "benign"),
    }
    clients = df["client_id"].astype(str).to_numpy()
    for feat in baseline_features:
        if feat not in df.columns:
            continue
        s = _scores_from_features(df, feat)
        row = {"feature": feat}
        for fam in ("L2", "L1_sub"):
            sel = masks[fam] | masks["benign"]
            y = masks[fam][sel].astype(int)
            auc, lo, hi, pr = _auc_bootstrap(y, s[sel], clients[sel],
                                             n_boot=n_boot, seed=42)
            row[f"auc_{fam}"] = auc
            row[f"auc_{fam}_ci_low"] = lo
            row[f"auc_{fam}_ci_high"] = hi
            row[f"oracle_gap_{fam}"] = (auc - 0.5) if math.isfinite(auc) else float("nan")
            row[f"pr_auc_{fam}"] = pr
        base_rows.append(row)
    base_df = pd.DataFrame(base_rows).sort_values("auc_L2", ascending=False)
    base_df.to_csv(out_dir / "auc_baselines.csv", index=False)
    multivar = multivariate_audit(df, seed=42, n_splits=5)
    (out_dir / "multivariate_auc.json").write_text(
        json.dumps(multivar, indent=2, ensure_ascii=False, default=float),
        encoding="utf-8")

    def _top(table: pd.DataFrame, family: str, k: int = 12) -> list[dict[str, Any]]:
        sub = table[table["family"] == family].head(k)
        return sub[["feature", "auc_L2", "auc_L2_ci_low", "auc_L2_ci_high",
                    "oracle_gap_L2", "pr_auc_L2", "auc_L1_sub"]].to_dict("records")

    summary = {
        "plan": "fase1_v35_tap_audit",
        "scope": ("E0 auditoria full-tap sobre attack_val6 (datos quemados); "
                  "exploratoria, no confirmatoria; sin umbrales nuevos."),
        "input": str(attack_root),
        "rows": int(n_rows),
        "parity_max_abs_diff": float(parity),
        "window_label_counts": {
            "benign_label0": int((df["label"] == 0).sum()),
            "attack_label1": int((df["label"] == 1).sum()),
            "benign_pure_label0": int(((df["label"] == 0)
                                       & (df["final_kind"] == "benign")).sum()),
            "attack_by_kind": {
                str(k): int(v) for k, v in
                df[df["label"] == 1]["final_kind"].value_counts().to_dict().items()
            },
            "rows_by_final_kind": {
                str(k): int(v) for k, v in
                df["final_kind"].value_counts().to_dict().items()
            },
        },
        "post_change_rows": int(len(post)),
        "post_change_counts": {
            "benign_label0": int((post["label"] == 0).sum()),
            "attack_label1": int((post["label"] == 1).sum()),
            "attack_by_kind": {
                str(k): int(v) for k, v in
                post[post["label"] == 1]["final_kind"].value_counts().to_dict().items()
            },
        },
        "n_boot": int(n_boot),
        "feature_counts": {
            "base": len(FEATURE_NAMES),
            "extended": len(EXTENDED_FEATURE_NAMES),
            "artifact": len(ARTIFACT_FEATURE_NAMES),
            "total": len(ALL_FEATURE_NAMES),
        },
        "top_extended_all": _top(table_l2, "extended"),
        "top_extended_post": _top(table_l2_post, "extended"),
        "top_base_all": _top(table_l2, "base"),
        "top_artifact_all": _top(table_l2, "artifact"),
        "baselines_auc_L2": base_df.to_dict("records"),
        "multivariate_auc": multivar,
        "note": ("AUC se calcula L2 vs benigno y L1_sub vs benigno; "
                 "un valor 0.5 indica sin separacion univariada. "
                 "El bootstrap remuestrea clientes, no ventanas."),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float),
        encoding="utf-8")
    print(f"[v35-tap-audit] escrito en {out_dir}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="E0 auditoria full-tap Enmienda 34")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--attack-root", type=Path,
                    default=CAPTURE_ROOT / "attack_val6")
    ap.add_argument("--n-boot", type=int, default=200)
    args = ap.parse_args()
    run(out_dir=args.out_dir, attack_root=args.attack_root,
        n_boot=args.n_boot)


if __name__ == "__main__":
    main()
