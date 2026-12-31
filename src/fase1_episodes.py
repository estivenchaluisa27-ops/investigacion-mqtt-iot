"""Generador de episodios MQTT para E2 (desarrollo) de Fase 1.

Produce sesiones benignas y de ataque con marcas de tiempo realistas y
calcula ventanas W=50 con las 12 features congeladas de `src/features.py`.
Es un simulador de DESARROLLO para validar el harness de evaluacion (placebo,
benigno OOD, umbrales): no sustituye la captura del testbed y nunca debe
reportarse como resultado final de E3/E4.

Uso como modulo:
    from src.fase1_episodes import generate_benign_windows
    windows = generate_benign_windows(["b_00", "b_01"], ...)
"""
from __future__ import annotations

import random
from typing import Iterable

import pandas as pd

from .features import FEATURE_NAMES, compute_features, parse_envelope

WINDOW = 50


def _profile(rng: random.Random, client_id: str, ood: bool) -> dict:
    if not ood:
        base = rng.uniform(70.0, 160.0)
        jitter = rng.uniform(0.05, 0.35)
        n_topics = rng.choice([1, 2, 3])
        pl_mean = rng.uniform(18.0, 32.0)
        pl_std = rng.uniform(1.0, 6.0)
        qos_p = rng.uniform(0.0, 0.35)
        retain_p = 0.0
        pause_every = rng.randint(120, 260)
        pause_ms = rng.uniform(500.0, 2500.0)
    else:
        # Benigno OOD: nuevos clientes/patrones, no extremos de ataque.
        base = rng.uniform(45.0, 220.0)
        jitter = rng.uniform(0.10, 0.50)
        n_topics = rng.choice([3, 4, 5])
        pl_mean = rng.uniform(36.0, 96.0)
        pl_std = rng.uniform(2.0, 12.0)
        qos_p = rng.uniform(0.2, 0.7)
        retain_p = rng.choice([0.0, 0.02, 0.05])
        pause_every = rng.randint(40, 120)
        pause_ms = rng.uniform(800.0, 3500.0)
    topics = [f"lab/{client_id}/t{k}" for k in range(n_topics)]
    return {
        "base_ms": base, "jitter": jitter, "topics": topics,
        "pl_mean": pl_mean, "pl_std": pl_std, "qos_p": qos_p,
        "retain_p": retain_p, "pause_every": pause_every, "pause_ms": pause_ms,
    }


def simulate_benign_session(client_id: str, n_messages: int, seed: int,
                            ood: bool = False, session_idx: int = 0) -> list[dict]:
    rng = random.Random(f"{seed}:benign:{ood}:{client_id}:{session_idx}")
    prof = _profile(rng, client_id, ood)
    ts = 1_700_000_000_000 + rng.randint(0, 10_000_000)
    envelopes: list[dict] = []
    for i in range(n_messages):
        dt = prof["base_ms"] * rng.uniform(1.0 - prof["jitter"], 1.0 + prof["jitter"])
        if prof["pause_every"] and i > 0 and i % prof["pause_every"] == 0:
            dt += prof["pause_ms"]
        ts += max(1.0, dt)
        topic = prof["topics"][rng.randrange(len(prof["topics"]))]
        plen = max(0, int(round(rng.gauss(prof["pl_mean"], prof["pl_std"]))))
        qos = 1 if rng.random() < prof["qos_p"] else 0
        retain = 1 if rng.random() < prof["retain_p"] else 0
        envelopes.append({
            "source_client": client_id,
            "topic": topic,
            "qos": qos,
            "retain": retain,
            "payload_len": plen,
            "ts": int(ts),
            "session_event": "publish",
        })
    return envelopes


def simulate_attack_session(client_id: str, family: str, n_messages: int,
                            seed: int, session_idx: int = 0) -> list[dict]:
    """Ataque de desarrollo dentro de la ACL del cliente (solo esbozo E2)."""
    rng = random.Random(f"{seed}:attack:{family}:{client_id}:{session_idx}")
    ts = 1_700_000_000_000 + rng.randint(0, 10_000_000)
    envelopes: list[dict] = []
    for i in range(n_messages):
        if family == "flood":
            dt = rng.uniform(8.0, 16.0)
            topic = f"lab/{client_id}/cmd"
            plen = 24
            qos, retain = 0, 0
        elif family == "compromised":
            dt = rng.uniform(55.0, 85.0)
            topic = f"lab/{client_id}/c{i % 6}"
            plen = int(rng.uniform(8, 120))
            qos, retain = (1 if i % 2 else 0), (1 if i % 5 == 0 else 0)
        elif family == "mimic_l1":
            dt = rng.uniform(70.0, 150.0)
            topic = f"lab/{client_id}/t0"
            plen = 24
            qos, retain = 0, 0
        else:
            raise ValueError(f"familia desconocida: {family!r}")
        ts += dt
        envelopes.append({
            "source_client": client_id, "topic": topic, "qos": qos,
            "retain": retain, "payload_len": plen, "ts": int(ts),
            "session_event": "publish",
        })
    return envelopes


def events_to_windows(events: list[dict], client_id: str, session_idx: int,
                      label: int, attack_family: str = "",
                      stride: int = WINDOW) -> list[dict]:
    rows: list[dict] = []
    if stride < 1:
        raise ValueError("stride debe ser >= 1")
    for start in range(0, len(events) - WINDOW + 1, stride):
        block = events[start:start + WINDOW]
        vec = compute_features([parse_envelope(e) for e in block])
        row = {
            "client_id": client_id,
            "session": session_idx,
            "window_start_ms": block[0]["ts"],
            "window_end_ms": block[-1]["ts"],
            "label": int(label),
            "attack_family": attack_family,
        }
        row.update(dict(zip(FEATURE_NAMES, vec)))
        rows.append(row)
    return rows


def generate_benign_windows(client_ids: Iterable[str], sessions: int,
                            messages_per_session: int, seed: int,
                            ood: bool = False, stride: int = WINDOW) -> pd.DataFrame:
    rows: list[dict] = []
    for cid in client_ids:
        for s in range(sessions):
            events = simulate_benign_session(cid, messages_per_session, seed, ood, s)
            rows.extend(events_to_windows(events, cid, s, label=0,
                                          attack_family="benign_ood" if ood else "benign",
                                          stride=stride))
    return pd.DataFrame(rows)


def generate_attack_windows(client_ids: Iterable[str], families: list[str],
                            sessions: int, messages_per_session: int, seed: int,
                            stride: int = WINDOW) -> pd.DataFrame:
    rows: list[dict] = []
    for cid in client_ids:
        for family in families:
            for s in range(sessions):
                events = simulate_attack_session(cid, family, messages_per_session, seed, s)
                rows.extend(events_to_windows(events, cid, s, label=1,
                                              attack_family=family, stride=stride))
    return pd.DataFrame(rows)
