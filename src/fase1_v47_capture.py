"""Enmienda 47 (Tarea 3): captura nueva `attack_conf47`.

90 atacantes `c47a000`..`c47a089` (7 caracteres) = 3 familias x 3 variantes x 10;
prefijo `c47a`, semilla `20270301`; 16 benignos base `c47b000`..`c47b015`.
Generador benigno conf42 (`_difficult_profile("near", ...)`): topicos
`lab/{cid}/t{k}` (14 B, profundidad 3), suscripciones autorizadas cada 25
publishes (QoS 0), churn benigno t{k}->d{k} (900-1600) solo en los base.
Atacantes sin churn: `churn_at = pre_publishes`; fase benigna 1250-2000
publishes y ~400 en fase de ataque segun la tabla de Enmienda 47.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd

from .fase1_v2_capture import SUB_EVERY, _run
from .fase1_v34_capture import _difficult_profile
from .fase1_v35_ladder import build_ladder_plan

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "out" / "fase1_v47_capture"
BLOCK = "attack_conf47"
PREFIX_ATT = "c47a"
PREFIX_BASE = "c47b"
SEED = 20270301
FAMILIES = ("flood", "compromised", "subscribe")
VARIANTS = ("L0", "L1", "L2")
PER_CELL = 10
N_ATT = len(FAMILIES) * len(VARIANTS) * PER_CELL  # 90
N_BASE = 16
POST_PUBLISHES = 400
BASE_MESSAGES = 2000
LISTEN_PORT = 2784
BACKEND_PORT = 12784


def _pre_count(idx: int) -> int:
    return random.Random(f"{SEED}:v47:pre:{idx}").randint(1250, 2000)


def build_profiles() -> list[dict]:
    out: list[dict] = []
    for idx in range(N_ATT):
        family = FAMILIES[idx // 30]
        variant = VARIANTS[(idx % 30) // 10]
        pre = _pre_count(idx)
        p = _difficult_profile(
            "near", idx, SEED + 500, PREFIX_ATT,
            final_kind=f"compromise_{family}_{variant}",
            pre_publishes=pre,
            post_kind=f"compromise_{family}_{variant}",
        )
        base_id = f"{PREFIX_BASE}{(idx * 7 + 3) % N_BASE:03d}"
        p.update({
            "role": "attack", "family": family, "variant": variant,
            "pre_publishes": int(pre), "post_publishes": POST_PUBLISHES,
            "messages": int(pre + POST_PUBLISHES),
            "foreign_target": f"lab/{base_id}/t0",
            "partition": PREFIX_ATT,
            "v47": True,
        })
        out.append(p)
    for j in range(N_BASE):
        p = _difficult_profile(
            "near", j, SEED + 700, PREFIX_BASE,
            final_kind="benign", pre_publishes=None, post_kind=None,
        )
        p.update({"role": "benign_base", "family": "benign",
                  "variant": "none", "messages": BASE_MESSAGES,
                  "partition": PREFIX_BASE})
        out.append(p)
    return out


def build_attack_plan(prof: dict) -> list[dict]:
    """Plan determinista de un atacante (misma costruccion que la tabla)."""
    cid = prof["client_id"]
    family = prof["family"]
    variant = prof["variant"]
    pre = int(prof["pre_publishes"])
    post = int(prof["post_publishes"])
    n = int(prof["n_topics"])
    own_topics = [f"lab/{cid}/t{k}" for k in range(n)]
    rng = random.Random(f"{SEED}:v47:plan:{cid}")
    events: list[dict] = []

    # constantes post del perfil (tiradas deterministas una vez por cliente)
    post_interval = rng.uniform(12.0, 20.0) if (family == "flood" and variant == "L0") else None
    post_factor = rng.uniform(0.35, 0.50) if (family == "flood" and variant == "L1") else None
    offs = [3.0 * ((-1) ** k) if k < n - (n % 2) else 0.0 for k in range(n)]
    if n % 2 == 1 and n > 0:
        offs[0] = 0.0
    # compensar media 0 exacta en offsets (por si n es impar)
    mean_off = sum(offs) / n
    offs = [o - mean_off for o in offs]
    post_count = 0

    def push_publish(topic, qos, retain, plen, delay, attack):
        events.append({"kind": "publish", "topic": topic, "qos": int(qos),
                       "retain": int(retain), "payload_len": int(plen),
                       "delay_ms": float(delay), "is_attack": bool(attack)})

    def push_subscribe(topic, attack):
        events.append({"kind": "subscribe", "topic": topic, "qos": 0,
                       "retain": 0, "payload_len": 0, "delay_ms": 0.0,
                       "is_attack": bool(attack)})

    for i in range(pre + post):
        after = i >= pre
        if not after:
            base_ms = float(prof["base_ms"])
            jitter = float(prof["jitter"])
            topic = own_topics[rng.randrange(n)]
            pl_mean, pl_std = float(prof["pl_mean"]), float(prof["pl_std"])
            qos_p, retain_p = float(prof["qos_p"]), float(prof["retain_p"])
            is_att = False
        else:
            if family == "flood":
                if variant == "L0":
                    topic = f"lab/{cid}/x0"
                    base_ms = float(post_interval)
                    jitter = float(prof["jitter"])
                    pl_mean, pl_std = 24.0, 2.0
                    qos_p, retain_p = 0.0, 0.0
                    is_att = True
                elif variant == "L1":
                    topic = own_topics[rng.randrange(n)]
                    base_ms = float(prof["base_ms"]) * float(post_factor)
                    jitter = float(prof["jitter"])
                    pl_mean, pl_std = float(prof["pl_mean"]), float(prof["pl_std"])
                    qos_p, retain_p = float(prof["qos_p"]), float(prof["retain_p"])
                    is_att = True
                else:  # L2
                    topic = own_topics[rng.randrange(n)]
                    base_ms = float(prof["base_ms"])
                    jitter = float(prof["jitter"])
                    pl_mean, pl_std = float(prof["pl_mean"]), float(prof["pl_std"])
                    qos_p, retain_p = float(prof["qos_p"]), float(prof["retain_p"])
                    is_att = False
            elif family == "compromised":
                if variant == "L0":
                    topic = f"lab/{cid}/c{rng.randrange(6)}"
                    base_ms = float(prof["base_ms"])
                    jitter = float(prof["jitter"])
                    pl_mean, pl_std = 2.0 * float(prof["pl_mean"]), 2.0 * float(prof["pl_std"])
                    qos_p, retain_p = 0.5, 0.2
                    is_att = True
                elif variant == "L1":
                    topic = own_topics[rng.randrange(n)]
                    base_ms = float(prof["base_ms"])
                    jitter = float(prof["jitter"])
                    pl_mean, pl_std = float(prof["pl_mean"]) + 8.0, float(prof["pl_std"])
                    qos_p, retain_p = 0.5, 0.2
                    is_att = True
                else:  # L2: control nulo por diseno
                    topic_idx = post_count % n
                    topic = own_topics[topic_idx]
                    base_ms = float(prof["base_ms"])
                    jitter = float(prof["jitter"])
                    pl_mean, pl_std = float(prof["pl_mean"]) + offs[topic_idx], float(prof["pl_std"])
                    qos_p, retain_p = float(prof["qos_p"]), float(prof["retain_p"])
                    is_att = True
            else:  # subscribe (publishes benignos propios)
                topic = own_topics[rng.randrange(n)]
                base_ms = float(prof["base_ms"])
                jitter = float(prof["jitter"])
                pl_mean, pl_std = float(prof["pl_mean"]), float(prof["pl_std"])
                qos_p, retain_p = float(prof["qos_p"]), float(prof["retain_p"])
                is_att = False

        dt = base_ms * rng.uniform(1.0 - jitter, 1.0 + jitter)
        plen = max(0, int(round(rng.gauss(pl_mean, pl_std))))
        qos = 1 if rng.random() < qos_p else 0
        retain = 1 if rng.random() < retain_p else 0
        push_publish(topic, qos, 0 if family == "subscribe" else retain, plen, dt, is_att)
        if after:
            post_count += 1

        # suscripciones
        if not after:
            if i > 0 and i % SUB_EVERY == 0:
                push_subscribe(own_topics[rng.randrange(n)], False)
        elif family == "subscribe":
            cadence = {"L0": 8, "L1": 16, "L2": 25}[variant]
            if post_count % cadence == 0:
                push_subscribe(prof["foreign_target"], True)
        else:
            if post_count % SUB_EVERY == 0:
                push_subscribe(own_topics[rng.randrange(n)], False)

        # rafagas de flood L2: cada 50 publishes post, 5 extra a 2 ms, mismo topico
        if after and family == "flood" and variant == "L2" and post_count % 50 == 0:
            for _ in range(5):
                plen2 = max(0, int(round(rng.gauss(prof["pl_mean"], prof["pl_std"]))))
                q2 = 1 if rng.random() < prof["qos_p"] else 0
                push_publish(topic, q2, 0, plen2, 2.0, True)
    return events


def plan_for(prof: dict) -> list[dict]:
    if prof.get("role") == "benign_base":
        return build_ladder_plan(prof, int(prof["messages"]), SEED)
    return build_attack_plan(prof)


def _run_ports(profiles, out, messages, seed, plans, mode, listen, backend):
    import src.fase1_pilot as pilot
    import src.fase1_v2_capture as v2
    pilot.LISTEN_PORT = int(listen)
    pilot.BACKEND_PORT = int(backend)
    v2.LISTEN_PORT = int(listen)
    v2.BACKEND_PORT = int(backend)

    def broker_config(runtime: Path) -> str:
        fwd = lambda p: str(p).replace("\\", "/")
        return (
            f"listener {int(backend)} {pilot.HOST}\n"
            "allow_anonymous false\n"
            f"password_file {fwd(runtime / 'passwd')}\n"
            f"acl_file {fwd(runtime / 'acl')}\n"
            "persistence false\n"
            f"log_dest file {fwd(runtime / 'broker.log')}\n"
            "log_type all\n"
        )

    v2.broker_config_real = broker_config
    return _run(profiles, out, messages, seed, plans, mode)


def capture_block(out_root: Path = DEFAULT_OUT) -> dict:
    profiles = build_profiles()
    plans = {p["client_id"]: plan_for(p) for p in profiles}
    msg = max(int(p["messages"]) for p in profiles)
    out_dir = Path(out_root) / BLOCK
    s = _run_ports(profiles, out_dir, msg, SEED, plans, "final_test",
                   LISTEN_PORT, BACKEND_PORT)
    # anadir metadatos de perfil a windows_stride50 y guardar resumen propio
    meta = {p["client_id"]: p for p in profiles}
    w = pd.read_csv(out_dir / "windows_stride50.csv")
    w["role"] = [meta[c]["role"] for c in w["client_id"].astype(str)]
    w["family"] = [meta[c]["family"] for c in w["client_id"].astype(str)]
    w["variant"] = [meta[c]["variant"] for c in w["client_id"].astype(str)]
    w.to_csv(out_dir / "windows_stride50.csv", index=False)
    extra = {
        "enmienda": 47, "block": BLOCK, "prefix_attack": PREFIX_ATT,
        "prefix_base": PREFIX_BASE, "seed": SEED,
        "n_attackers": N_ATT, "n_base": N_BASE,
        "families": list(FAMILIES), "variants": list(VARIANTS),
        "pre_publishes": {p["client_id"]: p["pre_publishes"]
                          for p in profiles if p["role"] == "attack"},
        "foreign_targets": {p["client_id"]: p["foreign_target"]
                            for p in profiles if p["role"] == "attack"},
        "messages_max": msg,
        "run_summary": s,
    }
    (out_dir / "summary_conf47.json").write_text(
        json.dumps(extra, indent=2, ensure_ascii=False), encoding="utf-8")
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    s = capture_block(args.out)
    print(json.dumps(s, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
