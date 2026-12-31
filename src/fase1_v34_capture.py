"""Fase 1 v3.4 - captura nueva con benignos dificiles/churn y L2 in-support.

Enmienda 34 (Fase 2, preregistro). Corrige dos limitaciones del banco v2:
1) Los benignos v2 tenian siempre 1-3 topics fijos y `lambda=0` (sin churn),
   por lo que `distinct_topics`/`novel_topic_share` separaban ataques de forma
   trivial. Aqui los benignos usan 3-4 topics (near) o 3-5 (shift) y rotan de
   conjunto de topics a mitad de sesion, sin cambiar cardinalidad ni perfil.
2) El L2 de `attack_val5` cambiaba a 3 topics desde perfiles de 1-2 topics, es
   decir, fuera del soporte benigno. Aqui L2 rota a un conjunto nuevo con la
   MISMA cardinalidad y mismas estadisticas (rate, jitter, payload, QoS,
   retain) del perfil pre, de modo que las 12 features agregadas quedan dentro
   del soporte.

No usa `attack_val4`, `attack_val5` ni `val5_*`. La captura se congela antes
de evaluar; el bloque de ataque usa 32 benignos dificiles, 16 L2 y 16 L1_sub.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from .fase1_real_ood import client_profile
from .fase1_v2_capture import (
    MESSAGES,
    N_CLIENTS,
    SUB_EVERY,
    _run,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "out" / "fase1_v34_capture"
PRE_PUBLISHES = 1200
ATTACK_PREFIX = "av"
NEAR_PREFIX = "yn"
SHIFT_PREFIX = "ys"
BLOCKS = ("val7_near", "val7_shift", "attack_val6")


def _difficult_profile(group: str, index: int, seed: int,
                       prefix: str, final_kind: str = "benign",
                       pre_publishes: int | None = None,
                       post_kind: str | None = None) -> dict:
    """Perfil benigno dificil con 3-4/3-5 topics y churn programado."""
    rng = random.Random(f"{seed}:v34prof:{group}:{index}:{prefix}")
    base = client_profile(group, index, seed)
    cid = f"{prefix}{index:03d}"
    n_topics = rng.choice([3, 4] if group == "near" else [3, 4, 5])
    topics = [f"lab/{cid}/t{k}" for k in range(n_topics)]
    churn_at = rng.randint(900, 1600) if final_kind == "benign" else pre_publishes
    return {
        **base,
        "group": group,
        "client_id": cid,
        "partition": prefix,
        "topics": topics,
        "n_topics": n_topics,
        "final_kind": final_kind,
        "sub_every": SUB_EVERY,
        "benign_subscribe": True,
        "pre_publishes": pre_publishes,
        "post_kind": post_kind,
        "churn_at": churn_at,
        "unauth_target": f"lab/{ATTACK_PREFIX}000/t0",
        "seed": seed,
    }


def _post_profile(prof: dict) -> dict | None:
    """Perfil posterior: churn benigno o compromiso in-support."""
    kind = prof.get("post_kind")
    cid = prof["client_id"]
    if kind == "compromise_L2":
        n = int(prof["n_topics"])
        return {
            **prof,
            "topics": [f"lab/{cid}/c{k}" for k in range(n)],
            "n_topics": n,
        }
    if kind == "compromise_L1_sub":
        rng = random.Random(f"v34post:{cid}:{prof.get('seed', 42)}")
        return {
            **prof,
            "base_ms": rng.uniform(55.0, 85.0),
            "jitter": rng.uniform(0.1, 0.3),
            "pl_mean": rng.uniform(18.0, 32.0),
            "pl_std": rng.uniform(1.0, 6.0),
            "qos_p": 0.5,
            "retain_p": 0.2,
            "pause_every": 0,
            "pause_ms": 0.0,
            "n_topics": 3,
            "topics": [f"lab/{cid}/t{k}" for k in range(3)],
        }
    if prof.get("churn_at") is not None and kind is None:
        n = int(prof["n_topics"])
        return {
            **prof,
            "topics": [f"lab/{cid}/d{k}" for k in range(n)],
            "n_topics": n,
        }
    return None


def build_plan_v34(prof: dict, messages: int = MESSAGES,
                   seed: int = 20270103) -> list[dict]:
    """Plan deterministico con churn benigno o ataque in-support."""
    rng = random.Random(f"{seed}:v34plan:{prof['client_id']}")
    events: list[dict] = []
    post = _post_profile(prof)
    pre = prof.get("pre_publishes")
    churn_at = prof.get("churn_at")
    for i in range(messages):
        if post is not None and churn_at is not None and i >= churn_at:
            cur = post
        else:
            cur = prof
        dt = cur["base_ms"] * rng.uniform(1.0 - cur["jitter"],
                                          1.0 + cur["jitter"])
        if cur.get("pause_every") and i > 0 and i % cur["pause_every"] == 0:
            dt += cur["pause_ms"]
        topic = cur["topics"][rng.randrange(len(cur["topics"]))]
        plen = max(0, int(round(rng.gauss(cur["pl_mean"], cur["pl_std"]))))
        qos = 1 if rng.random() < cur["qos_p"] else 0
        retain = rng.random() < cur["retain_p"]
        is_attack = bool(
            prof.get("post_kind") in ("compromise_L2", "compromise_L1_sub")
            and pre is not None and i >= pre
        )
        events.append({
            "kind": "publish", "topic": topic, "qos": qos,
            "retain": int(retain), "payload_len": plen,
            "delay_ms": max(2.0, dt), "is_attack": is_attack,
        })
        if (prof.get("benign_subscribe") and prof.get("sub_every", SUB_EVERY) > 0
                and i > 0 and i % prof["sub_every"] == 0):
            if is_attack and prof.get("post_kind") == "compromise_L1_sub":
                target = prof.get("unauth_target", f"lab/{ATTACK_PREFIX}000/t0")
                events.append({
                    "kind": "subscribe", "topic": target, "qos": 1,
                    "retain": 0, "payload_len": 0, "delay_ms": 0.0,
                    "is_attack": True,
                })
            else:
                target = cur["topics"][rng.randrange(len(cur["topics"]))]
                events.append({
                    "kind": "subscribe", "topic": target, "qos": 0,
                    "retain": 0, "payload_len": 0, "delay_ms": 0.0,
                    "is_attack": is_attack,
                })
    return events


def profiles_for(block: str, seed: int = 20270103) -> list[dict]:
    if block == "attack_val6":
        out: list[dict] = []
        for i in range(N_CLIENTS):
            if i < 32:
                kind, post = "benign", None
            elif i < 48:
                kind, post = "compromise_L2", "compromise_L2"
            else:
                kind, post = "compromise_L1_sub", "compromise_L1_sub"
            out.append(_difficult_profile(
                "near", i, seed + 100, ATTACK_PREFIX,
                final_kind=kind,
                pre_publishes=PRE_PUBLISHES if post else None,
                post_kind=post,
            ))
        return out
    if block == "val7_near":
        return [_difficult_profile("near", i, seed + 200, NEAR_PREFIX)
                for i in range(N_CLIENTS)]
    if block == "val7_shift":
        return [_difficult_profile("shift", i, seed + 300, SHIFT_PREFIX)
                for i in range(N_CLIENTS)]
    raise ValueError(f"bloque desconocido: {block!r}")


def capture_block(block: str, out_root: Path = DEFAULT_OUT,
                  seed: int = 20270103) -> dict:
    profiles = profiles_for(block, seed)
    plans = {p["client_id"]: build_plan_v34(p, MESSAGES, seed)
             for p in profiles}
    mode = "final_test" if block == "attack_val6" else "benign"
    return _run(profiles, Path(out_root) / block, MESSAGES, seed, plans, mode)


def main() -> None:
    ap = argparse.ArgumentParser(description="Captura Enmienda 34")
    ap.add_argument("--block", choices=[*BLOCKS, "all"], default="attack_val6")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=20270103)
    args = ap.parse_args()
    blocks = BLOCKS if args.block == "all" else (args.block,)
    summaries = {b: capture_block(b, args.out, args.seed) for b in blocks}
    print(json.dumps(summaries, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
