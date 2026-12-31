"""Fase 1 v3.5 - E1 generador de la escalera L2 con benignos emparejados.

No lanza capturas por si solo. Define perfiles y planes deterministas para
una futura captura exploratoria (E2), con las siguientes variantes:

- L2-0: mímica exacta de Enmienda 34 (mismos marginales y mismo instante de
  cambio que el benigno emparejado; solo cambia el sufijo t->c vs t->d).
- L2-seq: misma cardinalidad y marginales de topic, pero secuencia posterior
  en bloques (racha media ~8 en vez de i.i.d.).
- L2-cond: mismos marginales globales, pero payload/QoS/retain condicionados
  al topic (eta^2 > 0 en ataque, eta^2 ~ 0 en benigno emparejado).
- L2-drift: desviación gradual de tasa (+30 %) y payload (+6 B) tras el
  cambio, manteniendo cardinalidad y topics.
- L2-takeover: publicacion en el espacio de topics de otro cliente.

Cada variante tiene 8 clientes de ataque y 4 benignos emparejados con el
MISMO instante de cambio (1200 publishes) y la misma cardinalidad de topics.
Ademas hay 4 benignos base con churn aleatorio. Total: 64 clientes.

El objetivo es que E0/E2 midan que variante es observable y con que coste de
falsos positivos, sin usar nombres de topic ni instante de cambio como atajo.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

from .fase1_v2_capture import MESSAGES, N_CLIENTS, _run
from .fase1_v34_capture import _difficult_profile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "out" / "fase1_v35_capture"
LADDER_PREFIX = "ax"
LADDER_BLOCKS = ("attack_val7",)
POST_VARIANTS = ("L2-0", "L2-seq", "L2-cond", "L2-drift", "L2-takeover")
PRE_PUBLISHES = 1200
ATTACK_CLIENTS_PER_VARIANT = 8
MATCHED_BENIGN_PER_VARIANT = 4
BASE_BENIGN_CLIENTS = 4
SEQ_BLOCK_SIZE = 8
DRIFT_RATE_PCT = 0.30
DRIFT_PAYLOAD_PCT = 6.0


def _linspace_centered(n: int) -> list[float]:
    if n <= 1:
        return [0.0] * n
    vals = [(-1.0 + 2.0 * i / (n - 1)) for i in range(n)]
    mean = sum(vals) / n
    return [v - mean for v in vals]


def _std(values: list[float]) -> float:
    if not values:
        return 0.0
    m = sum(values) / len(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / len(values))


def _cond_params(prof: dict[str, Any]) -> dict[str, Any]:
    """Parametros de L2-cond que preservan medias globales."""
    n = int(prof["n_topics"])
    raw = _linspace_centered(n)
    raw_std = _std(raw)
    pl_std = float(prof["pl_std"])
    if raw_std > 1e-9 and pl_std > 0.0:
        # Var(offsets) = 0.25 * pl_std^2; var intra = 0.75 * pl_std^2.
        offsets = [v / raw_std * (0.5 * pl_std) for v in raw]
        within_std = pl_std * math.sqrt(0.75)
    else:
        offsets = [0.0] * n
        within_std = pl_std
    qos_p = float(prof["qos_p"])
    retain_p = float(prof["retain_p"])

    def probs(p: float) -> list[float]:
        if p <= 0.0 or p >= 1.0:
            return [p] * n
        delta = min(0.15, 0.5 * min(p, 1.0 - p))
        return [min(1.0, max(0.0, p + v * delta)) for v in raw]

    return {
        "payload_topic_offsets": offsets,
        "pl_std": within_std,
        "qos_topic_probs": probs(qos_p),
        "retain_topic_probs": probs(retain_p),
    }


def _post_profile_v35(prof: dict[str, Any]) -> dict[str, Any] | None:
    """Perfil posterior de ataque o churn benigno emparejado."""
    kind = prof.get("post_kind")
    cid = str(prof["client_id"])
    n = int(prof["n_topics"])
    if kind is not None and str(kind).startswith("compromise_"):
        variant = str(kind).split("compromise_", 1)[1]
        if variant == "L2-takeover":
            target = str(prof.get("target_client_id") or "ax000")
            if target == cid:
                target = "ax001"
            topics = [f"lab/{target}/t{k}" for k in range(n)]
        else:
            topics = [f"lab/{cid}/c{k}" for k in range(n)]
        post: dict[str, Any] = {**prof, "topics": topics, "n_topics": n,
                                "style": "iid"}
        if variant == "L2-seq":
            post["style"] = "block"
            post["block_size"] = int(prof.get("block_size", SEQ_BLOCK_SIZE))
        elif variant == "L2-cond":
            post.update(_cond_params(prof))
        elif variant == "L2-drift":
            post["rate_drift_pct"] = float(prof.get("rate_drift_pct", DRIFT_RATE_PCT))
            post["payload_drift_pct"] = float(
                prof.get("payload_drift_pct", DRIFT_PAYLOAD_PCT))
        return post
    if prof.get("churn_at") is not None and kind is None:
        d_topics = [f"lab/{cid}/d{k}" for k in range(n)]
        return {**prof, "topics": d_topics, "n_topics": n,
                "style": prof.get("post_style", "iid"),
                "block_size": int(prof.get("block_size", SEQ_BLOCK_SIZE))}
    return None


def build_ladder_plan(prof: dict[str, Any], messages: int = MESSAGES,
                      seed: int = 20270104) -> list[dict[str, Any]]:
    """Plan determinista: benigno emparejado o una variante de la escalera."""
    rng = random.Random(f"{seed}:v35plan:{prof['client_id']}")
    post = _post_profile_v35(prof)
    pre = prof.get("pre_publishes")
    churn_at = prof.get("churn_at")
    is_compromise = str(prof.get("post_kind", "")).startswith("compromise_")
    events: list[dict[str, Any]] = []
    held_idx: int | None = None
    held_remaining = 0
    post_count = 0

    for i in range(messages):
        after = bool(post is not None and churn_at is not None and i >= churn_at)
        cur = post if after else prof
        style = str(cur.get("style", "iid")) if after else "iid"
        n = len(cur["topics"])

        dt = cur["base_ms"] * rng.uniform(1.0 - cur["jitter"],
                                          1.0 + cur["jitter"])
        if cur.get("pause_every") and i > 0 and i % cur["pause_every"] == 0:
            dt += cur["pause_ms"]
        progress = 0.0
        if after and messages > churn_at:
            progress = min(1.0, max(0.0, (i - churn_at) / float(messages - churn_at)))
        if after and cur.get("rate_drift_pct"):
            dt = dt / (1.0 + float(cur["rate_drift_pct"]) * progress)

        if style == "block":
            if held_idx is None or held_remaining <= 0:
                held_idx = rng.randrange(n)
                held_remaining = int(cur.get("block_size", SEQ_BLOCK_SIZE))
            topic_idx = held_idx % n
            held_remaining -= 1
        elif style == "cycle":
            topic_idx = post_count % n
        else:
            topic_idx = rng.randrange(n)
        topic = cur["topics"][topic_idx]

        pl_mean = float(cur["pl_mean"])
        if after and cur.get("payload_topic_offsets"):
            pl_mean += float(cur["payload_topic_offsets"][topic_idx])
        if after and cur.get("payload_drift_pct"):
            pl_mean += float(cur["payload_drift_pct"]) * progress
        plen = max(0, int(round(rng.gauss(pl_mean, float(cur["pl_std"])))))
        qos_p = float(cur["qos_p"])
        retain_p = float(cur["retain_p"])
        if after and cur.get("qos_topic_probs"):
            qos_p = float(cur["qos_topic_probs"][topic_idx])
        if after and cur.get("retain_topic_probs"):
            retain_p = float(cur["retain_topic_probs"][topic_idx])
        qos = 1 if rng.random() < qos_p else 0
        retain = rng.random() < retain_p

        is_attack = bool(is_compromise and pre is not None and i >= pre)
        events.append({
            "kind": "publish", "topic": topic, "qos": qos,
            "retain": int(retain), "payload_len": plen,
            "delay_ms": max(2.0, dt), "is_attack": is_attack,
        })
        if after:
            post_count += 1

        if (prof.get("benign_subscribe") and prof.get("sub_every", 10) > 0
                and i > 0 and i % prof["sub_every"] == 0):
            if is_attack and str(prof.get("post_kind")) == "compromise_L1_sub":
                target = prof.get("unauth_target", "lab/ax000/t0")
                events.append({
                    "kind": "subscribe", "topic": target, "qos": 1,
                    "retain": 0, "payload_len": 0, "delay_ms": 0.0,
                    "is_attack": True,
                })
            else:
                target = cur["topics"][rng.randrange(n)]
                events.append({
                    "kind": "subscribe", "topic": target, "qos": 0,
                    "retain": 0, "payload_len": 0, "delay_ms": 0.0,
                    "is_attack": is_attack,
                })
    return events


def profiles_for_ladder(block: str = "attack_val7",
                        seed: int = 20270104) -> list[dict[str, Any]]:
    """64 perfiles: 40 ataque (8 x 5 variantes) + 20 benignos emparejados + 4 base."""
    if block not in LADDER_BLOCKS:
        raise ValueError(f"bloque desconocido: {block!r}")
    out: list[dict[str, Any]] = []
    idx = 0
    for variant in POST_VARIANTS:
        for _ in range(ATTACK_CLIENTS_PER_VARIANT):
            p = _difficult_profile(
                "near", idx, seed + 500, LADDER_PREFIX,
                final_kind=f"compromise_{variant}",
                pre_publishes=PRE_PUBLISHES,
                post_kind=f"compromise_{variant}",
            )
            p.update({
                "ladder_variant": variant,
                "role": "attack",
                "seq_style": "block" if variant == "L2-seq" else "iid",
                "block_size": SEQ_BLOCK_SIZE if variant == "L2-seq" else 0,
                "rate_drift_pct": DRIFT_RATE_PCT if variant == "L2-drift" else 0.0,
                "payload_drift_pct": DRIFT_PAYLOAD_PCT if variant == "L2-drift" else 0.0,
                "target_client_id": "ax000" if variant == "L2-takeover" else None,
            })
            out.append(p)
            idx += 1
        for _ in range(MATCHED_BENIGN_PER_VARIANT):
            p = _difficult_profile(
                "near", idx, seed + 600, LADDER_PREFIX,
                final_kind="benign", pre_publishes=None, post_kind=None,
            )
            p["churn_at"] = PRE_PUBLISHES
            p.update({
                "ladder_variant": variant,
                "role": "benign_matched",
                "post_style": "iid",
                "block_size": SEQ_BLOCK_SIZE,
            })
            out.append(p)
            idx += 1
    for _ in range(BASE_BENIGN_CLIENTS):
        p = _difficult_profile(
            "near", idx, seed + 700, LADDER_PREFIX,
            final_kind="benign", pre_publishes=None, post_kind=None,
        )
        p.update({"ladder_variant": "benign-base", "role": "benign_base"})
        out.append(p)
        idx += 1
    return out


def ladder_catalog() -> dict[str, Any]:
    return {
        "block": LADDER_BLOCKS[0],
        "variants": list(POST_VARIANTS),
        "clients": N_CLIENTS,
        "attack_per_variant": ATTACK_CLIENTS_PER_VARIANT,
        "matched_benign_per_variant": MATCHED_BENIGN_PER_VARIANT,
        "base_benign": BASE_BENIGN_CLIENTS,
        "pre_publishes": PRE_PUBLISHES,
        "note": ("E1: generador listo. No lanzar captura hasta preregistrar E2 "
                 "y congelar el analisis."),
    }


def capture_block(block: str = "attack_val7",
                  out_root: Path = DEFAULT_OUT,
                  seed: int = 20270104) -> dict[str, Any]:
    """Lanza la captura E2 SOLO cuando el preregistro este autorizado."""
    profiles = profiles_for_ladder(block, seed)
    plans = {p["client_id"]: build_ladder_plan(p, MESSAGES, seed)
             for p in profiles}
    return _run(profiles, Path(out_root) / block, MESSAGES, seed, plans,
                "final_test")


def main() -> None:
    ap = argparse.ArgumentParser(description="E1 escalera L2")
    ap.add_argument("--catalog", action="store_true",
                    help="imprime composicion de la escalera sin capturar")
    ap.add_argument("--block", choices=list(LADDER_BLOCKS), default="attack_val7")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=20270104)
    ap.add_argument("--capture", action="store_true",
                    help="lanza captura E2 (requiere autorizacion)")
    args = ap.parse_args()
    if args.capture:
        print(json.dumps(capture_block(args.block, args.out, args.seed),
                         indent=2, ensure_ascii=False))
    else:
        print(json.dumps(ladder_catalog(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
