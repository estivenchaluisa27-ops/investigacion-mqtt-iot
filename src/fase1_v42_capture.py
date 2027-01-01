"""Fase 1 v4.2 - campana de Enmienda 42 (4 benignos + ataque primario).

Captura 5 bloques nuevos, sin reutilizar datos previos:
  conf42_ben_a..d : 128 clientes benignos nuevos, >=75 h de exposicion cada
                    uno (semillas 20270201-20270204, prefijos b42a-b42d).
  conf42_attack  : 160 clientes nuevos (semilla 20270205, prefijo b42e):
                    96 ataques detectables (24 por variante seq/cond/drift/
                    takeover) + 16 L2-0 + 32 benignos emparejados + 16 base.
Cada bloque corre en un proceso con sus propios puertos (broker/tap) para
poder lanzar los 5 en paralelo; no se modifica ningun detector ni umbral.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

from .fase1_v2_capture import _run
from .fase1_v34_capture import _difficult_profile
from .fase1_v35_ladder import (DRIFT_PAYLOAD_PCT, DRIFT_RATE_PCT, POST_VARIANTS,
                               SEQ_BLOCK_SIZE, build_ladder_plan)
from .fase1_v38_capture import benign_profiles

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "out" / "fase1_v42_capture"
BENIGN_BLOCKS = ("conf42_ben_a", "conf42_ben_b", "conf42_ben_c", "conf42_ben_d")
ATTACK_BLOCK = "conf42_attack"
BLOCKS = (*BENIGN_BLOCKS, ATTACK_BLOCK)
BLOCK_PREFIX = {**{b: p for b, p in zip(BENIGN_BLOCKS, ("b42a", "b42b", "b42c", "b42d"))},
                ATTACK_BLOCK: "b42e"}
BLOCK_SEED = {**{b: s for b, s in zip(BENIGN_BLOCKS,
                                       (20270201, 20270202, 20270203, 20270204))},
              ATTACK_BLOCK: 20270205}
PORTS = {b: (1984 + 100 * i, 11984 + 100 * i) for i, b in enumerate(BLOCKS)}
BENIGN_MESSAGES = 19200       # 128 clientes x ~0.59 h ~= 75.3 h por bloque
ATTACK_MESSAGES = 4800
ATTACK_PER_VARIANT = {"L2-0": 16, "L2-seq": 24, "L2-cond": 24,
                      "L2-drift": 24, "L2-takeover": 24}
MATCHED = 32
BASE = 16


def _run_ports(profiles, out, messages, seed, plans, mode, listen, backend):
    """Ejecuta _run de v2 en puertos aislados (broker/tap propios)."""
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


def attack_profiles_v42(prefix: str, seed: int) -> list[dict[str, Any]]:
    """160 perfiles: 16 base, 32 emparejados, 96 ataques (24/variante), 16 L2-0."""
    rng = random.Random(f"{seed}:v42attack")
    out: list[dict[str, Any]] = []
    idx = 0
    # base benignos (indices 0..15) primero para que exista target de takeover
    for _ in range(BASE):
        p = _difficult_profile("near", idx, seed + 700, prefix,
                               final_kind="benign", pre_publishes=None, post_kind=None)
        p.update({"role": "benign_base", "ladder_variant": "benign-base"})
        out.append(p); idx += 1
    # 32 benignos emparejados (8 por cada variante detectable)
    detect = ("L2-seq", "L2-cond", "L2-drift", "L2-takeover")
    for v in detect:
        for _ in range(8):
            pre = rng.randint(1250, 2000)
            p = _difficult_profile("near", idx, seed + 600, prefix,
                                   final_kind="benign", pre_publishes=None, post_kind=None)
            p["churn_at"] = pre
            p.update({"role": "benign_matched", "ladder_variant": v,
                      "post_style": "iid", "block_size": SEQ_BLOCK_SIZE})
            out.append(p); idx += 1
    # 96 ataques detectables (24 por variante)
    for v in detect:
        for _ in range(24):
            pre = rng.randint(1250, 2000)
            p = _difficult_profile("near", idx, seed + 500, prefix,
                                   final_kind=f"compromise_{v}",
                                   pre_publishes=pre, post_kind=f"compromise_{v}")
            p.update({
                "ladder_variant": v, "role": "attack",
                "seq_style": "block" if v == "L2-seq" else "iid",
                "block_size": SEQ_BLOCK_SIZE if v == "L2-seq" else 0,
                "rate_drift_pct": DRIFT_RATE_PCT if v == "L2-drift" else 0.0,
                "payload_drift_pct": DRIFT_PAYLOAD_PCT if v == "L2-drift" else 0.0,
                "target_client_id": f"{prefix}000" if v == "L2-takeover" else None,
            })
            out.append(p); idx += 1
    # 16 L2-0 control nulo
    for _ in range(16):
        pre = rng.randint(1250, 2000)
        p = _difficult_profile("near", idx, seed + 500, prefix,
                               final_kind="compromise_L2-0",
                               pre_publishes=pre, post_kind="compromise_L2-0")
        p.update({"ladder_variant": "L2-0", "role": "attack",
                  "seq_style": "iid", "block_size": 0,
                  "rate_drift_pct": 0.0, "payload_drift_pct": 0.0,
                  "target_client_id": None})
        out.append(p); idx += 1
    assert len(out) == 160
    return out


def profiles_for_block(block: str):
    if block in BENIGN_BLOCKS:
        return benign_profiles(BLOCK_PREFIX[block], BLOCK_SEED[block], n=128)
    if block == ATTACK_BLOCK:
        return attack_profiles_v42(BLOCK_PREFIX[block], BLOCK_SEED[block])
    raise ValueError(block)


def capture_block(block: str, out_root: Path = DEFAULT_OUT, messages: int | None = None):
    if block not in BLOCKS:
        raise ValueError(block)
    profiles = profiles_for_block(block)
    msg = messages if messages is not None else (ATTACK_MESSAGES if block == ATTACK_BLOCK else BENIGN_MESSAGES)
    seed = BLOCK_SEED[block]
    plans = {p["client_id"]: build_ladder_plan(p, msg, seed) for p in profiles}
    listen, backend = PORTS[block]
    mode = "final_test" if block == ATTACK_BLOCK else "benign"
    return _run_ports(profiles, Path(out_root) / block, msg, seed, plans, mode, listen, backend)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", choices=[*BLOCKS, "all"], default="all")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--messages", type=int, default=None)
    ap.add_argument("--listen", type=int, default=None)
    ap.add_argument("--backend", type=int, default=None)
    args = ap.parse_args()
    if args.block == "all":
        # lanza 5 procesos, cada uno con sus puertos aislados; espera a todos
        procs = []
        logs = []
        Path(args.out).mkdir(parents=True, exist_ok=True)
        for b in BLOCKS:
            listen, backend = PORTS[b]
            log = Path(args.out) / f"{b}_capture.log"
            logs.append((b, log))
            fh = open(log, "w", encoding="utf-8")
            code = (f"from src.fase1_v42_capture import capture_block; "
                    f"import json; print(json.dumps(capture_block({b!r}, out_root={str(args.out)!r}, "
                    f"messages={args.messages!r})))")
            p = subprocess.Popen([sys.executable, "-c", code], stdout=fh, stderr=subprocess.STDOUT)
            procs.append((b, p, fh))
        rc = {}
        for b, p, fh in procs:
            rc[b] = p.wait()
            fh.close()
        print(json.dumps({"returncodes": rc}, indent=2))
    else:
        if args.listen and args.backend:
            listen, backend = args.listen, args.backend
            profiles = profiles_for_block(args.block)
            msg = args.messages if args.messages is not None else (ATTACK_MESSAGES if args.block == ATTACK_BLOCK else BENIGN_MESSAGES)
            plans = {p["client_id"]: build_ladder_plan(p, msg, BLOCK_SEED[args.block]) for p in profiles}
            s = _run_ports(profiles, args.out / args.block, msg, BLOCK_SEED[args.block], plans,
                           "final_test" if args.block == ATTACK_BLOCK else "benign", listen, backend)
        else:
            s = capture_block(args.block, args.out, args.messages)
        print(json.dumps(s, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
