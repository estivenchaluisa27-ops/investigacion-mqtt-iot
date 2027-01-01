"""Fase 1 v3.7 - captura E3 confirmatoria de la escalera L2.

Enmienda 37 (preregistro). Tres bloques nuevos con prefijo y semilla propios:

- `cal10a` (prefijo `zc`, semilla 20270105): 64 benignos near dificiles
  (3-4 topics, churn 900-1600), 4800 publishes cada uno (~10 h de exposicion).
- `cal10b` (prefijo `zd`, semilla 20270106): igual, otra semilla (~10 h mas).
- `attack_val8` (prefijo `ay`, semilla 20270107): 64 clientes = 40 ataque
  (8 por variante de la escalera) + 20 benignos emparejados + 4 base, 4800
  publishes; el ataque empieza en el publish 1200.

Ningun bloque existente se reutiliza para calibrar. La calibracion de umbrales
de 1 FA/h usa solo `cal10a+cal10b` (~20 h). `attack_val8` es confirmatorio.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .fase1_v2_capture import N_CLIENTS, _run
from .fase1_v34_capture import PRE_PUBLISHES, _difficult_profile
from .fase1_v35_ladder import (
    ATTACK_CLIENTS_PER_VARIANT,
    BASE_BENIGN_CLIENTS,
    MATCHED_BENIGN_PER_VARIANT,
    POST_VARIANTS,
    SEQ_BLOCK_SIZE,
    DRIFT_RATE_PCT,
    DRIFT_PAYLOAD_PCT,
    build_ladder_plan,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "out" / "fase1_v37_capture"
MESSAGES_20H = 4800
BLOCK_PREFIX = {"cal10a": "zc", "cal10b": "zd", "attack_val8": "ay"}
BLOCK_SEED = {"cal10a": 20270105, "cal10b": 20270106, "attack_val8": 20270107}
BLOCKS = ("cal10a", "cal10b", "attack_val8")


def benign_profiles(prefix: str, seed: int, n: int = N_CLIENTS) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i in range(n):
        p = _difficult_profile("near", i, seed, prefix, final_kind="benign")
        p.update({"role": "benign_base", "ladder_variant": "benign-base"})
        out.append(p)
    return out


def attack_profiles(prefix: str, seed: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    idx = 0
    for variant in POST_VARIANTS:
        for _ in range(ATTACK_CLIENTS_PER_VARIANT):
            p = _difficult_profile(
                "near", idx, seed + 500, prefix,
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
                "target_client_id": f"{prefix}000" if variant == "L2-takeover" else None,
            })
            out.append(p)
            idx += 1
        for _ in range(MATCHED_BENIGN_PER_VARIANT):
            p = _difficult_profile(
                "near", idx, seed + 600, prefix,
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
            "near", idx, seed + 700, prefix,
            final_kind="benign", pre_publishes=None, post_kind=None,
        )
        p.update({"ladder_variant": "benign-base", "role": "benign_base"})
        out.append(p)
        idx += 1
    return out


def profiles_for_block(block: str) -> list[dict[str, Any]]:
    if block not in BLOCK_PREFIX:
        raise ValueError(f"bloque desconocido: {block!r}")
    prefix = BLOCK_PREFIX[block]
    seed = BLOCK_SEED[block]
    if block.startswith("cal10"):
        return benign_profiles(prefix, seed)
    return attack_profiles(prefix, seed)


def capture_block(block: str, out_root: Path = DEFAULT_OUT,
                  messages: int = MESSAGES_20H) -> dict[str, Any]:
    if block not in BLOCK_PREFIX:
        raise ValueError(f"bloque desconocido: {block!r}")
    seed = BLOCK_SEED[block]
    profiles = profiles_for_block(block)
    plans = {p["client_id"]: build_ladder_plan(p, messages, seed)
             for p in profiles}
    mode = "final_test" if block == "attack_val8" else "benign"
    return _run(profiles, Path(out_root) / block, messages, seed, plans, mode)


def main() -> None:
    ap = argparse.ArgumentParser(description="Captura E3 Enmienda 37")
    ap.add_argument("--block", choices=[*BLOCKS, "all"], default="all")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--messages", type=int, default=MESSAGES_20H)
    args = ap.parse_args()
    blocks = BLOCKS if args.block == "all" else (args.block,)
    summaries = {b: capture_block(b, args.out, args.messages) for b in blocks}
    print(json.dumps(summaries, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
