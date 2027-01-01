"""Fase 1 v3.8 - captura E4: detector sostenido de L2-cond y hibrido OR.

Enmienda 38 (preregistro). Bloques nuevos, prefijo y semilla propios:

- `cal10c` (prefijo `zf`, semilla 20270108): 64 benignos near dificiles
  (3-4 topics, churn 900-1600), 4800 publishes (~10 h).
- `cal10d` (prefijo `zg`, semilla 20270109): igual (~10 h). Pool de
  calibracion fresco de 1 FA/h = cal10c+cal10d (~19 h).
- `attack_val9` (prefijo `az`, semilla 20270110): 64 clientes =
  16 `L2-cond` + 8 por cada una de las otras 4 variantes (48 ataque) +
  benignos emparejados (4 para `L2-cond`, 2 por cada otra variante = 12) +
  4 benignos base = 64. Ataque desde el publish 1200.

E4 confirma: (i) el score sostenido `roll_mean_4(payload_topic_eta2)` sobre
las ultimas 4 ventanas consecutivas (~200 publishes), elegido en analisis
exploratorio sobre `attack_val8`; (ii) el hibrido OR de detectores congelados.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .fase1_v2_capture import N_CLIENTS, _run
from .fase1_v34_capture import PRE_PUBLISHES, _difficult_profile
from .fase1_v35_ladder import (
    BASE_BENIGN_CLIENTS,
    DRIFT_PAYLOAD_PCT,
    DRIFT_RATE_PCT,
    POST_VARIANTS,
    SEQ_BLOCK_SIZE,
    build_ladder_plan,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "out" / "fase1_v38_capture"
MESSAGES_20H = 4800
BLOCK_PREFIX = {"cal10c": "zf", "cal10d": "zg", "attack_val9": "az"}
BLOCK_SEED = {"cal10c": 20270108, "cal10d": 20270109, "attack_val9": 20270110}
BLOCKS = ("cal10c", "cal10d", "attack_val9")
ATTACK_PER_VARIANT = {"L2-0": 8, "L2-seq": 8, "L2-cond": 16,
                      "L2-drift": 8, "L2-takeover": 8}
MATCHED_PER_VARIANT = {"L2-0": 2, "L2-seq": 2, "L2-cond": 4,
                       "L2-drift": 2, "L2-takeover": 2}
BASE_BENIGN = 4
ROLL_WINDOW = 4


def benign_profiles(prefix: str, seed: int, n: int = N_CLIENTS) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i in range(n):
        p = _difficult_profile("near", i, seed, prefix, final_kind="benign")
        p.update({"role": "benign_base", "ladder_variant": "benign-base"})
        out.append(p)
    return out


def _attack_profile(variant: str, idx: int, prefix: str, seed: int) -> dict[str, Any]:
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
    return p


def attack_profiles(prefix: str, seed: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    idx = 0
    for variant in POST_VARIANTS:
        for _ in range(ATTACK_PER_VARIANT[variant]):
            out.append(_attack_profile(variant, idx, prefix, seed))
            idx += 1
        for _ in range(MATCHED_PER_VARIANT[variant]):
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
    for _ in range(BASE_BENIGN):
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
    prefix, seed = BLOCK_PREFIX[block], BLOCK_SEED[block]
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
    mode = "final_test" if block == "attack_val9" else "benign"
    return _run(profiles, Path(out_root) / block, messages, seed, plans, mode)


def main() -> None:
    ap = argparse.ArgumentParser(description="Captura E4 Enmienda 38")
    ap.add_argument("--block", choices=[*BLOCKS, "all"], default="all")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--messages", type=int, default=MESSAGES_20H)
    args = ap.parse_args()
    blocks = BLOCKS if args.block == "all" else (args.block,)
    summaries = {b: capture_block(b, args.out, args.messages) for b in blocks}
    print(json.dumps(summaries, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
