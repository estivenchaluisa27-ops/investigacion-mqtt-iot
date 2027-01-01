"""Fase 1 v3.9 - captura E5: alarma combinada unica calibrada a 1 FA/h.

Enmienda 39 (preregistro). Bloques nuevos, prefijo y semilla propios, 64
clientes x 4800 publishes cada uno (~9.5 h benignas por bloque):

- `cal10e` (prefijo `zk`, semilla 20270111): 64 benignos near dificiles.
- `cal10f` (prefijo `zl`, semilla 20270112): 64 benignos near dificiles.
  Pool de calibracion = cal10e+cal10f (~19 h).
- `val9` (prefijo `zm`, semilla 20270113): 64 benignos near dificiles;
  mide FA/h realizada de la alarma combinada con ~9.5 h de exposicion.
- `attack_val10` (prefijo `ca`, semilla 20270114): misma composicion que
  `attack_val9` (16 L2-cond, 8 por cada otra variante, 12 benignos
  emparejados, 4 base).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .fase1_v2_capture import N_CLIENTS, _run
from .fase1_v34_capture import _difficult_profile
from .fase1_v35_ladder import build_ladder_plan
from .fase1_v38_capture import (
    MESSAGES_20H,
    ROLL_WINDOW,
    attack_profiles,
    benign_profiles,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "out" / "fase1_v39_capture"
BLOCK_PREFIX = {"cal10e": "zk", "cal10f": "zl", "val9": "zm", "attack_val10": "ca"}
BLOCK_SEED = {"cal10e": 20270111, "cal10f": 20270112, "val9": 20270113,
              "attack_val10": 20270114}
BLOCKS = ("cal10e", "cal10f", "val9", "attack_val10")


def profiles_for_block(block: str) -> list[dict[str, Any]]:
    if block not in BLOCK_PREFIX:
        raise ValueError(f"bloque desconocido: {block!r}")
    prefix, seed = BLOCK_PREFIX[block], BLOCK_SEED[block]
    if block in ("cal10e", "cal10f", "val9"):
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
    mode = "final_test" if block == "attack_val10" else "benign"
    return _run(profiles, Path(out_root) / block, messages, seed, plans, mode)


def main() -> None:
    ap = argparse.ArgumentParser(description="Captura E5 Enmienda 39")
    ap.add_argument("--block", choices=[*BLOCKS, "all"], default="all")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--messages", type=int, default=MESSAGES_20H)
    args = ap.parse_args()
    blocks = BLOCKS if args.block == "all" else (args.block,)
    summaries = {b: capture_block(b, args.out, args.messages) for b in blocks}
    print(json.dumps(summaries, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
