"""Fase 1 v4.1 - captura E7: alarma unica robusta con deriva (Enmienda 41).

6 bloques nuevos, prefijo y semilla propios, 64 clientes x 4800 publishes:

- `cal10i` (`zq`, 20270119), `cal10j` (`zr`, 20270120), `cal10k` (`zs`,
  20270121), `cal10l` (`zt`, 20270122): 4 bloques benignos near dificiles
  (256 clientes, ~38 h) para calibrar la cola de la deriva entre pools.
- `val11` (`zu`, 20270123): 64 benignos nuevos, ~10 h, mide FA/h realizada.
- `attack_val12` (`cc`, 20270124): 16 `L2-cond` + 8 por cada otra variante
  + 12 benignos emparejados + 4 base.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .fase1_v2_capture import _run
from .fase1_v35_ladder import build_ladder_plan
from .fase1_v38_capture import MESSAGES_20H, attack_profiles, benign_profiles

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "out" / "fase1_v41_capture"
CAL_BLOCKS = ("cal10i", "cal10j", "cal10k", "cal10l")
VAL_BLOCK = "val11"
ATTACK_BLOCK = "attack_val12"
BLOCKS = (*CAL_BLOCKS, VAL_BLOCK, ATTACK_BLOCK)
BLOCK_PREFIX = {"cal10i": "zq", "cal10j": "zr", "cal10k": "zs",
                "cal10l": "zt", "val11": "zu", "attack_val12": "cc"}
BLOCK_SEED = {"cal10i": 20270119, "cal10j": 20270120, "cal10k": 20270121,
              "cal10l": 20270122, "val11": 20270123, "attack_val12": 20270124}
DRIFT_BASELINE_WINDOWS = 20
DRIFT_FEATURES = ("publish_rate", "payload_len_mean")
DRIFT_CLIP = 4.0
DRIFT_ROLL = 4


def profiles_for_block(block: str) -> list[dict[str, Any]]:
    if block not in BLOCK_PREFIX:
        raise ValueError(f"bloque desconocido: {block!r}")
    prefix, seed = BLOCK_PREFIX[block], BLOCK_SEED[block]
    if block == ATTACK_BLOCK:
        return attack_profiles(prefix, seed)
    return benign_profiles(prefix, seed)


def capture_block(block: str, out_root: Path = DEFAULT_OUT,
                  messages: int = MESSAGES_20H) -> dict[str, Any]:
    if block not in BLOCK_PREFIX:
        raise ValueError(f"bloque desconocido: {block!r}")
    seed = BLOCK_SEED[block]
    profiles = profiles_for_block(block)
    plans = {p["client_id"]: build_ladder_plan(p, messages, seed)
             for p in profiles}
    mode = "final_test" if block == ATTACK_BLOCK else "benign"
    return _run(profiles, Path(out_root) / block, messages, seed, plans, mode)


def main() -> None:
    ap = argparse.ArgumentParser(description="Captura E7 Enmienda 41")
    ap.add_argument("--block", choices=[*BLOCKS, "all"], default="all")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--messages", type=int, default=MESSAGES_20H)
    args = ap.parse_args()
    blocks = BLOCKS if args.block == "all" else (args.block,)
    summaries = {b: capture_block(b, args.out, args.messages) for b in blocks}
    print(json.dumps(summaries, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
