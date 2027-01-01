"""Fase 1 v4.0 - captura E6: alarma unica con deriva por ventana (Enmienda 40).

Bloques nuevos, prefijo y semilla propios, 64 clientes x 4800 publishes:

- `cal10g` (prefijo `zn`, semilla 20270115): 64 benignos near dificiles.
- `cal10h` (prefijo `zo`, semilla 20270116): 64 benignos near dificiles.
  Pool de calibracion = cal10g+cal10h (~19 h brutas).
- `val10` (prefijo `zp`, semilla 20270117): 64 benignos near dificiles,
  ~9.5 h para medir FA/h realizada de la alarma combinada.
- `attack_val11` (prefijo `cb`, semilla 20270118): 16 `L2-cond` + 8 por
  cada otra variante + 12 benignos emparejados + 4 benignos base.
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
DEFAULT_OUT = ROOT / "out" / "fase1_v40_capture"
BLOCK_PREFIX = {"cal10g": "zn", "cal10h": "zo", "val10": "zp", "attack_val11": "cb"}
BLOCK_SEED = {"cal10g": 20270115, "cal10h": 20270116, "val10": 20270117,
              "attack_val11": 20270118}
BLOCKS = ("cal10g", "cal10h", "val10", "attack_val11")
DRIFT_BASELINE_WINDOWS = 12
DRIFT_FEATURES = ("publish_rate", "payload_len_mean")
DRIFT_ROLL = 4


def profiles_for_block(block: str) -> list[dict[str, Any]]:
    if block not in BLOCK_PREFIX:
        raise ValueError(f"bloque desconocido: {block!r}")
    prefix, seed = BLOCK_PREFIX[block], BLOCK_SEED[block]
    if block in ("cal10g", "cal10h", "val10"):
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
    mode = "final_test" if block == "attack_val11" else "benign"
    return _run(profiles, Path(out_root) / block, messages, seed, plans, mode)


def main() -> None:
    ap = argparse.ArgumentParser(description="Captura E6 Enmienda 40")
    ap.add_argument("--block", choices=[*BLOCKS, "all"], default="all")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--messages", type=int, default=MESSAGES_20H)
    args = ap.parse_args()
    blocks = BLOCKS if args.block == "all" else (args.block,)
    summaries = {b: capture_block(b, args.out, args.messages) for b in blocks}
    print(json.dumps(summaries, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
