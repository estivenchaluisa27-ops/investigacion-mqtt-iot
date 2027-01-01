"""Prueba corta Enmienda 44: extraccion de features por bloque a cache CSV.

Reutiliza `build_frame` de fase1_v37_eval (paridad base 0.0 contra
windows_stride50.csv) y guarda solo las columnas necesarias para las 9
senales del AE por cliente y para la evaluacion. Datos quemados; no captura.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from .fase1_v37_eval import build_frame

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "fase1_v44_ae"
FEAT = OUT / "features"
EVAL41 = ROOT / "out" / "fase1_v41_eval"

BLOCKS: dict[str, tuple[str, str, bool]] = {
    # block: (capture dir, prefix capture, is_attack)
    "conf42_ben_a": ("fase1_v42_capture", "conf42_ben_a", False),
    "conf42_ben_b": ("fase1_v42_capture", "conf42_ben_b", False),
    "conf42_ben_c": ("fase1_v42_capture", "conf42_ben_c", False),
    "conf42_ben_d": ("fase1_v42_capture", "conf42_ben_d", False),
    "val9": ("fase1_v39_capture", "val9", False),
    "val10": ("fase1_v40_capture", "val10", False),
    "val11": ("fase1_v41_capture", "val11", False),
    "attack_val8": ("fase1_v37_capture", "attack_val8", True),
    "attack_val9": ("fase1_v38_capture", "attack_val9", True),
    "attack_val10": ("fase1_v39_capture", "attack_val10", True),
    "attack_val11": ("fase1_v40_capture", "attack_val11", True),
    "attack_val12": ("fase1_v41_capture", "attack_val12", True),
    "conf42_attack": ("fase1_v42_capture", "conf42_attack", True),
}

# Reutiliza features ya extraidas por la evaluacion v41 (mismo build_frame).
REUSE: dict[str, Path] = {
    "val11": EVAL41 / "val11_features.csv",
    "attack_val12": EVAL41 / "attack_val12_features.csv",
}

NEEDED = [
    "client_id", "label", "role", "ladder_variant",
    "window_start_ms", "window_end_ms", "window_index",
    "post_change", "pre_change", "foreign_namespace_share",
    "publish_rate", "subscribe_rate", "inter_arrival_mean_ms",
    "distinct_topics", "topic_entropy", "qos_mean", "retain_ratio",
    "payload_len_mean", "payload_topic_eta2", "topic_repeat_run_mean_frac",
]


def extract_all(blocks: list[str] | None = None) -> dict:
    FEAT.mkdir(parents=True, exist_ok=True)
    done: dict[str, str] = {}
    for blk in (blocks or list(BLOCKS)):
        out_csv = FEAT / f"{blk}.csv"
        if out_csv.exists():
            done[blk] = "existente"
            continue
        if blk in REUSE and Path(REUSE[blk]).exists():
            d = pd.read_csv(REUSE[blk], usecols=NEEDED)
            d.to_csv(out_csv, index=False)
            done[blk] = "reusado_v41"
            continue
        cap_dir, sub, is_attack = BLOCKS[blk]
        root = ROOT / "out" / cap_dir / sub
        d, par = build_frame(root, is_attack)
        if par > 1e-9:
            raise RuntimeError(f"{blk}: paridad base {par}")
        d[NEEDED].to_csv(out_csv, index=False)
        done[blk] = f"extraido(parity={par})"
        print(f"[ok] {blk}: rows={len(d)} clients={d['client_id'].nunique()} {done[blk]}",
              flush=True)
    # verificacion de clientes disjuntos entre bloques
    clients: dict[str, set[str]] = {}
    for blk in BLOCKS:
        p = FEAT / f"{blk}.csv"
        if p.exists():
            clients[blk] = set(pd.read_csv(p, usecols=["client_id"])["client_id"].astype(str))
    overlaps = {}
    names = sorted(clients)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter = clients[a] & clients[b]
            if inter:
                overlaps[f"{a}|{b}"] = len(inter)
    res = {"blocks": done, "overlaps": overlaps,
           "clients": {k: len(v) for k, v in clients.items()}}
    (OUT / "features_manifest.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res


if __name__ == "__main__":
    want = sys.argv[1:] or None
    print(json.dumps(extract_all(want), indent=2, ensure_ascii=False))
