"""Datos secuenciales v3: subventanas 5x12 por cliente desde el tap crudo.

Enmienda 20: cada ventana benigna de 50 mensajes se divide en 5 subventanas
consecutivas de 10 y se calculan las mismas 12 features MQTT por subventana.
El tensor resultante es (N, 5, 12) en el orden exacto de
`windows_stride50.csv`. La validacion de paridad exige que las features
agregadas de los 50 mensajes coincidan con las de la tabla de ventanas.

No usa `final_test`, `attack_val3` ni `MQTTset`; solo bloques benignos v2.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .fase1_pilot import tap_to_envelopes
from .fase1_v2_capture import DEFAULT_OUT
from .features import FEATURE_NAMES, WINDOW_SIZE, compute_features, parse_envelope

ROOT = Path(__file__).resolve().parents[1]
SUBWINDOW_SIZE = 10
SUBWINDOWS = WINDOW_SIZE // SUBWINDOW_SIZE
CAL_BLOCKS: dict[str, tuple[str, ...]] = {
    "near": ("cal_near", "holdout_near", "val2_near", "val3_near"),
    "shift": ("cal_shift", "holdout_shift", "val2_shift", "val3_shift"),
}


def read_block_windows(block: str, root: Path = DEFAULT_OUT) -> pd.DataFrame:
    """Lee `windows_stride50.csv` de un bloque benigno v2."""
    path = Path(root) / block / "windows_stride50.csv"
    df = pd.read_csv(path)
    required = {"client_id", "window_start_ms", "window_end_ms", *FEATURE_NAMES}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"{block}: faltan columnas {missing}")
    if "label" in df.columns and int((df["label"] != 0).sum()) > 0:
        raise ValueError(f"{block}: el bloque debe ser benigno (label=0)")
    return df


def _load_tap_events(tap_path: Path) -> list[dict]:
    events: list[dict] = []
    with Path(tap_path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    if not events:
        raise ValueError(f"tap vacio: {tap_path}")
    return events


def build_sequence_matrix(tap_path: Path | str,
                          windows_df: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Construye (N, 5, 12) y devuelve la maxima diferencia agregada vs tabla.

    `windows_df` debe corresponder exactamente a las ventanas no solapadas
    (stride 50) del mismo tap. La maxima diferencia agregada debe ser 0.0
    (tolerancia 1e-9); si no, se aborta para no entrenar con secuencias
    desalineadas.
    """
    windows = windows_df.reset_index(drop=True)
    expected_keys = [
        (str(row.client_id), int(row.window_start_ms), int(row.window_end_ms))
        for row in windows.itertuples(index=False)
    ]
    if len(set(expected_keys)) != len(expected_keys):
        raise ValueError("claves de ventana duplicadas en windows_df")

    events = _load_tap_events(Path(tap_path))
    envelopes = tap_to_envelopes(events)
    by_client: dict[str, list[dict]] = {}
    for env in envelopes:
        by_client.setdefault(str(env["source_client"]), []).append(env)

    built: dict[tuple[str, int, int], tuple[np.ndarray, np.ndarray]] = {}
    for client_id in sorted(by_client):
        client_envs = sorted(by_client[client_id], key=lambda e: float(e["ts"]))
        for i in range(WINDOW_SIZE - 1, len(client_envs), WINDOW_SIZE):
            start = i - (WINDOW_SIZE - 1)
            if start % WINDOW_SIZE != 0:
                continue
            window_envs = [parse_envelope(e) for e in client_envs[start:i + 1]]
            seq = np.asarray([
                compute_features(window_envs[k * SUBWINDOW_SIZE:(k + 1) * SUBWINDOW_SIZE])
                for k in range(SUBWINDOWS)
            ], dtype=np.float64)
            aggregate = np.asarray(compute_features(window_envs), dtype=float)
            key = (
                client_id,
                int(client_envs[start]["ts"]),
                int(client_envs[i]["ts"]),
            )
            built[key] = (seq, aggregate)

    missing = [k for k in expected_keys if k not in built]
    extra = [k for k in built if k not in set(expected_keys)]
    if missing or extra:
        raise ValueError(
            f"desalineacion tap/windows: faltan={len(missing)} extra={len(extra)}; "
            f"ejemplo={missing[:1] or extra[:1]}"
        )

    seqs = np.empty((len(expected_keys), SUBWINDOWS, len(FEATURE_NAMES)),
                    dtype=np.float32)
    max_parity = 0.0
    for row_idx, key in enumerate(expected_keys):
        seq, aggregate = built[key]
        seqs[row_idx] = seq.astype(np.float32)
        expected = windows.loc[row_idx, list(FEATURE_NAMES)].to_numpy(float)
        max_parity = max(max_parity, float(np.max(np.abs(aggregate - expected))))

    if max_parity > 1e-9:
        raise ValueError(f"paridad agregada fallida: max_diff={max_parity}")
    return seqs, max_parity


def load_sequence_matrix(block: str, root: Path = DEFAULT_OUT) -> tuple[np.ndarray, float]:
    """Carga la matriz secuencial de un bloque benigno v2 desde su tap."""
    windows = read_block_windows(block, root)
    return build_sequence_matrix(Path(root) / block / "tap_events.jsonl", windows)


def concatenate_blocks(blocks: tuple[str, ...] | list[str],
                       root: Path = DEFAULT_OUT) -> tuple[pd.DataFrame, np.ndarray, float]:
    """Concatena varios bloques benignos con sus secuencias alineadas."""
    dfs: list[pd.DataFrame] = []
    seqs: list[np.ndarray] = []
    max_parity = 0.0
    for block in blocks:
        df = read_block_windows(block, root)
        seq, parity = load_sequence_matrix(block, root)
        df = df.copy()
        df["block"] = block
        dfs.append(df)
        seqs.append(seq)
        max_parity = max(max_parity, parity)
    if not dfs:
        raise ValueError("lista de bloques vacia")
    return pd.concat(dfs, ignore_index=True), np.concatenate(seqs, axis=0), max_parity


def load_calibration_pool(profile: str, root: Path = DEFAULT_OUT) -> dict:
    """Devuelve ventanas y secuencias del pool benigno congelado de un perfil."""
    if profile not in CAL_BLOCKS:
        raise ValueError(f"perfil desconocido: {profile!r}")
    blocks = CAL_BLOCKS[profile]
    df, seq, parity = concatenate_blocks(blocks, root)
    return {
        "profile": profile,
        "blocks": list(blocks),
        "windows": df,
        "seq": seq,
        "max_parity": float(parity),
    }
