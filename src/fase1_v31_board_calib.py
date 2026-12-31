"""Calibracion de despliegue del VAE v3.1 INT8 en la ESP32-S3.

Envia por UART0 las ventanas benignas de los pools fijos Enmienda 20 y de los
bloques nuevos val6_* (holdout de despliegue) al firmware MQTTSTF_CALIB=1,
recibe `SCORE <valor> <rc>` desde TFLM y calcula:

- tau en placa por perfil (near/shift) con cluster bootstrap alpha=0.95 a 1 FA/h;
- FA/h realizadas en val6_near/val6_shift con ese tau congelado;
- paridad placa<->host INT8 TFLite sobre las mismas ventanas reales.

No reentrena ni ajusta el modelo. val6_* se usa solo como holdout de
despliegue; los pools fijos son los de la Enmienda 20.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .calibrate_tflm import stream_scores
from .fase1_tau_protocol import exposure_hours, threshold_cluster_bootstrap
from .fase1_v3_data import CAL_BLOCKS, read_block_windows
from .fase1_v3_train import FEATURE_NAMES, apply_scaler

ROOT = Path(__file__).resolve().parents[1]
CAPTURE = ROOT / "out" / "fase1_v2_capture"
SCALERS = ROOT / "out" / "fase1_v3_train" / "scalers.json"
TFLITE = ROOT / "models" / "VAE_v3_int8.tflite"
PARITY = ROOT / "out" / "fase1_v31_int8" / "v31_int8_parity.json"
OUT = ROOT / "out" / "fase1_v31_board_calib"
TARGET_FA_H = 1.0
HOLDOUT_BLOCKS = {"near": "val6_near", "shift": "val6_shift"}


def _load_scaler() -> tuple[np.ndarray, np.ndarray]:
    sc = json.loads(SCALERS.read_text(encoding="utf-8"))["raw12"]
    return np.asarray(sc["mean"], dtype=float), np.asarray(sc["std"], dtype=float)


def _load_pool(profile: str) -> pd.DataFrame:
    frames = []
    for block in CAL_BLOCKS[profile]:
        df = read_block_windows(block, CAPTURE).copy()
        df["block"] = block
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _load_block(block: str) -> pd.DataFrame:
    df = read_block_windows(block, CAPTURE).copy()
    df["block"] = block
    return df


def _host_int8_scores(X_scaled: np.ndarray) -> np.ndarray:
    import tensorflow as tf

    meta = json.loads(PARITY.read_text(encoding="utf-8"))
    det = tf.lite.Interpreter(model_path=str(TFLITE))
    det.allocate_tensors()
    inp = det.get_input_details()[0]
    in_scale, in_zp = inp["quantization"]
    sem = meta["semantic_order"]
    idx = {"mu": int(sem["mu_index"]), "recon": int(sem["recon_index"]),
           "logvar": int(sem["logvar_index"])}
    outs = {d["index"]: d for d in det.get_output_details()}
    scores = np.empty(len(X_scaled), dtype=float)
    for i, x in enumerate(X_scaled):
        q = np.clip(np.round(x / in_scale + in_zp), -128, 127).astype(np.int8)
        det.set_tensor(inp["index"], q.reshape(1, -1))
        det.invoke()
        vals = {}
        for name, j in idx.items():
            d = outs[j]
            raw = det.get_tensor(j).reshape(-1).astype(np.float32)
            scale, zp = d["quantization"]
            vals[name] = (raw - zp) * scale
        mse = float(np.mean((x - vals["recon"]) ** 2))
        kl = float(-0.5 * np.sum(1.0 + vals["logvar"] - vals["mu"] ** 2
                                   - np.exp(vals["logvar"])))
        scores[i] = mse + 0.3 * kl
    return scores


def _fa_per_hour(df: pd.DataFrame, scores: np.ndarray, tau: float) -> dict:
    hours = float(exposure_hours(df))
    fa = int(np.sum(np.asarray(scores) >= tau))
    return {"fa": fa, "hours": hours, "fa_per_hour": fa / hours if hours else float("nan")}


def run(port: str = "COM3", out_dir: Path = OUT, n_boot: int = 400) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mean, std = _load_scaler()

    pool = {p: _load_pool(p) for p in ("near", "shift")}
    hold = {}
    for p in ("near", "shift"):
        try:
            hold[p] = _load_block(HOLDOUT_BLOCKS[p])
        except FileNotFoundError:
            print(f"[board-calib] falta {HOLDOUT_BLOCKS[p]}; se omite por ahora",
                  flush=True)
    all_frames = {**{f"pool_{p}": pool[p] for p in pool},
                  **{f"holdout_{p}": hold[p] for p in hold}}
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    board_scores: dict[str, np.ndarray] = {}
    host_scores: dict[str, np.ndarray] = {}
    for name, df in all_frames.items():
        cache = cache_dir / f"{name}_board.npy"
        X = apply_scaler(df[list(FEATURE_NAMES)].to_numpy(float), mean, std)
        if cache.exists() and len(np.load(cache)) == len(df):
            print(f"[board-calib] cache {name}: {len(df)} ventanas", flush=True)
            board_scores[name] = np.load(cache)
        else:
            print(f"[board-calib] enviando {name}: {len(df)} ventanas", flush=True)
            board_scores[name] = stream_scores(port, X, progress_every=1000)
            np.save(cache, board_scores[name])
        host_scores[name] = _host_int8_scores(X)

    if len(hold) < 2:
        print("[board-calib] caches guardadas; faltan bloques val6 para cerrar",
              flush=True)
        return {}

    rows = []
    for name, df in all_frames.items():
        for cid, b, h in zip(df["client_id"], board_scores[name], host_scores[name]):
            rows.append({"set": name, "client_id": cid,
                         "score_board": float(b), "score_host_int8": float(h)})
    scores_df = pd.DataFrame(rows)
    scores_df.to_csv(out_dir / "board_scores.csv", index=False)

    parity = {}
    for name in all_frames:
        b = board_scores[name]
        h = host_scores[name]
        diff = np.abs(b - h)
        parity[name] = {
            "n": int(len(b)),
            "max_abs_diff": float(diff.max()),
            "mean_abs_diff": float(diff.mean()),
            "p99_abs_diff": float(np.percentile(diff, 99)),
            "pearson": float(np.corrcoef(b, h)[0, 1]),
            "n_diff_gt_1e-3": int(np.sum(diff > 1e-3)),
        }

    taus = {}
    for p in ("near", "shift"):
        dfp = all_frames[f"pool_{p}"]
        tau = threshold_cluster_bootstrap(dfp, board_scores[f"pool_{p}"],
                                          TARGET_FA_H, alpha=0.95,
                                          n_boot=n_boot, seed=0)
        tau_host = threshold_cluster_bootstrap(dfp, host_scores[f"pool_{p}"],
                                               TARGET_FA_H, alpha=0.95,
                                               n_boot=n_boot, seed=0)
        taus[p] = {
            "tau_board": float(tau),
            "tau_host_int8": float(tau_host),
            "cal_pool_hours": float(exposure_hours(dfp)),
            "cal_pool_n": int(len(dfp)),
        }

    holdout = {}
    for p in ("near", "shift"):
        name = f"holdout_{p}"
        dfp = all_frames[name]
        tau = taus[p]["tau_board"]
        tau_h = taus[p]["tau_host_int8"]
        holdout[p] = {
            "block": HOLDOUT_BLOCKS[p],
            "n": int(len(dfp)),
            "hours": float(exposure_hours(dfp)),
            "board": _fa_per_hour(dfp, board_scores[name], tau),
            "host_int8": _fa_per_hour(dfp, host_scores[name], tau_h),
        }

    payload = {
        "plan": "fase1_v31_board_calib",
        "device": "ESP32-S3 N16R8 COM3",
        "firmware": "MQTTSTF_CALIB=1; modelo models/VAE_v3_int8.tflite",
        "model": "VAE v3.1 seed42 INT8; score MSE+0.3*KL con z=mu",
        "target_fa_per_hour": TARGET_FA_H,
        "cluster_bootstrap": {"alpha": 0.95, "n_boot": n_boot, "seed": 0},
        "calibration_pools": {p: list(CAL_BLOCKS[p]) for p in ("near", "shift")},
        "holdout_blocks": HOLDOUT_BLOCKS,
        "taus": taus,
        "holdout": holdout,
        "parity_board_vs_host_int8": parity,
        "note": ("val6_* es captura nueva usada solo como holdout de despliegue; "
                 "tau se calibro con los pools fijos Enmienda 20 y no se reajusta."),
    }
    (out_dir / "board_calib_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"taus": taus, "holdout": holdout,
                      "parity": parity}, indent=2, ensure_ascii=False))
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM3")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--n-boot", type=int, default=400)
    args = ap.parse_args()
    run(port=args.port, out_dir=args.out_dir, n_boot=args.n_boot)


if __name__ == "__main__":
    main()
