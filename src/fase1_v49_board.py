"""Enmienda 49: laboratorio en ESP32-S3 (paridad PC/placa FP32, recursos, latencia).

Uso (con el firmware del config ya flasheado):
  .venv\\Scripts\\python.exe -m src.fase1_v49_board --model fedavg_s45 --dtype fp32
  .venv\\Scripts\\python.exe -m src.fase1_v49_board --model fedavg_s45 --dtype int8
INT8 se mide SOLO como referencia de coste (sin paridad). FP32 exige paridad
PC/placa: max abs diff <= 1e-4 y Pearson >= 0.99999; si falla, devuelve != 0.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BOARD = ROOT / "out" / "fase1_v49_board"
FW32 = ROOT / "out" / "fase1_v49_fp32"
FW8 = ROOT / "out" / "fase1_v48_int8"
F = ["publish_rate", "subscribe_rate", "inter_arrival_mean_ms",
     "inter_arrival_std_ms", "topic_len_mean", "topic_depth_mean",
     "distinct_topics", "topic_entropy", "qos_mean", "retain_ratio",
     "payload_len_mean", "payload_len_std"]


def _reset(ser):
    ser.setDTR(False)
    ser.setRTS(True)
    time.sleep(0.1)
    ser.setRTS(False)
    time.sleep(0.05)


def _read_until(ser, marker: bytes, timeout: float, lines: list[str]):
    end = time.time() + timeout
    while time.time() < end:
        raw = ser.readline()
        if not raw:
            continue
        line = raw.decode("ascii", errors="replace").strip()
        lines.append(line)
        if marker in raw:
            return line
    raise TimeoutError(f"timeout esperando {marker!r}; ultimas: {lines[-5:]}")


def _stream_scores(ser, sample: pd.DataFrame, lines: list[str], timeout=5.0) -> np.ndarray:
    X = sample[[f"x_{f}" for f in F]].to_numpy(float)
    scores = np.empty(len(X), dtype=float)
    for i, row in enumerate(X):
        payload = (",".join(f"{float(v):.9g}" for v in row) + "\n").encode("ascii")
        ser.write(payload)
        end = time.time() + timeout
        got = False
        while time.time() < end:
            raw = ser.readline()
            if not raw:
                continue
            line = raw.decode("ascii", errors="replace").strip()
            lines.append(line)
            if line == "ERR":
                raise ValueError(f"placa respondio ERR en fila {i}")
            parts = line.split()
            if len(parts) == 3 and parts[0] == "SCORE":
                score, rc = float(parts[1]), int(parts[2])
                if rc != 0:
                    raise RuntimeError(f"infer_score_scaled rc={rc} fila {i}")
                scores[i] = score
                got = True
                break
        if not got:
            raise TimeoutError(f"sin SCORE en fila {i}")
        if (i + 1) % 1024 == 0:
            print(f"  parity enviadas {i + 1}/{len(X)}", flush=True)
    return scores


def _parse_kv(line: str) -> dict:
    out = {}
    for m in re.finditer(r"(\w+)=([^\s]+)", line):
        k, v = m.group(1), m.group(2)
        try:
            out[k] = int(v)
        except ValueError:
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def run(model: str, dtype: str, port: str = "COM3", baud: int = 115200) -> dict:
    import serial

    cfg_dir = BOARD / f"{model}_{dtype}"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    do_parity = dtype == "fp32"
    sample = None
    if do_parity:
        sample = pd.read_csv(FW32 / f"{model}_board_sample_fp32.csv")
        assert len(sample) == 8192

    lines: list[str] = []
    ser = serial.Serial(port, baud, timeout=0.2)
    try:
        ser.reset_input_buffer()
        _reset(ser)
        _read_until(ser, b"LAB_READY", 15.0, lines)
        print(f"[{model}_{dtype}] LAB_READY", flush=True)
        bs: np.ndarray | None = None
        if do_parity:
            bs = _stream_scores(ser, sample, lines)
            np.save(cfg_dir / "board_scores_fp32.npy", bs)
            host = sample["host_tflite_fp32_score"].to_numpy(float)
            diff = np.abs(bs - host)
            pear = float(np.corrcoef(bs, host)[0, 1]) if np.std(bs) > 0 else float("nan")
            parity = {
                "model": model, "dtype": "fp32",
                "n": int(len(bs)),
                "blocks": {"conf42_ben_c": 4096, "conf42_ben_b": 4096},
                "max_abs_diff": float(diff.max()),
                "mean_abs_diff": float(diff.mean()),
                "p99_abs_diff": float(np.percentile(diff, 99)),
                "pearson": pear,
                "n_diff_gt_1e-4": int(np.sum(diff > 1e-4)),
                "criteria": {"max_abs_diff_le_1e-4": bool(diff.max() <= 1e-4),
                             "pearson_ge_0_99999": bool(pear >= 0.99999)},
                "pass": bool(diff.max() <= 1e-4 and pear >= 0.99999),
            }
            (cfg_dir / "board_parity.json").write_text(
                json.dumps(parity, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[{model}_{dtype}] board parity max={parity['max_abs_diff']:.3g} "
                  f"pearson={pear:.8f} pass={parity['pass']}", flush=True)
            if not parity["pass"]:
                ser.write(b"END\n")
                (cfg_dir / "serial.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
                return {"parity": parity, "pass": False}
        ser.write(b"BENCH\n")
        _read_until(ser, b"BENCH_DONE", 240.0, lines)
        ser.write(b"END\n")
        _read_until(ser, b"LAB_DONE", 15.0, lines)
    finally:
        ser.close()
    (cfg_dir / "serial.log").write_text("\n".join(lines) + "\n", encoding="utf-8")

    boot, golden = {}, {}
    lat_raw = []
    lat_reps = []
    lat_pooled = {}
    energy = {"reps": [], "status": "[[POR MEDIR]] sin INA219 conectado en esta estacion"}
    for ln in lines:
        if ln.startswith("LAB_BOOT "):
            boot = _parse_kv(ln[len("LAB_BOOT "):])
        elif ln.startswith("LAB_GOLDEN "):
            golden = _parse_kv(ln[len("LAB_GOLDEN "):])
        elif ln.startswith("LAT_RAW "):
            kv = _parse_kv(ln[len("LAT_RAW "):])
            lat_raw.append((int(kv["rep"]), int(kv["i"]), int(kv["us"])))
        elif ln.startswith("LAT_REP "):
            lat_reps.append(_parse_kv(ln[len("LAT_REP "):]))
        elif ln.startswith("LAT_POOLED "):
            lat_pooled = _parse_kv(ln[len("LAT_POOLED "):])
        elif ln.startswith("ENERGY_IDLE_START"):
            kv = _parse_kv(ln)
            energy["reps"].append({"rep": int(kv["rep"]), "idle_ms": int(kv["ms"])})
        elif ln.startswith("ENERGY_WORK_END"):
            kv = _parse_kv(ln)
            energy["reps"][-1].update(kv)
    arr = pd.DataFrame(lat_raw, columns=["rep", "i", "us"])
    if len(arr) == 0:
        raise RuntimeError("sin LAT_RAW en la salida")
    vals = arr["us"].to_numpy(float)
    lat = {
        "n_total": int(len(vals)),
        "reps": int(arr["rep"].nunique()),
        "per_rep_inferences": {int(k): int(v) for k, v in arr.groupby("rep").size().items()},
        "p50_us": float(np.percentile(vals, 50)),
        "p95_us": float(np.percentile(vals, 95)),
        "mean_us": float(np.mean(vals)),
        "min_us": float(np.min(vals)),
        "max_us": float(np.max(vals)),
        "percentile_method": "numpy linear sobre relojes esp_timer_get_time por inferencia",
        "firmware_lat_pooled": lat_pooled,
        "firmware_lat_rep": lat_reps,
        "scope": "solo infer_score_scaled (cuantizacion/descuantizacion + invoke + MSE); sin extraccion de features ni escalado raw",
    }
    (cfg_dir / "latency_raw.csv").write_text(arr.to_csv(index=False), encoding="utf-8")
    heap_pre = int(boot.get("heap_free_pre", 0))
    heap_post = int(boot.get("heap_free_post", 0))
    heap_min_pre = int(boot.get("heap_min_pre", 0))
    heap_min_post = int(boot.get("heap_min_post", 0))
    resource = {
        "arena_used_bytes": int(boot.get("arena_used", -1)),
        "arena_reserved_bytes": int(boot.get("arena_size", -1)),
        "heap_free_pre_bytes": heap_pre,
        "heap_free_post_bytes": heap_post,
        "heap_min_pre_bytes": heap_min_pre,
        "heap_min_post_bytes": heap_min_post,
        "heap_init_delta_bytes": heap_pre - heap_post,
        "heap_min_delta_bytes": heap_min_pre - heap_min_post,
        "sram_heap_peak_used_bytes": max(heap_pre - heap_post, heap_min_pre - heap_min_post),
        "sram_model_arena_plus_heap_bytes": int(boot.get("arena_used", 0))
        + max(heap_pre - heap_post, heap_min_pre - heap_min_post),
        "main_task_stack_size_bytes": 3584,
        "stack_hwm_bytes_reported": int(boot.get("stack_hwm", -1)),
        "stack_peak_used_estimate_bytes": 3584 - int(boot.get("stack_hwm", 0)),
        "wifi": boot.get("wifi", "off"),
        "boot": boot,
        "golden": golden,
    }
    metrics = {
        "model": model, "dtype": dtype,
        "status": ("FP32 con paridad" if dtype == "fp32" else
                   "sin paridad, solo referencia de coste"),
        "resource": resource,
        "latency": lat,
        "energy_markers": energy,
        "flash": None,  # se completa abajo desde build log / bin
    }
    blog = BOARD / f"build_{model}_{dtype}.log"
    binp = ROOT / "firmware" / "build" / "esp32s3_node.bin"
    flash = {}
    if blog.exists():
        txt = blog.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"esp32s3_node\.bin binary size (0x[0-9a-fA-F]+) bytes", txt)
        if m:
            flash["app_bin_bytes"] = int(m.group(1), 16)
        m2 = re.search(r"Smallest app partition is (0x[0-9a-fA-F]+) bytes\.\s+0x([0-9a-fA-F]+) bytes", txt)
        if m2:
            flash["app_partition_bytes"] = int(m2.group(1), 16)
            flash["partition_free_bytes"] = int(m2.group(2), 16)
    if binp.exists():
        flash["app_bin_file_bytes"] = int(binp.stat().st_size)
    flash["tflite_bytes"] = int(json.loads(
        (cfg_dir / "firmware_config.json").read_text(encoding="utf-8"))["tflite_bytes"])
    metrics["flash"] = flash
    (cfg_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{model}_{dtype}] arena={resource['arena_used_bytes']} B "
          f"heap_pre={heap_pre} heap_post={heap_post} "
          f"lat_p50={lat['p50_us']:.1f} us p95={lat['p95_us']:.1f} us", flush=True)
    return {"metrics": metrics, "pass": True}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["fedavg_s45", "local_s42_n0"], required=True)
    ap.add_argument("--dtype", choices=["fp32", "int8"], required=True)
    ap.add_argument("--port", default="COM3")
    args = ap.parse_args()
    r = run(args.model, args.dtype, args.port)
    return 0 if r.get("pass", False) else 6


if __name__ == "__main__":
    raise SystemExit(main())
