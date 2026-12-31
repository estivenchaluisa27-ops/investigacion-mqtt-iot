"""Fase 1 - captura larga por particiones reales en el broker dedicado (1884).

Genera un bloque benigno real por particion:
  train, val, test, ood_near, ood_shift, cal_near, cal_shift.

Cada particion usa clientes con IDs unicos (misma longitud: 5 caracteres),
ACL/passwd efimeros y el tap TCP pasivo 1884 -> 11884. No se guarda payload.
Por defecto un bloque `test`/`train`/`ood_near` usa 64 clientes x 2450
publishes = 3136 ventanas no solapadas (>= 3000); `val` usa 16 x 800.

Uso:
    .venv\\Scripts\\python.exe -m src.fase1_real_capture --partition train
"""
from __future__ import annotations

import argparse
import json
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

import pandas as pd

try:
    import paho.mqtt.client as mqtt
except ImportError:  # pragma: no cover
    mqtt = None  # type: ignore[assignment]

from .features import FEATURE_NAMES
from .fase1_pilot import (HOST, LISTEN_PORT, BACKEND_PORT, MOSQUITTO_EXE,
                          MOSQUITTO_PASSWD_EXE, WaitClient, make_passwd,
                          tap_to_envelopes, wait_port)
from .fase1_real_ood import (broker_config_real, client_profile,
                             windows_per_client)
from .fase1_tap import MqttTapProxy
from .features import SlidingWindowFeatures

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "out" / "fase1_real_capture"
WINDOW = 50

PARTITION_PREFIX = {
    "train": "tr", "val": "va", "test": "te",
    "ood_near": "on", "ood_shift": "os",
    "cal_near": "cn", "cal_shift": "cs",
    "holdout_near": "hn", "holdout_shift": "hs",
    "val2_near": "vn", "val2_shift": "vs",
    "val3_near": "wn", "val3_shift": "ws",
    "val4_near": "xn", "val4_shift": "xs",
    "val5_near": "gn", "val5_shift": "gs",
    "val6_near": "qn", "val6_shift": "qs",
}
PARTITION_GROUP = {
    "train": "near", "val": "near", "test": "near",
    "ood_near": "near", "ood_shift": "shift",
    "cal_near": "near", "cal_shift": "shift",
    "holdout_near": "near", "holdout_shift": "shift",
    "val2_near": "near", "val2_shift": "shift",
    "val3_near": "near", "val3_shift": "shift",
    "val4_near": "near", "val4_shift": "shift",
    "val5_near": "near", "val5_shift": "shift",
    "val6_near": "near", "val6_shift": "shift",
}
PARTITION_SEED_OFFSET = {
    "train": 0, "val": 10, "test": 20,
    "ood_near": 30, "ood_shift": 40,
    "cal_near": 50, "cal_shift": 60,
    "holdout_near": 70, "holdout_shift": 80,
    "val2_near": 90, "val2_shift": 100,
    "val3_near": 110, "val3_shift": 120,
    "val4_near": 130, "val4_shift": 140,
    "val5_near": 150, "val5_shift": 160,
    "val6_near": 170, "val6_shift": 180,
}


def partition_profile(partition: str, index: int, seed: int = 42) -> dict:
    if partition not in PARTITION_PREFIX:
        raise ValueError(f"particion desconocida: {partition!r}")
    group = PARTITION_GROUP[partition]
    base = client_profile(group, index, seed + PARTITION_SEED_OFFSET[partition])
    cid = f"{PARTITION_PREFIX[partition]}{index:03d}"
    topics = [f"lab/{cid}/t{k}" for k in range(base["n_topics"])]
    return {**base, "partition": partition, "client_id": cid, "topics": topics}


def run_capture(partition: str, out_root: Path, clients_n: int | None = None,
                messages: int | None = None, seed: int = 42) -> dict:
    if mqtt is None:
        raise RuntimeError("paho-mqtt no instalado")
    if partition not in PARTITION_PREFIX:
        raise ValueError(f"particion desconocida: {partition!r}")
    if clients_n is None:
        clients_n = 16 if partition == "val" else 64
    if messages is None:
        messages = 800 if partition == "val" else 2450
    out = out_root / partition
    if wait_port(HOST, LISTEN_PORT, 0.2):
        raise RuntimeError(f"el puerto tap {LISTEN_PORT} ya esta ocupado")
    if wait_port(HOST, BACKEND_PORT, 0.2):
        raise RuntimeError(f"el puerto backend {BACKEND_PORT} ya esta ocupado")
    out.mkdir(parents=True, exist_ok=True)
    runtime = Path(tempfile.mkdtemp(prefix=f"fase1_real_{partition}_"))
    broker_proc = None
    tap = None
    try:
        profiles = [partition_profile(partition, i, seed) for i in range(clients_n)]
        users = {p["client_id"]: secrets.token_hex(16) for p in profiles}
        make_passwd(runtime / "passwd", users)
        acl_lines = []
        for p in profiles:
            acl_lines += [f"user {p['client_id']}",
                          f"topic readwrite lab/{p['client_id']}/#", ""]
        (runtime / "acl").write_text("\n".join(acl_lines), encoding="utf-8")
        (runtime / "broker.log").write_text("", encoding="utf-8")
        (runtime / "mosquitto.conf").write_text(broker_config_real(runtime), encoding="utf-8")
        broker_proc = subprocess.Popen(
            [str(MOSQUITTO_EXE), "-c", str(runtime / "mosquitto.conf"), "-v"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not wait_port(HOST, BACKEND_PORT, 5.0):
            raise RuntimeError("el broker dedicado no abrio el puerto backend")
        tap = MqttTapProxy(HOST, LISTEN_PORT, HOST, BACKEND_PORT,
                           out / "tap_events.jsonl")
        tap.start()
        time.sleep(0.3)
        clients: dict[str, WaitClient] = {}
        for p in profiles:
            c = WaitClient(p["client_id"], p["client_id"], users[p["client_id"]])
            rc = c.connect()
            if rc != 0:
                raise RuntimeError(f"cliente {p['client_id']} no conecto: rc={rc}")
            clients[p["client_id"]] = c

        manifest_events: list[dict] = []
        lock = threading.Lock()
        errors: list[str] = []
        t0 = time.time()

        def worker(p: dict) -> None:
            try:
                rng = __import__("random").Random(f"{seed}:runtime:{p['client_id']}")
                c = clients[p["client_id"]]
                for i in range(messages):
                    dt = p["base_ms"] * rng.uniform(1.0 - p["jitter"],
                                                    1.0 + p["jitter"])
                    if p["pause_every"] and i > 0 and i % p["pause_every"] == 0:
                        dt += p["pause_ms"]
                    if i:
                        time.sleep(max(0.005, dt / 1000.0))
                    topic = p["topics"][rng.randrange(len(p["topics"]))]
                    plen = max(0, int(round(rng.gauss(p["pl_mean"], p["pl_std"]))))
                    qos = 1 if rng.random() < p["qos_p"] else 0
                    retain = rng.random() < p["retain_p"]
                    payload = bytes([65 + (i % 26)]) * plen
                    ev = c.publish(topic, payload, qos=qos, retain=retain)
                    ev["partition"] = partition
                    with lock:
                        manifest_events.append(ev)
            except Exception as exc:  # pragma: no cover
                with lock:
                    errors.append(f"{p['client_id']}: {exc}")

        threads = [threading.Thread(target=worker, args=(p,), daemon=True)
                   for p in profiles]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=messages * 0.6 + 240)
        elapsed = time.time() - t0
        time.sleep(1.0)
        for c in clients.values():
            c.close()
        manifest = {
            "plan": f"e2_real_capture_{partition}", "partition": partition,
            "seed": seed, "clients": clients_n, "messages_per_client": messages,
            "duration_s": round(elapsed, 3), "profiles": profiles,
            "events": manifest_events, "worker_errors": errors,
        }
        (out / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        time.sleep(0.4)
        tap_errors = list(tap.errors)
        tap.stop()
        tap = None
        time.sleep(0.2)
        broker_proc.terminate()
        try:
            broker_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            broker_proc.kill()
            broker_proc.wait(timeout=5)
        broker_log = (runtime / "broker.log").read_text(encoding="utf-8", errors="replace")
        (out / "broker.log").write_text(broker_log, encoding="utf-8")
    finally:
        if tap is not None:
            tap.stop()
        if broker_proc is not None and broker_proc.poll() is None:
            broker_proc.kill()
            broker_proc.wait(timeout=5)
        shutil.rmtree(runtime, ignore_errors=True)

    events = [json.loads(line) for line in
              (out / "tap_events.jsonl").read_text(encoding="utf-8").splitlines()
              if line.strip()]
    tap_pubs = [e for e in events if e["packet_type"] == "PUBLISH"]
    expected = manifest["events"]

    def key(ev: dict) -> tuple:
        return (ev["client_id"], ev["topic"], ev["qos"], ev["retain"], ev["payload_len"])

    exp_counts = Counter(key(e) for e in expected)
    tp_counts = Counter(key(e) for e in tap_pubs)
    matched = sum((exp_counts & tp_counts).values())
    recovery = matched / sum(exp_counts.values()) if exp_counts else 0.0
    envelopes = tap_to_envelopes(events)
    group = PARTITION_GROUP[partition]
    df50, parity = windows_per_client(envelopes, group, stride=WINDOW)
    df1, _ = windows_per_client(envelopes, group, stride=1)
    if len(df50):
        df50.to_csv(out / "windows_stride50.csv", index=False)
    if len(df1):
        df1.to_csv(out / "windows_stride1.csv", index=False)
    feature_means = {f: float(df50[f].mean()) for f in FEATURE_NAMES} if len(df50) else {}
    summary = {
        "plan": f"e2_real_capture_{partition}", "partition": partition,
        "seed": seed, "clients": clients_n, "messages_per_client": messages,
        "duration_s": round(elapsed, 3),
        "expected_publishes": sum(exp_counts.values()),
        "captured_publishes": len(tap_pubs),
        "matched_publishes": matched,
        "event_recovery_frac": recovery,
        "worker_errors": errors, "tap_errors": tap_errors,
        "windows_stride50": int(len(df50)),
        "windows_stride1": int(len(df1)),
        "min_3000_nonoverlap_met": bool(len(df50) >= 3000),
        "feature_parity_max_abs_diff": parity,
        "feature_means": feature_means,
        "capture_ok": bool(recovery >= 0.999 and len(df50) > 0 and not tap_errors),
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Captura larga Fase 1 por particion")
    parser.add_argument("--partition", required=True, choices=sorted(PARTITION_PREFIX))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--clients", type=int, default=None)
    parser.add_argument("--messages", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = run_capture(args.partition, args.out, args.clients,
                          args.messages, args.seed)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
