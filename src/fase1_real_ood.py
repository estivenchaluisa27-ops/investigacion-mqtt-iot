"""Fase 1 - bloque piloto OOD REAL en el broker dedicado (1884).

Captura trafico benigno real con dos grupos:
- ood_near: 8 clientes nuevos con la misma poblacion benigna de desarrollo
  (intervalo 70-160 ms, payload 18-32 B, 1-3 topicos, QoS bajo).
- ood_shift: 8 clientes nuevos con deriva benigna (45-220 ms, payload 36-96 B,
  3-5 topicos, QoS/retain variables, pausas).

Usa la misma arquitectura del piloto E1: tap TCP pasivo 127.0.0.1:1884 ->
Mosquitto dedicado 127.0.0.1:11884, ACL/passwd efimeros, sin instrumentar
clientes y sin guardar payload. Genera ventanas W=50 por cliente (stride 50)
con las 12 features congeladas y verifica recuperacion de eventos y paridad.

Es un bloque piloto REAL de OOD, no el gate E2 completo (falta train/val/cal/
test reales y modelo entrenado con ellos). No toca el servicio 1883.
Uso:
    .venv\\Scripts\\python.exe -m src.fase1_real_ood --messages 600 --out out/fase1_real_ood
"""
from __future__ import annotations

import argparse
import json
import random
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

from .features import FEATURE_NAMES, SlidingWindowFeatures, compute_features, parse_envelope
from .fase1_pilot import (HOST, LISTEN_PORT, BACKEND_PORT, MOSQUITTO_EXE,
                          MOSQUITTO_PASSWD_EXE, WaitClient, make_passwd,
                          tap_to_envelopes, wait_port)
from .fase1_tap import MqttTapProxy

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "out" / "fase1_real_ood"
GROUPS = {"near": 8, "shift": 8}
WINDOW = 50


def client_profile(group: str, index: int, seed: int = 42) -> dict:
    rng = random.Random(f"{seed}:{group}:{index}")
    cid = f"{'n' if group == 'near' else 's'}{index:03d}"
    if group == "near":
        actual = {
            "base_ms": rng.uniform(70.0, 160.0),
            "jitter": rng.uniform(0.05, 0.35),
            "n_topics": rng.choice([1, 2, 3]),
            "pl_mean": rng.uniform(18.0, 32.0),
            "pl_std": rng.uniform(1.0, 6.0),
            "qos_p": rng.uniform(0.0, 0.35),
            "retain_p": 0.0,
            "pause_every": 0,
            "pause_ms": 0.0,
        }
    elif group == "shift":
        actual = {
            "base_ms": rng.uniform(45.0, 220.0),
            "jitter": rng.uniform(0.10, 0.50),
            "n_topics": rng.choice([3, 4, 5]),
            "pl_mean": rng.uniform(36.0, 96.0),
            "pl_std": rng.uniform(2.0, 12.0),
            "qos_p": rng.uniform(0.2, 0.7),
            "retain_p": rng.choice([0.0, 0.02, 0.05]),
            "pause_every": rng.randint(40, 120),
            "pause_ms": rng.uniform(800.0, 3500.0),
        }
    else:
        raise ValueError(f"grupo desconocido: {group!r}")
    return {"group": group, "client_id": cid,
            "topics": [f"lab/{cid}/t{k}" for k in range(actual["n_topics"])],
            **actual}


def broker_config_real(runtime: Path) -> str:
    fwd = lambda p: str(p).replace("\\", "/")
    return (
        f"listener {BACKEND_PORT} {HOST}\n"
        "allow_anonymous false\n"
        f"password_file {fwd(runtime / 'passwd')}\n"
        f"acl_file {fwd(runtime / 'acl')}\n"
        "persistence false\n"
        f"log_dest file {fwd(runtime / 'broker.log')}\n"
        "log_type all\n"
    )


def windows_per_client(envelopes: list[dict], group: str,
                       stride: int = WINDOW) -> tuple[pd.DataFrame, float]:
    by_client: dict[str, list[dict]] = {}
    for env in envelopes:
        by_client.setdefault(env["source_client"], []).append(env)
    rows: list[dict] = []
    max_diff = 0.0
    for cid, envs in sorted(by_client.items()):
        envs = sorted(envs, key=lambda e: e["ts"])
        win = SlidingWindowFeatures(WINDOW)
        for i, env in enumerate(envs):
            vec = win.push(env)
            if vec is None:
                continue
            start = i - WINDOW + 1
            if start % stride != 0:
                continue
            direct = compute_features([parse_envelope(e) for e in envs[i - WINDOW + 1:i + 1]])
            max_diff = max(max_diff, max(abs(a - b) for a, b in zip(vec, direct)))
            row = {
                "client_id": cid, "group": group, "label": 0,
                "window_start_ms": envs[i - WINDOW + 1]["ts"],
                "window_end_ms": env["ts"],
            }
            row.update(dict(zip(FEATURE_NAMES, vec)))
            rows.append(row)
    return pd.DataFrame(rows), max_diff


def run_real_ood(out: Path, messages: int = 600, seed: int = 42) -> dict:
    if mqtt is None:
        raise RuntimeError("paho-mqtt no instalado")
    if not MOSQUITTO_EXE.exists() or not MOSQUITTO_PASSWD_EXE.exists():
        raise RuntimeError("Mosquitto no esta instalado en la ruta esperada")
    if wait_port(HOST, LISTEN_PORT, 0.2):
        raise RuntimeError(f"el puerto tap {LISTEN_PORT} ya esta ocupado")
    if wait_port(HOST, BACKEND_PORT, 0.2):
        raise RuntimeError(f"el puerto backend {BACKEND_PORT} ya esta ocupado")

    out.mkdir(parents=True, exist_ok=True)
    runtime = Path(tempfile.mkdtemp(prefix="fase1_real_ood_"))
    broker_proc = None
    tap = None
    try:
        profiles: list[dict] = []
        for group, n in GROUPS.items():
            for i in range(n):
                profiles.append(client_profile(group, i, seed))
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
                           out / "tap_events_real.jsonl")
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
                rng = random.Random(f"{seed}:runtime:{p['client_id']}")
                c = clients[p["client_id"]]
                for i in range(messages):
                    dt = p["base_ms"] * rng.uniform(1.0 - p["jitter"], 1.0 + p["jitter"])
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
                    ev["group"] = p["group"]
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
            th.join(timeout=messages * 0.5 + 150)
        elapsed = time.time() - t0
        time.sleep(0.5)
        for c in clients.values():
            c.close()
        manifest = {
            "plan": "e2_real_ood_pilot", "seed": seed, "messages_per_client": messages,
            "duration_s": round(elapsed, 3), "profiles": profiles,
            "events": manifest_events, "worker_errors": errors,
        }
        (out / "manifest_real.json").write_text(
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
        (out / "broker_real.log").write_text(broker_log, encoding="utf-8")
    finally:
        if tap is not None:
            tap.stop()
        if broker_proc is not None and broker_proc.poll() is None:
            broker_proc.kill()
            broker_proc.wait(timeout=5)
        shutil.rmtree(runtime, ignore_errors=True)

    events = [json.loads(line) for line in
              (out / "tap_events_real.jsonl").read_text(encoding="utf-8").splitlines()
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
    group_of = {p["client_id"]: p["group"] for p in manifest["profiles"]}
    frames = []
    parity = 0.0
    counts_stride1: dict[str, int] = {}
    for group in ("near", "shift"):
        sub = [e for e in envelopes if group_of.get(e["source_client"]) == group]
        df, diff = windows_per_client(sub, group, stride=WINDOW)
        df1, _ = windows_per_client(sub, group, stride=1)
        parity = max(parity, diff)
        frames.append(df)
        counts_stride1[group] = int(len(df1))
    windows = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if len(windows):
        windows.to_csv(out / "real_ood_windows.csv", index=False)
        summary_feat = windows.groupby("group")[list(FEATURE_NAMES)].agg(["mean", "std"])
        summary_feat.columns = [f"{a}_{b}" for a, b in summary_feat.columns]
        summary_feat.reset_index().to_csv(out / "real_ood_feature_summary.csv", index=False)
    counts = windows.groupby("group").size().to_dict() if len(windows) else {}
    feature_means = {}
    if len(windows):
        for group in ("near", "shift"):
            g = windows[windows["group"] == group]
            feature_means[group] = {
                f: float(g[f].mean()) for f in FEATURE_NAMES
            } if len(g) else {}
    summary = {
        "plan": "e2_real_ood_pilot",
        "note": "Bloque piloto OOD real para validar captura y deriva; no es el gate E2 completo.",
        "seed": seed, "messages_per_client": messages,
        "duration_s": round(elapsed, 3),
        "client_ids": {g: [p["client_id"] for p in manifest["profiles"] if p["group"] == g]
                       for g in ("near", "shift")},
        "expected_publishes": sum(exp_counts.values()),
        "captured_publishes": len(tap_pubs),
        "matched_publishes": matched,
        "event_recovery_frac": recovery,
        "worker_errors": errors,
        "tap_errors": tap_errors,
        "windows_total_stride50": int(len(windows)),
        "windows_per_group_stride50": {k: int(v) for k, v in counts.items()},
        "windows_per_group_stride1": counts_stride1,
        "min_3000_nonoverlap_met": bool(all(v >= 3000 for v in counts.values())),
        "feature_parity_max_abs_diff": parity,
        "feature_means_by_group": feature_means,
        "real_ood_capture_ok": bool(recovery >= 0.999 and len(windows) > 0 and not tap_errors),
    }
    (out / "real_ood_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Bloque piloto OOD real Fase 1")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--messages", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = run_real_ood(args.out, args.messages, args.seed)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
