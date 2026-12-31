"""Fase 1 — E1: piloto de captura en broker Mosquitto dedicado.

Levanta una instancia Mosquitto dedicada (backend 127.0.0.1:11884, sin
persistencia, ACL y passwd propios) detras de un tap TCP pasivo en
127.0.0.1:1884. Genera trafico mixto (benigno + flooding desde un cliente
comprometido dentro de su ACL), intenta una suscripcion no autorizada y una
autenticacion fallida, y verifica:

- recuperacion de eventos >= 99.9 % (manifiesto vs. tap),
- extraccion de features con `src/features.py` (paridad ventana deslizante
  vs. calculo directo),
- visibilidad de decisiones ACL/auth en el log del broker.

Uso:
    .venv\\Scripts\\python.exe -m src.fase1_pilot
"""
from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shutil
import socket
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

from .features import (FEATURE_NAMES, SlidingWindowFeatures, compute_features,
                       parse_envelope)
from .fase1_tap import MqttTapProxy

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORK = ROOT / "out" / "fase1_pilot"
MOSQUITTO_EXE = Path(r"C:\Program Files\Mosquitto\mosquitto.exe")
MOSQUITTO_PASSWD_EXE = Path(r"C:\Program Files\Mosquitto\mosquitto_passwd.exe")

LISTEN_PORT = 1884
BACKEND_PORT = 11884
HOST = "127.0.0.1"


def wait_port(host: str, port: int, timeout: float = 5.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.3):
                return True
        except OSError:
            time.sleep(0.1)
    return False


def make_passwd(passwd_path: Path, users: dict[str, str]) -> None:
    passwd_path.write_bytes(b"")
    for user, password in users.items():
        res = subprocess.run(
            [str(MOSQUITTO_PASSWD_EXE), "-b", str(passwd_path), user, password],
            capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"mosquitto_passwd fallo para {user}: {res.stderr or res.stdout}")


ACL_TEMPLATE = """# ACL del piloto E1 (broker dedicado)
user dev_a
topic readwrite lab/dev_a/#
topic read lab/shared/#

user dev_b
topic readwrite lab/dev_b/#
topic read lab/shared/#

user dev_c
topic readwrite lab/dev_c/#
topic read lab/shared/#
"""


def broker_config(runtime: Path) -> str:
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


class WaitClient:
    """Cliente paho minimo con espera de CONNACK/SUBACK."""

    def __init__(self, client_id: str, user: str, password: str) -> None:
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id,
                                  protocol=mqtt.MQTTv311)
        self.client.username_pw_set(user, password)
        self.connected = threading.Event()
        self.rc: int | None = None
        self.suback: list[int] | None = None
        self.client.on_connect = self._on_connect
        self.client.on_subscribe = self._on_subscribe

    def _on_connect(self, client, userdata, flags, reason_code, properties=None):
        self.rc = getattr(reason_code, "value", reason_code)
        self.connected.set()

    def _on_subscribe(self, client, userdata, mid, reason_code_list, properties=None):
        self.suback = [getattr(r, "value", r) for r in reason_code_list]

    def connect(self, timeout: float = 3.0) -> int | None:
        self.client.connect(HOST, LISTEN_PORT, 30)
        self.client.loop_start()
        self.connected.wait(timeout)
        return self.rc

    def publish(self, topic: str, payload: bytes, qos: int = 0, retain: bool = False) -> dict:
        self.client.publish(topic, payload, qos=qos, retain=retain)
        return {
            "kind": "publish", "client_id": self.client._client_id.decode(),
            "topic": topic, "qos": qos, "retain": int(retain),
            "payload_len": len(payload),
        }

    def close(self) -> None:
        try:
            self.client.disconnect()
        finally:
            self.client.loop_stop()


def tap_to_envelopes(events: list[dict]) -> list[dict]:
    envs: list[dict] = []
    ordered = sorted(events, key=lambda r: (r["ts_ns"], r["seq"]))
    for rec in ordered:
        cid = rec.get("client_id") or "unknown"
        ptype = rec["packet_type"]
        if ptype == "PUBLISH":
            envs.append({
                "source_client": cid,
                "topic": rec["topic"],
                "qos": int(rec["qos"]),
                "retain": int(rec["retain"]),
                "payload_len": int(rec["payload_len"]),
                "ts": rec["ts_ms"],
                "session_event": "publish",
            })
        elif ptype == "SUBSCRIBE":
            for topic, qos in rec["topics"]:
                envs.append({
                    "source_client": cid,
                    "topic": topic,
                    "qos": int(qos),
                    "retain": 0,
                    "payload_len": 0,
                    "ts": rec["ts_ms"],
                    "session_event": "subscribe",
                })
    return envs


def windows_from_envelopes(envelopes: list[dict]) -> tuple[pd.DataFrame, float]:
    """Devuelve ventanas stride 1 y la maxima diferencia vs. compute_features."""
    win = SlidingWindowFeatures(50)
    rows: list[dict] = []
    max_diff = 0.0
    for i, env in enumerate(envelopes):
        vec = win.push(env)
        if vec is None:
            continue
        if i % 50 == 0:
            direct = compute_features([parse_envelope(e) for e in envelopes[i - 49:i + 1]])
            max_diff = max(max_diff, max(abs(a - b) for a, b in zip(vec, direct)))
        row = {
            "window_start_ms": envelopes[i - 49]["ts"],
            "window_end_ms": env["ts"],
            "n_messages": 50,
            "attack_frac": sum(1 for e in envelopes[i - 49:i + 1]
                               if e["source_client"] == "dev_c") / 50.0,
        }
        row["label"] = int(row["attack_frac"] >= 1.0 / 50.0)
        row.update(dict(zip(FEATURE_NAMES, vec)))
        rows.append(row)
    return pd.DataFrame(rows), max_diff


def stratum_of(frac: float) -> str:
    k = round(frac * 50)
    if k <= 0:
        return "0"
    if k == 1:
        return "1"
    if k <= 5:
        return "2-5"
    if k <= 10:
        return "6-10"
    if k <= 25:
        return "11-25"
    if k <= 49:
        return "26-49"
    return "50"


def run_pilot(work: Path, seed: int = 42, benign_seconds: float = 20.0) -> dict:
    if mqtt is None:
        raise RuntimeError("paho-mqtt no instalado")
    if not MOSQUITTO_EXE.exists() or not MOSQUITTO_PASSWD_EXE.exists():
        raise RuntimeError("Mosquitto no esta instalado en la ruta esperada")
    if wait_port(HOST, LISTEN_PORT, 0.2):
        raise RuntimeError(f"el puerto tap {LISTEN_PORT} ya esta ocupado")
    if wait_port(HOST, BACKEND_PORT, 0.2):
        raise RuntimeError(f"el puerto backend {BACKEND_PORT} ya esta ocupado")

    work.mkdir(parents=True, exist_ok=True)
    runtime = Path(tempfile.mkdtemp(prefix="fase1_e1_"))
    broker_proc = None
    tap = None
    try:
        rng = __import__("random").Random(seed)
        users = {u: secrets.token_hex(16) for u in ("dev_a", "dev_b", "dev_c")}
        make_passwd(runtime / "passwd", users)
        (runtime / "acl").write_text(ACL_TEMPLATE, encoding="utf-8")
        (runtime / "broker.log").write_text("", encoding="utf-8")
        (runtime / "mosquitto.conf").write_text(broker_config(runtime), encoding="utf-8")

        broker_proc = subprocess.Popen(
            [str(MOSQUITTO_EXE), "-c", str(runtime / "mosquitto.conf"), "-v"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not wait_port(HOST, BACKEND_PORT, 5.0):
            raise RuntimeError("el broker dedicado no abrio el puerto backend")

        tap = MqttTapProxy(HOST, LISTEN_PORT, HOST, BACKEND_PORT, work / "tap_events.jsonl")
        tap.start()
        time.sleep(0.3)

        clients = {u: WaitClient(u, u, users[u]) for u in ("dev_a", "dev_b", "dev_c")}
        for c in clients.values():
            rc = c.connect()
            if rc != 0:
                raise RuntimeError(f"cliente no conecto: rc={rc}")

        manifest_events: list[dict] = []
        manifest_lock = threading.Lock()
        stop = threading.Event()
        t0 = time.time()

        def log_event(event: dict) -> None:
            with manifest_lock:
                manifest_events.append(event)

        def benign_worker(name: str, topics: list[str], interval: float,
                          payload_lens: list[int]) -> None:
            c = clients[name]
            idx = 0
            while not stop.is_set() and (time.time() - t0) < benign_seconds:
                topic = topics[idx % len(topics)]
                plen = payload_lens[idx % len(payload_lens)]
                payload = bytes([65 + (idx % 26)]) * plen
                qos = 1 if idx % 3 == 2 else 0
                ev = c.publish(topic, payload, qos=qos, retain=False)
                log_event(ev)
                idx += 1
                time.sleep(interval * rng.uniform(0.8, 1.2))

        def flood_worker(start_after: float = 5.0, duration: float = 8.0,
                         interval: float = 0.025) -> None:
            time.sleep(start_after)
            c = clients["dev_c"]
            end = time.time() + duration
            idx = 0
            while time.time() < end and not stop.is_set():
                topic = "lab/dev_c/cmd"
                payload = bytes([97 + (idx % 26)]) * 24  # mismo largo que benigno dev_a
                ev = c.publish(topic, payload, qos=0, retain=False)
                log_event(ev)
                idx += 1
                time.sleep(interval * rng.uniform(0.85, 1.15))

        threads = [
            threading.Thread(target=benign_worker,
                             args=("dev_a", ["lab/dev_a/temp", "lab/dev_a/status"],
                                   0.08, [24, 16]), daemon=True),
            threading.Thread(target=benign_worker,
                             args=("dev_b", ["lab/dev_b/temp", "lab/dev_b/status"],
                                   0.13, [20, 28, 24]), daemon=True),
            threading.Thread(target=flood_worker, daemon=True),
        ]
        for th in threads:
            th.start()

        # Suscripcion no autorizada (usuario dev_a, topico de dev_c)
        sub_attempt = {"kind": "subscribe", "client_id": "dev_a_probe",
                       "topics": [["lab/dev_c/#", 1]]}
        probe = WaitClient("dev_a_probe", "dev_a", users["dev_a"])
        suback = None
        auth_fail = {"kind": "auth_attempt", "client_id": "intruder"}
        auth_rc = None

        def acl_probe() -> None:
            nonlocal suback
            rc = probe.connect()
            if rc == 0:
                result, mid = probe.client.subscribe("lab/dev_c/#", qos=1)
                time.sleep(1.0)
                suback = probe.suback
            probe.close()

        def auth_probe() -> None:
            nonlocal auth_rc
            bad = WaitClient("intruder", "dev_a", "clave-incorrecta-" + secrets.token_hex(4))
            auth_rc = bad.connect(timeout=2.0)
            bad.close()

        time.sleep(1.5)
        th_acl = threading.Thread(target=acl_probe, daemon=True)
        th_auth = threading.Thread(target=auth_probe, daemon=True)
        th_acl.start()
        th_auth.start()

        for th in threads:
            th.join(timeout=benign_seconds + 10)
        stop.set()
        th_acl.join(timeout=4)
        th_auth.join(timeout=4)
        time.sleep(0.4)
        for c in clients.values():
            c.close()
        manifest = {
            "plan": "e1_pilot", "seed": seed,
            "auth_attempts": [{**auth_fail, "result_rc": auth_rc}],
            "subscribe_attempts": [{**sub_attempt, "suback": suback}],
            "events": manifest_events,
        }
        (work / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

        time.sleep(0.4)
        tap_errors = list(tap.errors)
        tap.stop()
        tap = None

        # Esperar y detener el broker copiando el log antes de borrar runtime
        time.sleep(0.2)
        broker_proc.terminate()
        try:
            broker_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            broker_proc.kill()
            broker_proc.wait(timeout=5)
        broker_log = (runtime / "broker.log").read_text(encoding="utf-8", errors="replace")
        (work / "broker_pilot.log").write_text(broker_log, encoding="utf-8")
    finally:
        if tap is not None:
            tap.stop()
        if broker_proc is not None and broker_proc.poll() is None:
            broker_proc.kill()
            broker_proc.wait(timeout=5)
        shutil.rmtree(runtime, ignore_errors=True)

    events = [json.loads(line) for line in
              (work / "tap_events.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    tap_pubs = [e for e in events if e["packet_type"] == "PUBLISH"]
    tap_subs = [e for e in events if e["packet_type"] == "SUBSCRIBE"]
    tap_connects = [e for e in events if e["packet_type"] == "CONNECT"]
    expected = manifest["events"]

    def key(ev: dict) -> tuple:
        return (ev["client_id"], ev["topic"], ev["qos"], ev["retain"], ev["payload_len"])

    exp_counts = Counter(key(e) for e in expected)
    tp_counts = Counter(key(e) for e in tap_pubs)
    matched = sum((exp_counts & tp_counts).values())
    n_expected = sum(exp_counts.values())
    n_captured = sum(tp_counts.values())
    recovery = matched / n_expected if n_expected else 0.0
    missing = exp_counts - tp_counts
    extra = tp_counts - exp_counts

    envelopes = tap_to_envelopes(events)
    windows, max_diff = windows_from_envelopes(envelopes)
    windows.to_csv(work / "pilot_windows.csv", index=False)
    strata = Counter(stratum_of(float(f)) for f in windows["attack_frac"]) if len(windows) else Counter()

    log_lower = broker_log.lower()
    auth_fail_in_log = bool(re.search(r"bad user name or password|not authori[sz]ed", log_lower))
    acl_deny_in_log = bool(re.search(r"denied|not authori[sz]ed", log_lower)) and any(
        "dev_a_probe" in line or "lab/dev_c" in line for line in broker_log.splitlines()
        if "denied" in line.lower() or "not authori" in line.lower())

    summary = {
        "plan": "e1_pilot",
        "seed": seed,
        "broker_backend": f"{HOST}:{BACKEND_PORT}",
        "tap_endpoint": f"{HOST}:{LISTEN_PORT}",
        "benign_seconds": benign_seconds,
        "expected_publishes": n_expected,
        "captured_publishes": n_captured,
        "publish_events_matched": matched,
        "event_recovery_frac": recovery,
        "missing_publish_events": [{"key": list(k), "count": v} for k, v in missing.items()],
        "extra_publish_events": [{"key": list(k), "count": v} for k, v in extra.items()],
        "expected_subscribe_attempts": len(manifest["subscribe_attempts"]),
        "captured_subscribe_packets": len(tap_subs),
        "captured_connect_packets": len(tap_connects),
        "auth_attempt_rc": manifest["auth_attempts"][0]["result_rc"],
        "subscribe_attempt_suback": manifest["subscribe_attempts"][0]["suback"],
        "broker_log_auth_fail": auth_fail_in_log,
        "broker_log_acl_deny": acl_deny_in_log,
        "tap_errors": tap_errors,
        "envelopes_total": len(envelopes),
        "windows_total": int(len(windows)),
        "windows_benign": int((windows["label"] == 0).sum()) if len(windows) else 0,
        "windows_attack": int((windows["label"] == 1).sum()) if len(windows) else 0,
        "attack_fraction_strata": dict(sorted(strata.items())),
        "feature_parity_max_abs_diff": max_diff,
        "e1_event_recovery_ok": recovery >= 0.999,
        "e1_pilot_capture_ok": bool(recovery >= 0.999 and len(windows) > 0 and not tap_errors),
    }
    (work / "pilot_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Piloto E1 de captura Fase 1")
    parser.add_argument("--out", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--benign-seconds", type=float, default=20.0)
    args = parser.parse_args()
    summary = run_pilot(args.out, args.seed, args.benign_seconds)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
