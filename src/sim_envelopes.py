"""Generador de sobres MQTT sinteticos para probar la via mirror/<node>/#.

Publica en `mirror/<node>/sim` usando las credenciales `gw` que ya viven
fuera de git en `firmware/secrets.local.json`. No imprime secretos.

Ejemplos:
    .venv\\Scripts\\python.exe -m src.sim_envelopes --scenario normal --count 50
    .venv\\Scripts\\python.exe -m src.sim_envelopes --scenario flood --count 50
    .venv\\Scripts\\python.exe -m src.sim_envelopes --scenario normal --count 3 --dry-run
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

try:
    import paho.mqtt.client as mqtt
except ImportError:  # pragma: no cover
    mqtt = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SECRETS = REPO_ROOT / "firmware" / "secrets.local.json"


def load_secrets(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    for key in ("broker_uri", "gw_user", "gw_pass"):
        if key not in data:
            raise ValueError(f"falta la clave {key!r} en {path}")
    return data


def build_envelopes(
    scenario: str,
    count: int,
    interval_ms: int,
    start_ts_ms: int | None = None,
) -> list[dict[str, Any]]:
    if count < 1:
        raise ValueError("count debe ser >= 1")
    if interval_ms < 1:
        raise ValueError("interval_ms debe ser >= 1")
    if start_ts_ms is None:
        start_ts_ms = int(time.time() * 1000)

    envelopes: list[dict[str, Any]] = []
    for i in range(count):
        ts = start_ts_ms + i * interval_ms
        if scenario == "normal":
            envelopes.append(
                {
                    "source_client": "sensor_temp",
                    "topic": "lab/temp",
                    "qos": 0,
                    "retain": 0,
                    "payload_len": 24,
                    "ts": ts,
                    "session_event": "publish",
                }
            )
        elif scenario == "flood":
            envelopes.append(
                {
                    "source_client": f"attacker_{i % 5}",
                    "topic": f"lab/cmd/{i % 7}",
                    "qos": 2 if i % 2 == 0 else 1,
                    "retain": 1 if i % 5 == 0 else 0,
                    "payload_len": 16 + (i * 7) % 96,
                    "ts": ts,
                    "session_event": "publish" if i % 10 else "subscribe",
                }
            )
        else:
            raise ValueError(f"escenario desconocido: {scenario!r}")
    return envelopes


def publish_envelopes(
    envelopes: list[dict[str, Any]],
    *,
    secrets: dict[str, str],
    node: str,
    host: str | None = None,
    port: int | None = None,
    target_suffix: str = "sim",
) -> tuple[str, int]:
    """Publica los sobres usando gw y devuelve (topico, mensajes enviados)."""
    if mqtt is None:
        raise RuntimeError("paho-mqtt no esta instalado en este Python")

    parsed = urlparse(secrets["broker_uri"])
    host = host or parsed.hostname or "192.168.100.5"
    port = port or parsed.port or 1883

    topic = f"mirror/{node}/{target_suffix}"
    connected = threading.Event()
    connect_rc: dict[str, Any] = {}

    def on_connect(client, userdata, flags, reason_code, properties):
        connect_rc["rc"] = reason_code
        connected.set()

    client = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id="gw-simulator",
        protocol=mqtt.MQTTv311,
    )
    client.username_pw_set(secrets["gw_user"], secrets["gw_pass"])
    client.on_connect = on_connect
    client.connect(host, port, keepalive=30)
    client.loop_start()
    try:
        if not connected.wait(timeout=5.0):
            raise RuntimeError("no se pudo conectar al broker en 5 s")
        rc = connect_rc.get("rc")
        if rc is None or getattr(rc, "is_failure", False):
            raise RuntimeError(f"broker rechazo la conexion: {rc}")

        for envelope in envelopes:
            payload = json.dumps(envelope, separators=(",", ":"))
            info = client.publish(topic, payload, qos=0, retain=False)
            info.wait_for_publish(timeout=5.0)
            if not info.is_published():
                raise RuntimeError("el broker no confirmo la publicacion")
    finally:
        client.disconnect()
        client.loop_stop()

    return topic, len(envelopes)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Genera y publica sobres MQTT sinteticos")
    parser.add_argument("--scenario", choices=("normal", "flood"), default="normal")
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--interval-ms", type=int, default=None)
    parser.add_argument("--node", default="node_1", help="nodo destino (topico mirror/<node>/sim)")
    parser.add_argument("--secrets", type=Path, default=DEFAULT_SECRETS)
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true", help="solo muestra los sobres, sin publicar")
    args = parser.parse_args(argv)

    interval = args.interval_ms
    if interval is None:
        interval = 1000 if args.scenario == "normal" else 20

    envelopes = build_envelopes(args.scenario, args.count, interval)
    if args.dry_run:
        print(json.dumps(envelopes, indent=2))
        print(f"dry-run: {len(envelopes)} sobres, span={(envelopes[-1]['ts'] - envelopes[0]['ts'])} ms")
        return 0

    secrets = load_secrets(args.secrets)
    topic, sent = publish_envelopes(
        envelopes,
        secrets=secrets,
        node=args.node,
        host=args.host,
        port=args.port,
    )
    print(f"OK: {sent} sobres publicados en {topic} (scenario={args.scenario}, span_ms={envelopes[-1]['ts'] - envelopes[0]['ts']})")
    print("ultimo sobre:", json.dumps(envelopes[-1], separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
