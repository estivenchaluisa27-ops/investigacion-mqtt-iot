"""Convierte los CSV crudos de MQTTset en ventanas de 50 mensajes con las 12
caracteristicas del contrato MQTT-STF / AE-MQTT.

Uso:
    .venv\\Scripts\\python.exe -m src.prepare_mqttset

Entrada : data/raw/Data/CSV/*.csv  (descargados de Kaggle cnrieiit/mqttset)
Salida  : data/processed/mqttset_windows.csv
          data/processed/mqttset_windows_meta.json

Decisiones de mapeo (documentadas en src/README.md):
- Solo mensajes MQTT de cliente a broker (tcp.dstport == 1883).
- msgtype 3 -> publish, 8 -> subscribe, 1 -> connect, 2 -> connect (CONNACK
  tratado como evento de conexion), 14 -> disconnect. Otros msgtypes MQTT
  (PUBACK/PING/SUBACK/...) no caben en el contrato de 5 eventos y se omiten.
- topic vacio en eventos de control -> "_session" (no vacio, <=63 bytes).
- payload_len = bytes del payload de aplicacion (contrato de src/features.py):
  solo PUBLISH (msgtype 3) tiene payload; se calcula
  max(mqtt.len - 2 - len(topic_wire_utf8) - (2 si QoS > 0), 0), donde
  mqtt.len es la longitud restante MQTT (variable header + payload).
  Para el resto de eventos (CONNECT/SUBSCRIBE/DISCONNECT) payload_len = 0.
  El calculo usa la longitud del topico crudo ANTES del recorte a 63 bytes.
- source_client = mqtt.clientid si existe; si no, ip.src.
- Ventanas NO solapadas de 50 mensajes (stride 50) por archivo/captura;
  es una muestra reproducible del flujo deslizante W=50.
- Etiqueta: 1 si la ventana viene de un archivo de ataque; 0 si es legitima.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from .features import FEATURE_NAMES, WINDOW_SIZE, compute_features, parse_envelope

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "Data" / "CSV"
OUT_DIR = ROOT / "data" / "processed"

# (archivo, etiqueta, tipo de ataque, escenario)
SOURCES = [
    ("legitimate_1w.csv", 0, "benign", "legit"),
    ("flood.csv", 1, "flood", "flood"),
    ("malaria.csv", 1, "malaria", "malaria"),
    ("malformed.csv", 1, "malformed", "malformed"),
    ("bruteforce.csv", 1, "bruteforce", "bruteforce"),
    ("slowite.csv", 1, "slowite", "slowite"),
]

MSG_EVENT = {3: "publish", 8: "subscribe", 1: "connect", 2: "connect", 14: "disconnect"}
USECOLS = [
    "frame.time_epoch",
    "ip.src",
    "tcp.dstport",
    "mqtt.msgtype",
    "mqtt.topic",
    "mqtt.qos",
    "mqtt.retain",
    "mqtt.len",
    "mqtt.clientid",
]


def _clean_topic(raw) -> str:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return "_session"
    s = str(raw)
    if not s:
        return "_session"
    b = s.encode("utf-8")
    if len(b) > 63:
        s = b[:63].decode("utf-8", errors="ignore")
    return s or "_session"


def _raw_topic_bytes_len(raw) -> int:
    """Longitud en bytes UTF-8 del topico crudo (antes de recortar a 63)."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return 0
    s = str(raw)
    if not s:
        return 0
    return len(s.encode("utf-8"))


def _application_payload_len(msgtype: int, raw_topic, qos, mqtt_len) -> int:
    """Bytes del payload de aplicacion segun el contrato de features.

    En PUBLISH el campo mqtt.len de MQTTset/tshark es la longitud restante:
    topic length (2) + topic + packet identifier (2 solo si QoS > 0) + payload.
    """
    if msgtype != 3:
        return 0
    if mqtt_len is None or (isinstance(mqtt_len, float) and pd.isna(mqtt_len)):
        return 0
    q = 0 if qos is None or (isinstance(qos, float) and pd.isna(qos)) else int(qos)
    overhead = 2 + _raw_topic_bytes_len(raw_topic) + (2 if q > 0 else 0)
    return max(int(mqtt_len) - overhead, 0)


def _envelope_from_row(row) -> dict:
    msgtype = int(row["mqtt.msgtype"])
    topic = _clean_topic(row["mqtt.topic"])
    qos = row["mqtt.qos"]
    retain = row["mqtt.retain"]
    mlen = row["mqtt.len"]
    clientid = row["mqtt.clientid"]
    src = str(row["ip.src"]) if not pd.isna(row["ip.src"]) else "unknown"
    if clientid is not None and not (isinstance(clientid, float) and pd.isna(clientid)) and str(clientid):
        source_client = str(clientid)
    else:
        source_client = src
    env = {
        "source_client": source_client,
        "topic": topic,
        "qos": 0 if pd.isna(qos) else int(qos),
        "retain": 0 if pd.isna(retain) else int(retain),
        "payload_len": _application_payload_len(msgtype, row["mqtt.topic"], qos, mlen),
        "ts": float(row["frame.time_epoch"]) * 1000.0,
        "session_event": MSG_EVENT[msgtype],
    }
    # validar con el contrato congelado
    parse_envelope(env)
    return env


def process_file(path: Path, label: int, attack_type: str, scenario: str,
                 chunksize: int = 500_000) -> tuple[list[dict], dict]:
    capture_id = path.stem
    windows: list[dict] = []
    buf: list[dict] = []
    stats = {"file": path.name, "total_rows": 0, "mqtt_rows": 0, "windows": 0,
             "label": label, "attack_type": attack_type}
    wid = 0
    for chunk in pd.read_csv(path, usecols=USECOLS, chunksize=chunksize,
                             low_memory=False):
        stats["total_rows"] += len(chunk)
        m = (chunk["tcp.dstport"] == 1883) & chunk["mqtt.msgtype"].isin(MSG_EVENT.keys())
        sub = chunk.loc[m].sort_values("frame.time_epoch", kind="mergesort")
        stats["mqtt_rows"] += len(sub)
        for _, row in sub.iterrows():
            try:
                env = _envelope_from_row(row)
            except Exception:
                continue
            buf.append(env)
            if len(buf) == WINDOW_SIZE:
                vec = compute_features([parse_envelope(e) for e in buf])
                clients = Counter(e["source_client"] for e in buf)
                rec = {
                    "window_id": f"{capture_id}:{wid}",
                    "capture_id": capture_id,
                    "scenario_id": scenario,
                    "client_id": clients.most_common(1)[0][0],
                    "n_clients": len(clients),
                    "timestamp": buf[0]["ts"],
                    "ts_start_ms": buf[0]["ts"],
                    "ts_end_ms": buf[-1]["ts"],
                    "label": label,
                    "attack_type": attack_type,
                    "n_messages": len(buf),
                }
                rec.update(dict(zip(FEATURE_NAMES, vec)))
                windows.append(rec)
                wid += 1
                buf = []
    stats["windows"] = len(windows)
    return windows, stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=RAW_CSV)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    all_windows: list[dict] = []
    stats = []
    for fname, label, attack_type, scenario in SOURCES:
        p = args.raw_dir / fname
        if not p.exists():
            raise SystemExit(f"falta {p}")
        ws, st = process_file(p, label, attack_type, scenario)
        all_windows.extend(ws)
        stats.append(st)
        print(f"{fname}: filas={st['total_rows']} mqtt={st['mqtt_rows']} ventanas={st['windows']}")

    df = pd.DataFrame(all_windows)
    cols = ["window_id", "capture_id", "scenario_id", "client_id", "n_clients",
            "timestamp", "ts_start_ms", "ts_end_ms", "label", "attack_type",
            "n_messages", *FEATURE_NAMES]
    df = df[cols]
    out_csv = args.out_dir / "mqttset_windows.csv"
    df.to_csv(out_csv, index=False)
    meta = {
        "source": "MQTTset (Kaggle cnrieiit/mqttset; DOI 10.3390/s20226578)",
        "window_size": WINDOW_SIZE,
        "stride": WINDOW_SIZE,
        "overlap": False,
        "files": stats,
        "total_windows": int(len(df)),
        "benign_windows": int((df["label"] == 0).sum()),
        "attack_windows": int((df["label"] == 1).sum()),
        "attack_type_counts": {str(k): int(v) for k, v in df["attack_type"].value_counts().items()},
    }
    (args.out_dir / "mqttset_windows_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
