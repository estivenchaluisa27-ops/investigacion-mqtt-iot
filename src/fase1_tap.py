"""Tap TCP pasivo MQTT 3.1.1 para el piloto de Fase 1.

El testbed no tiene tshark/Npcap instalado ni permisos de administrador para
PktMon, asi que la captura de metadatos se hace con un proxy TCP transparente
(plano de captura). El cliente y el broker no se instrumentan: el tap solo lee
los bytes que pasan por el socket y reenvia los paquetes intactos.

Solo se registran metadatos (client_id, tipo de paquete, topic, qos, retain,
payload_len y timestamp). Nunca se guarda el payload de aplicacion.

Uso como modulo:
    from src.fase1_tap import MqttTapProxy
    tap = MqttTapProxy("127.0.0.1", 1884, "127.0.0.1", 11884, out_jsonl)
    tap.start()
    ...
    tap.stop()
"""
from __future__ import annotations

import json
import socket
import threading
import time
from pathlib import Path


def encode_remaining_length(length: int) -> bytes:
    if length < 0 or length > 268_435_455:
        raise ValueError("remaining length fuera de rango")
    out = bytearray()
    while True:
        byte = length % 128
        length //= 128
        if length > 0:
            byte |= 0x80
        out.append(byte)
        if length == 0:
            break
    return bytes(out)


def parse_remaining_length(data: bytes, pos: int) -> tuple[int, int] | None:
    """Devuelve (valor, siguiente_pos) o None si el varint esta incompleto."""
    multiplier = 1
    value = 0
    for i in range(4):
        if pos + i >= len(data):
            return None
        byte = data[pos + i]
        value += (byte & 0x7F) * multiplier
        if (byte & 0x80) == 0:
            return value, pos + i + 1
        multiplier *= 128
    raise ValueError("remaining length invalido")


def _read_utf8(payload: bytes, pos: int) -> tuple[str, int]:
    if pos + 2 > len(payload):
        raise ValueError("UTF-8 truncado")
    n = int.from_bytes(payload[pos:pos + 2], "big")
    pos += 2
    if pos + n > len(payload):
        raise ValueError("cadena UTF-8 truncada")
    return payload[pos:pos + n].decode("utf-8", errors="replace"), pos + n


def parse_connect_client_id(payload: bytes) -> str:
    pos = 0
    _proto, pos = _read_utf8(payload, pos)  # protocol name
    if pos + 4 > len(payload):
        raise ValueError("CONNECT truncado")
    _level = payload[pos]
    flags = payload[pos + 1]
    # _keepalive = payload[pos+2:pos+4]
    pos += 4
    if flags & 0x04:  # will flag: saltar will topic + will payload
        _will_topic, pos = _read_utf8(payload, pos)
        if pos + 2 > len(payload):
            raise ValueError("will payload truncado")
        wn = int.from_bytes(payload[pos:pos + 2], "big")
        pos += 2 + wn
    client_id, pos = _read_utf8(payload, pos)
    return client_id


def parse_publish(payload: bytes, flags: int) -> dict:
    dup = (flags >> 3) & 1
    qos = (flags >> 1) & 3
    retain = flags & 1
    topic, pos = _read_utf8(payload, 0)
    if qos > 0:
        if pos + 2 > len(payload):
            raise ValueError("PUBLISH truncado (packet id)")
        pos += 2
    payload_len = len(payload) - pos
    return {
        "topic": topic,
        "qos": qos,
        "retain": retain,
        "dup": dup,
        "payload_len": max(payload_len, 0),
    }


def parse_subscribe(payload: bytes) -> list[tuple[str, int]]:
    if len(payload) < 2:
        raise ValueError("SUBSCRIBE truncado")
    pos = 2  # packet identifier
    filters: list[tuple[str, int]] = []
    while pos < len(payload):
        topic, pos = _read_utf8(payload, pos)
        if pos >= len(payload):
            raise ValueError("SUBSCRIBE sin qos")
        qos = payload[pos] & 0x03
        pos += 1
        filters.append((topic, qos))
    if not filters:
        raise ValueError("SUBSCRIBE sin filtros")
    return filters


PACKET_TYPES = {
    1: "CONNECT", 2: "CONNACK", 3: "PUBLISH", 4: "PUBACK", 5: "PUBREC",
    6: "PUBREL", 7: "PUBCOMP", 8: "SUBSCRIBE", 9: "SUBACK", 10: "UNSUBSCRIBE",
    11: "UNSUBACK", 12: "PINGREQ", 13: "PINGRESP", 14: "DISCONNECT", 15: "AUTH",
}


def parse_packet(packet: bytes) -> dict:
    """Parsea un paquete MQTT completo (fixed header incluido)."""
    if len(packet) < 2:
        raise ValueError("paquete demasiado corto")
    first = packet[0]
    ptype = first >> 4
    flags = first & 0x0F
    parsed_rem = parse_remaining_length(packet, 1)
    if parsed_rem is None:
        raise ValueError("remaining length incompleto")
    rem_len, header_len = parsed_rem
    payload = packet[header_len:header_len + rem_len]
    if len(payload) != rem_len:
        raise ValueError("paquete MQTT incompleto")
    name = PACKET_TYPES.get(ptype, f"UNKNOWN_{ptype}")
    info: dict = {"packet_type": name, "flags": flags}
    if ptype == 1:
        info["client_id"] = parse_connect_client_id(payload)
    elif ptype == 3:
        info.update(parse_publish(payload, flags))
    elif ptype == 8:
        info["topics"] = parse_subscribe(payload)
    return info


class MqttTapProxy:
    """Proxy TCP transparente que registra metadatos de paquetes cliente->broker."""

    def __init__(self, listen_host: str, listen_port: int, target_host: str,
                 target_port: int, log_path: Path) -> None:
        self.listen_host = listen_host
        self.listen_port = listen_port
        self.target_host = target_host
        self.target_port = target_port
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fh = self.log_path.open("w", encoding="utf-8")
        self._lock = threading.Lock()
        self._seq = 0
        self._stop = threading.Event()
        self._server: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self.errors: list[str] = []

    def _record(self, record: dict) -> None:
        with self._lock:
            self._seq += 1
            record = {"seq": self._seq, **record}
            self._log_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._log_fh.flush()

    def _handle_client(self, client_sock: socket.socket, peer: tuple[str, int]) -> None:
        upstream = None
        try:
            upstream = socket.create_connection((self.target_host, self.target_port), timeout=5)
            upstream.settimeout(None)
            state = {"client_id": None, "peer": f"{peer[0]}:{peer[1]}"}
            t1 = threading.Thread(target=self._pump, args=(client_sock, upstream, True, state),
                                  daemon=True)
            t2 = threading.Thread(target=self._pump, args=(upstream, client_sock, False, state),
                                  daemon=True)
            t1.start()
            t2.start()
            t1.join()
            t2.join()
        except Exception as exc:  # pragma: no cover - fallo de red del piloto
            with self._lock:
                self.errors.append(f"{peer}: {exc}")
        finally:
            for sock in (client_sock, upstream):
                try:
                    if sock is not None:
                        sock.close()
                except OSError:
                    pass

    def _pump(self, src: socket.socket, dst: socket.socket, c2b: bool,
              state: dict) -> None:
        buf = bytearray()
        try:
            while not self._stop.is_set():
                try:
                    data = src.recv(65536)
                except socket.timeout:
                    continue
                except OSError:
                    break
                if not data:
                    break
                if not c2b:
                    dst.sendall(data)
                    continue
                buf.extend(data)
                while True:
                    if len(buf) < 2:
                        break
                    parsed = parse_remaining_length(bytes(buf), 1)
                    if parsed is None:
                        break
                    rem_len, header_len = parsed
                    total = header_len + rem_len
                    if len(buf) < total:
                        break
                    packet = bytes(buf[:total])
                    del buf[:total]
                    ts_ns = time.time_ns()
                    try:
                        info = parse_packet(packet)
                    except Exception as exc:  # pragma: no cover
                        with self._lock:
                            self.errors.append(f"parse: {exc}")
                        dst.sendall(packet)
                        continue
                    if info["packet_type"] == "CONNECT":
                        state["client_id"] = info.get("client_id")
                    rec = {
                        "ts_ns": ts_ns,
                        "ts_ms": ts_ns // 1_000_000,
                        "client_id": state["client_id"],
                        "peer": state["peer"],
                        "direction": "c2b",
                    }
                    rec.update(info)
                    if info["packet_type"] in ("PUBLISH", "SUBSCRIBE", "CONNECT",
                                               "DISCONNECT", "UNSUBSCRIBE"):
                        self._record(rec)
                    dst.sendall(packet)
        except OSError:
            pass
        finally:
            try:
                dst.shutdown(socket.SHUT_WR)
            except OSError:
                pass

    def start(self) -> None:
        self._server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server.bind((self.listen_host, self.listen_port))
        self._server.listen(64)
        self._server.settimeout(0.2)
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()

    def _accept_loop(self) -> None:
        assert self._server is not None
        while not self._stop.is_set():
            try:
                client_sock, peer = self._server.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle_client, args=(client_sock, peer),
                             daemon=True).start()

    def stop(self) -> None:
        self._stop.set()
        if self._server is not None:
            try:
                self._server.close()
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=2)
        with self._lock:
            try:
                self._log_fh.close()
            except OSError:
                pass
