"""Contrato del sobre MQTT y extracion de las d=12 caracteristicas.

Este modulo es la referencia en Python del pipeline que luego se implementa
en el firmware de la ESP32-S3 (hito M3). Cualquier formula que cambie aqui
debe cambiar identica en `firmware/main/main.c` y en los tests.

Sobre MQTT (JSON publicado en `mirror/<node>/#`):
    {
      "source_client": "sensor_temp",
      "topic": "lab/temp",
      "qos": 0,
      "retain": 0,
      "payload_len": 24,
      "ts": 1767100000123,
      "session_event": "publish"
    }

Reglas del contrato:
- `ts` es el instante en milisegundos (reloj del gateway, monotonicamente
  no decreciente dentro de una ventana).
- `session_event` in {"publish", "subscribe", "connect", "disconnect",
  "auth_fail"}.
- No se transporta ni se almacena el payload de aplicacion: solo
  `payload_len`.

Las 12 caracteristicas se calculan sobre una ventana deslizante de
W = 50 sobres. El orden de `FEATURE_NAMES` es el orden del vector y queda
congelado.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

WINDOW_SIZE = 50
MAX_TOPIC_BYTES = 63  # mismo limite que el buffer del firmware (64 bytes con NUL)

FEATURE_NAMES: tuple[str, ...] = (
    "publish_rate",         # 1  PUBLISH/ventana / duracion (s)
    "subscribe_rate",       # 2  SUBSCRIBE/ventana / duracion (s)
    "inter_arrival_mean_ms",  # 3  media de intervalos entre sobres (ms)
    "inter_arrival_std_ms",   # 4  desviacion estandar (poblacion) de intervalos
    "topic_len_mean",       # 5  longitud media del topico (bytes UTF-8)
    "topic_depth_mean",     # 6  profundidad media: 1 + numero de '/'
    "distinct_topics",      # 7  numero de topicos distintos
    "topic_entropy",        # 8  entropia Shannon en bits de la distribucion de topicos
    "qos_mean",             # 9  QoS medio (0, 1 o 2)
    "retain_ratio",         # 10 proporcion de mensajes con retain=1
    "payload_len_mean",     # 11 longitud media del payload (bytes)
    "payload_len_std",      # 12 desviacion estandar (poblacion) de payload_len
)

assert len(FEATURE_NAMES) == 12

REQUIRED_FIELDS: tuple[str, ...] = (
    "source_client",
    "topic",
    "qos",
    "retain",
    "payload_len",
    "ts",
    "session_event",
)

SESSION_EVENTS = frozenset({"publish", "subscribe", "connect", "disconnect", "auth_fail"})


@dataclass(frozen=True, slots=True)
class Envelope:
    """Sobre de metadatos MQTT validado."""

    source_client: str
    topic: str
    qos: int
    retain: int
    payload_len: int
    ts: float
    session_event: str


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def parse_envelope(raw: Mapping[str, Any] | Envelope) -> Envelope:
    """Valida un diccionario JSON y devuelve un Envelope."""
    if isinstance(raw, Envelope):
        return raw
    if not isinstance(raw, Mapping):
        raise ValueError("el sobre debe ser un objeto JSON")

    missing = [k for k in REQUIRED_FIELDS if k not in raw]
    if missing:
        raise ValueError(f"faltan campos en el sobre: {missing}")

    source_client = raw["source_client"]
    topic = raw["topic"]
    qos = raw["qos"]
    retain = raw["retain"]
    payload_len = raw["payload_len"]
    ts = raw["ts"]
    session_event = raw["session_event"]

    if not isinstance(source_client, str) or not source_client.strip():
        raise ValueError("source_client debe ser texto no vacio")
    if not isinstance(topic, str) or not topic.strip():
        raise ValueError("topic debe ser texto no vacio")
    if len(topic.encode("utf-8")) > MAX_TOPIC_BYTES:
        raise ValueError(f"topic excede {MAX_TOPIC_BYTES} bytes UTF-8")
    if not _is_int(qos) or not (0 <= qos <= 2):
        raise ValueError("qos debe ser entero 0, 1 o 2")
    if not _is_int(retain) or retain not in (0, 1):
        raise ValueError("retain debe ser 0 o 1")
    if not _is_int(payload_len) or payload_len < 0:
        raise ValueError("payload_len debe ser entero >= 0")
    if isinstance(ts, bool) or not isinstance(ts, (int, float)) or not math.isfinite(ts) or ts < 0:
        raise ValueError("ts debe ser numero finito >= 0 (milisegundos)")
    if session_event not in SESSION_EVENTS:
        raise ValueError(f"session_event invalido: {session_event!r}")

    return Envelope(
        source_client=source_client,
        topic=topic,
        qos=int(qos),
        retain=int(retain),
        payload_len=int(payload_len),
        ts=float(ts),
        session_event=str(session_event),
    )


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _pstdev(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    m = _mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / len(values))


def compute_features(envelopes: Sequence[Envelope]) -> list[float]:
    """Calcula las 12 caracteristicas sobre una secuencia de sobres.

    La secuencia debe tener al menos 1 sobre y `ts` monotonicamente no
    decreciente. El resultado sigue exactamente el orden de FEATURE_NAMES.
    """
    n = len(envelopes)
    if n == 0:
        raise ValueError("la ventana esta vacia")

    ts_values = [float(e.ts) for e in envelopes]
    for i in range(1, n):
        if ts_values[i] < ts_values[i - 1]:
            raise ValueError("ts debe ser monotonicamente no decreciente en la ventana")

    span_ms = ts_values[-1] - ts_values[0]
    if span_ms < 1.0:
        span_ms = 1.0  # evita division por cero; mismo criterio en firmware
    span_s = span_ms / 1000.0

    n_publish = sum(1 for e in envelopes if e.session_event == "publish")
    n_subscribe = sum(1 for e in envelopes if e.session_event == "subscribe")
    publish_rate = n_publish / span_s
    subscribe_rate = n_subscribe / span_s

    diffs = [ts_values[i] - ts_values[i - 1] for i in range(1, n)]
    inter_arrival_mean_ms = _mean(diffs)
    inter_arrival_std_ms = _pstdev(diffs)

    topic_bytes = [len(e.topic.encode("utf-8")) for e in envelopes]
    topic_depth = [1 + e.topic.count("/") for e in envelopes]
    topics = [e.topic for e in envelopes]
    distinct_topics = float(len(set(topics)))
    counts = Counter(topics)
    topic_entropy = -sum((c / n) * math.log2(c / n) for c in counts.values())

    qos_mean = _mean([float(e.qos) for e in envelopes])
    retain_ratio = sum(1 for e in envelopes if e.retain == 1) / n

    payload_lens = [float(e.payload_len) for e in envelopes]
    payload_len_mean = _mean(payload_lens)
    payload_len_std = _pstdev(payload_lens)

    return [
        publish_rate,
        subscribe_rate,
        inter_arrival_mean_ms,
        inter_arrival_std_ms,
        _mean(topic_bytes),
        _mean(topic_depth),
        distinct_topics,
        topic_entropy,
        qos_mean,
        retain_ratio,
        payload_len_mean,
        payload_len_std,
    ]


class SlidingWindowFeatures:
    """Ventana deslizante de W sobres; emite un vector cuando esta llena."""

    def __init__(self, window_size: int = WINDOW_SIZE) -> None:
        if not _is_int(window_size) or window_size < 1:
            raise ValueError("window_size debe ser entero >= 1")
        self.window_size = window_size
        self._window: deque[Envelope] = deque(maxlen=window_size)

    @property
    def window(self) -> tuple[Envelope, ...]:
        return tuple(self._window)

    def push(self, raw: Mapping[str, Any] | Envelope) -> list[float] | None:
        """Agrega un sobre; devuelve el vector si la ventana ya tiene W sobres."""
        env = parse_envelope(raw)
        if self._window and env.ts < self._window[-1].ts:
            raise ValueError("ts no monotonicamente creciente en la llegada")
        self._window.append(env)
        if len(self._window) < self.window_size:
            return None
        return compute_features(self._window)


def features_to_dict(vector: Sequence[float]) -> dict[str, float]:
    if len(vector) != len(FEATURE_NAMES):
        raise ValueError(f"se esperaban {len(FEATURE_NAMES)} valores, llegaron {len(vector)}")
    return dict(zip(FEATURE_NAMES, (float(v) for v in vector)))


__all__ = [
    "WINDOW_SIZE",
    "MAX_TOPIC_BYTES",
    "FEATURE_NAMES",
    "REQUIRED_FIELDS",
    "SESSION_EVENTS",
    "Envelope",
    "parse_envelope",
    "compute_features",
    "SlidingWindowFeatures",
    "features_to_dict",
]
