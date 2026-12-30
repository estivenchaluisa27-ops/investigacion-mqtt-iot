# Pipeline Python (fase A1)

Esta carpeta contiene el contrato de datos MQTT y el calculo de las 12
caracteristicas de la ventana `W=50`. La misma formula esta implementada en
`firmware/main/features.c` para la ESP32-S3.

## Sobre MQTT (un mensaje = un sobre JSON)

El gateway publica en `mirror/<node>/#` un objeto JSON plano con 7 campos:

| Campo | Tipo | Regla |
|---|---|---|
| `source_client` | string | no vacio (quien origino el mensaje) |
| `topic` | string | no vacio, 1..63 bytes UTF-8 |
| `qos` | int | 0, 1 o 2 |
| `retain` | int | 0 o 1 |
| `payload_len` | int | >= 0 (tamano, no contenido) |
| `ts` | number | milisegundos, >= 0, no decreciente |
| `session_event` | string | `publish`, `subscribe`, `connect`, `disconnect`, `auth_fail` |

No se almacena el payload: solo su longitud. `source_client` no se usa en las
caracteristicas (solo como metadato del gateway); puede usarse despues para
agrupar por cliente en la particion anti-fuga.

## Vector de 12 caracteristicas (`FEATURE_NAMES`, orden fijo)

1. `publish_rate`: PUBLISH por segundo (`n_publish / span_s`).
2. `subscribe_rate`: SUBSCRIBE por segundo.
3. `inter_arrival_mean_ms`: media de diferencias de `ts` entre sobres consecutivos.
4. `inter_arrival_std_ms`: desviacion estandar poblacional de esas diferencias.
5. `topic_len_mean`: media de bytes UTF-8 del topic.
6. `topic_depth_mean`: media de `1 + topic.count('/')`.
7. `distinct_topics`: cantidad de topics distintos.
8. `topic_entropy`: entropia de Shannon (base 2) de la distribucion de topics.
9. `qos_mean`: media de QoS.
10. `retain_ratio`: proporcion con `retain == 1`.
11. `payload_len_mean`: media de `payload_len`.
12. `payload_len_std`: desviacion estandar poblacional de `payload_len`.

`span_ms = ts_ultimo - ts_primero`, acotado a minimo 1 ms para evitar division
por cero. El firmware usa las mismas formulas y el mismo orden.

## Comandos

```powershell
# tests del contrato y de las features (12 tests)
.\.venv\Scripts\python.exe -m unittest discover -s tests -t . -v

# simular sobres (no publica)
.\.venv\Scripts\python.exe -m src.sim_envelopes --scenario normal --count 3 --dry-run

# publicar 50 sobres normales o de inundacion en mirror/node_1/sim
.\.venv\Scripts\python.exe -m src.sim_envelopes --scenario normal --count 50
.\.venv\Scripts\python.exe -m src.sim_envelopes --scenario flood --count 50
```

El simulador lee las credenciales `gw` de `firmware/secrets.local.json`
(fuera de git) y no las imprime.

## Evidencia de paridad firmware <-> Python (2026-12-30, placa real COM3)

- Escenario `normal` (50 sobres, intervalo 100 ms) y 51ro sobre:
  `FEAT_A pub=10.2041 sub=0.0000 ia_mean=100.0000 ia_std=0.0000 tlen=8.0000 tdepth=2.0000`
  y `FEAT_B ntop=1.0000 ent=0.0000 qos=0.0000 retain=0.0000 plen=24.0000 plen_std=0.0000`,
  identico al esperado de Python.
- Escenario `flood` (50 sobres, intervalo 20 ms):
  firmware `pub=45.9184 sub=5.1020 ia_mean=20.0000 ia_std=0.0000 tlen=9.0000 tdepth=3.0000`
  / `ntop=7.0000 ent=2.8057 qos=1.5000 retain=0.2000 plen=60.7800 plen_std=27.4060`;
  Python `... plen_std=27.4061` (diferencia 0.0001 por `float` vs `double`).
