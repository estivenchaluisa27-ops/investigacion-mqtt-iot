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

## Bloque A: MQTTset, AE-MQTT y comparaciones (2026-12-30)

Sistema: **MQTT-STF** (`Semantic TinyML Federated`).
Modelo principal: **AE-MQTT** (autoencoder denso `12->32->16->8->16->32->12`,
ReLU en codificador, `tanh` en salida, entrenado solo con trafico benigno;
score = error cuadratico de reconstruccion; umbral `tau_k` = percentil 95 de
validacion benigna).

### Datos

- Fuente: **MQTTset** (Kaggle `cnrieiit/mqttset`; Vaccari et al., Sensors
  2020, DOI `10.3390/s20226578`, licencia Apache-2.0).
- Descarga reproducible (879 MB zip): `data/raw/mqttset.zip`; CSV extraidos
  en `data/raw/Data/CSV/` (ignorados por git).
- Ventanas **no solapadas de 50 mensajes** (`stride=50`) por captura:
  **62 451** ventanas (61 274 benignas, 1 177 de ataque).
- Mapeo al sobre MQTT-STF (documentado en `prepare_mqttset.py`):
  solo `tcp.dstport == 1883`; `msgtype` 3/8/1/2/14 -> `publish`/`subscribe`/
  `connect`/`connect`/`disconnect`; otros msgtypes no caben en el contrato de
  5 eventos y se omiten; topic vacio de control -> `_session`;
  `payload_len = mqtt.len`; `source_client = mqtt.clientid` o `ip.src`.
  `retain_ratio` queda en 0 en este subconjunto (el campo retain no aparece
  en los mensajes cliente->broker usados); se documenta como limitacion.

### Splits anti-fuga (`out/split_summary.csv`)

| Esquema | train | val | test |
|---|---:|---:|---:|
| Temporal con purge (70/15/15; 50 ventanas por frontera) | 43 715 (1 114 ataques) | 9 367 (0 ataques) | 9 269 (63 ataques: malformed, bruteforce) |
| Agrupado por dia/captura | 49 020 (49 ataques: bruteforce, slowite) | 8 754 (5 flood) | 4 677 (1 123 ataques: malaria, malformed) |

No se uso split aleatorio a nivel de fila. El split temporal deja el ataque
`malaria` en train y solo `malformed`/`bruteforce` en test; el split agrupado
pone capturas de ataque completas en un solo lado para probar generalizacion.

### Metricas reales (3 semillas 42/43/44; media; detalle en `out/baseline_metrics.csv`)

| Split | Modelo | Balanced acc | Macro-F1 | PR-AUC | FPR | Recall ataque |
|---|---|---:|---:|---:|---:|---:|
| temporal | **AE-MQTT** | 0.9749 | 0.5941 | 1.0000 | 0.0503 | 1.0000 |
| temporal | MLP | 0.8492 | 0.9032 | 0.8633 | 0.0000 | 0.6984 |
| temporal | RandomForest | 0.8571 | 0.9161 | 1.0000 | 0.0000 | 0.7143 |
| temporal | Mahalanobis | 0.9753 | 0.5960 | 1.0000 | 0.0493 | 1.0000 |
| temporal | PCA | 0.9754 | 0.5962 | 1.0000 | 0.0492 | 1.0000 |
| grouped | **AE-MQTT** | 0.9755 | 0.9515 | 1.0000 | 0.0490 | 1.0000 |
| grouped | MLP | 0.5030 | 0.4380 | 0.2385 | 0.0000 | 0.0059 |
| grouped | RandomForest | 0.9898 | 0.9932 | 1.0000 | 0.0000 | 0.9795 |
| grouped | Mahalanobis | 0.9751 | 0.9507 | 1.0000 | 0.0498 | 1.0000 |
| grouped | PCA | 0.9744 | 0.9494 | 1.0000 | 0.0512 | 1.0000 |

Observaciones honestas: el autoencoder y los baselines estadisticos usan
umbral p95 de benignos (FPR ~5 %); el MLP agrupado falla porque en train solo
vio 49 ventanas de bruteforce/slowite y test tiene malaria/malformed no
vistas; RF aprovecha las features directas; el macro-F1 bajo en temporal se
debe a la enorme proporcion de benignos (9 206 vs 63 ataques). No se
inventaron valores: todo sale de ejecutar `src/prepare_mqttset.py` y
`src/baseline.py` sobre los CSV reales.

### Comandos Bloque A

```powershell
.\.venv\Scripts\python.exe -m src.prepare_mqttset
.\.venv\Scripts\python.exe -m src.baseline
.\.venv\Scripts\python.exe -m unittest discover -s tests -t .
```

Artefactos: `data/processed/mqttset_windows.csv` (ignorado), manifiestos
`splits_*.json`, `out/split_summary.csv`, `out/baseline_metrics.csv`,
`out/baseline_metrics_summary.csv`, `models/AE_MQTT_fp32.keras` y
`models/AE_MQTT_scaler.json`.
