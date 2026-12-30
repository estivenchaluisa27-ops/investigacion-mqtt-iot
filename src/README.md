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

## Bloque A: MQTTset, AE-MQTT y comparaciones (2026-12-30, revisión 1-5)

Sistema: **MQTT-STF** (`Semantic TinyML Federated`).
Modelo principal: **AE-MQTT** (autoencoder denso `12->32->16->8->16->32->12`,
ReLU en codificador, salida **linear** por defecto; comparación `tanh` en
`out/ae_activation_comparison.csv`; entrenado solo con trafico benigno;
score = error cuadratico de reconstruccion; umbrales `tau_k` p95 y p99 de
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

### Splits anti-fuga y auditoría del purge (`out/split_summary.csv`, `out/split_audit.json`)

| Esquema | train | val | test |
|---|---:|---:|---:|
| Temporal con purge (70/15/15; 50 ventanas por frontera) | 43 715 (1 114 ataques) | 9 367 (0 ataques) | 9 269 (63 ataques: malformed, bruteforce) |
| Agrupado por dia/captura | 49 020 (49 ataques: bruteforce, slowite) | 8 754 (5 flood) | 4 677 (1 123 ataques: malaria, malformed) |

Auditoría del purge temporal: `43 715 + 9 367 + 9 269 = 62 351`, frente a
62 451 totales; las **100 ventanas faltantes** son exactamente 50 descartadas
en `train-val` (`legitimate_1w:42601..42650`) y 50 en `val-test`
(`legitimate_1w:52018..52067`), con **0 ventanas de ataque** entre ellas. El
split agrupado no descarta ventanas y no tiene solapamiento de grupos.

No se uso split aleatorio a nivel de fila. El split temporal deja el ataque
`malaria` en train y solo `malformed`/`bruteforce` en test; el split agrupado
pone capturas de ataque completas en un solo lado para probar generalizacion.

### Metricas reales (3 semillas 42/43/44; media; `out/baseline_metrics.csv`)

| Split | Modelo | Umbral | Bal. acc | Macro-F1 | PR-AUC | FPR | Recall ataque |
|---|---|---|---:|---:|---:|---:|---:|
| temporal | **AE-MQTT** | p95 | 0.9752 | 0.5955 | 1.0000 | 0.0496 | 1.0000 |
| temporal | **AE-MQTT** | p99 | 0.9948 | 0.7822 | 1.0000 | 0.0104 | 1.0000 |
| temporal | MLP | 0.5 | 0.8148 | 0.8781 | 0.8808 | 0.0000 | 0.6296 |
| temporal | RandomForest | 0.5 | 0.8571 | 0.9161 | 1.0000 | 0.0000 | 0.7143 |
| temporal | Mahalanobis | p95 | 0.9753 | 0.5960 | 1.0000 | 0.0493 | 1.0000 |
| temporal | Mahalanobis | p99 | 0.9959 | 0.8098 | 1.0000 | 0.0083 | 1.0000 |
| temporal | PCA | p95 | 0.9754 | 0.5962 | 1.0000 | 0.0492 | 1.0000 |
| temporal | PCA | p99 | 0.9951 | 0.7878 | 1.0000 | 0.0099 | 1.0000 |
| temporal | IsolationForest | p95 | 0.9744 | 0.5924 | 0.3659 | 0.0512 | 1.0000 |
| temporal | IsolationForest | p99 | 0.8206 | 0.7098 | 0.3659 | 0.0096 | 0.6508 |
| grouped | **AE-MQTT** | p95 | 0.9753 | 0.9512 | 1.0000 | 0.0493 | 1.0000 |
| grouped | **AE-MQTT** | p99 | 0.9953 | 0.9903 | 1.0000 | 0.0094 | 1.0000 |
| grouped | MLP | 0.5 | 0.5015 | 0.4349 | 0.2396 | 0.0000 | 0.0030 |
| grouped | RandomForest | 0.5 | 0.9898 | 0.9932 | 1.0000 | 0.0000 | 0.9795 |
| grouped | Mahalanobis | p95 | 0.9751 | 0.9507 | 1.0000 | 0.0498 | 1.0000 |
| grouped | Mahalanobis | p99 | 0.9951 | 0.9899 | 1.0000 | 0.0098 | 1.0000 |
| grouped | PCA | p95 | 0.9744 | 0.9494 | 1.0000 | 0.0512 | 1.0000 |
| grouped | PCA | p99 | 0.9954 | 0.9904 | 1.0000 | 0.0093 | 1.0000 |
| grouped | IsolationForest | p95 | 0.9746 | 0.9498 | 0.9996 | 0.0507 | 1.0000 |
| grouped | IsolationForest | p99 | 0.9945 | 0.9887 | 0.9996 | 0.0110 | 1.0000 |

Precisión de ataque: temporal p95 AE 0.121 (p99 0.398); grouped p95 AE 0.865
(p99 0.971). El macro-F1 bajo temporal se explica por la prevalencia (63
ataques frente a 9 206 benignos), no por el ranking (PR-AUC 1.0).

### MLP: diagnóstico

`out/mlp_debug.json`: en grouped, el MLP alcanza AUC de entrenamiento 1.0
pero AUC de validación 0.5 en 2 de 3 semillas; se probaron `class_weight`
(1/10/50/100), 120 épocas y monitores `val_loss`/`val_auc` sin mejorar. No es
un error de implementación: con solo 49 ataques de `bruteforce`/`slowite` en
train, el MLP memoriza esas dos familias y no generaliza a `malaria`/`malformed`
del test; Random Forest sí lo logra con las mismas features.

### Ablación de características (`out/feature_ablation.csv`)

- **Una característica sola** con Mahalanobis 1D: `topic_len_mean` (temporal
  0.9745, grouped 0.9745) y `payload_len_std` (grouped 0.9747) alcanzan casi
  el rendimiento del modelo completo; `payload_len_mean` (0.973), `publish_rate`
  (0.973), `inter_arrival_std_ms` (0.974) y `topic_entropy` (0.963) también.
  **Hay riesgo de atajo**: el largo del tópico y el payload separan ataques en
  MQTTset; debe discutirse como amenaza a la validez.
- **Drop-one con AE-MQTT** (3 semillas): quitar cualquier característica deja
  balanced accuracy ≈ 0.974–0.976 y PR-AUC 1.0; quitar `retain_ratio` no cambia
  nada (constante 0). El modelo no depende de una sola feature, pero tampoco
  aporta una señal que las features individuales no tengan.
- **Activación de salida** (`out/ae_activation_comparison.csv`): `linear`
  (temporal 0.9752/0.5955) vs `tanh` (0.9749/0.5941); grouped casi idéntico.
  Se mantiene `linear` por ser coherente con entradas estandarizadas.

### Comandos Bloque A

```powershell
.\.venv\Scripts\python.exe -m src.prepare_mqttset
.\.venv\Scripts\python.exe -m src.baseline
.\.venv\Scripts\python.exe -m unittest discover -s tests -t .
```

Artefactos: `data/processed/mqttset_windows.csv` (ignorado), manifiestos
`splits_*.json`, `out/split_summary.csv`, `out/split_audit.json`,
`out/baseline_metrics.csv`, `out/baseline_metrics_summary.csv`,
`out/mlp_debug.json`, `out/feature_ablation.csv`,
`out/ae_activation_comparison.csv`, `models/AE_MQTT_fp32.keras` y
`models/AE_MQTT_scaler.json`.

## M4: cuantizacion INT8 y TFLM (2026-12-30)

- `src/quantize.py` convierte `models/AE_MQTT_fp32.keras` a `models/AE_MQTT_int8.tflite`
  con cuantizacion post-entrenamiento INT8 (dataset representativo: 1000 ventanas
  benignas del split agrupado). Resultado: **9 056 B** (FP32 Keras 66 694 B),
  **2 164 parametros**, 6 ops `FULLY_CONNECTED`.
- Cuantizacion: input int8 `scale=0.0307982843`, `zero_point=-6`;
  output int8 `scale=0.0314015038`, `zero_point=-8`.
- Metricas host (`out/int8_metrics.csv`, `out/int8_compare.json`):
  - p95: FP32 bal_acc 0.9740, FPR 0.0521, precision ataque 0.8586;
    INT8 bal_acc 0.9755, FPR 0.0490, precision ataque 0.8658.
  - p99: FP32 e INT8 bal_acc 0.9962, FPR 0.0076, precision ataque 0.9765.
  - La diferencia maxima de score se debe a valores atipicos del test;
    la mediana de diferencia absoluta es pequena (ver JSON).
- Firmware: `firmware/main/inference.cc` usa `esp-tflite-micro` con
  `MicroMutableOpResolver<1>` (`AddFullyConnected`), arena de 8 192 B
  (2 108 B usados), entrada/salida int8 con `scale`/`zero_point` y umbral
  p95 `0.0125801152`. `src/export_tflm.py` genera `model_data.c/.h`.
- Evidencia en placa COM3: `TFLM listo: arena_usada=2108 B de 8192 B`;
  vector dorado `score=0.00026063` vs host `0.00026329`; inferencia
  `infer_us=394` (~0.39 ms) en una muestra.

## Simulacion federada no-IID (`src/fl_sim.py`, 2026-12-30)

- Particion no-IID por dia/captura (`out/fl_partition.json`), `K_FL=5`
  principal y `K_FL=3` ablacion; 3 semillas (42, 43, 44); 20 rondas.
- Metodos: centralizado, local-only, FedAvg + `tau_k` local p95 y
  FedProx (`mu=0.01`) + `tau_k` local p95.
- Resultados (`out/fl_metrics.csv`, medias):
  - Centralizado: bal_acc 0.9764, macro-F1 0.9532, FPR 0.0472.
  - K_FL=5: local-only 0.9761/0.9527/0.0477; FedAvg 0.9752/0.9510/0.0495;
    FedProx 0.9758/0.9519/0.0485.
  - K_FL=3: local-only 0.9757/0.9518/0.0487; FedAvg 0.9755/0.9515/0.0490;
    FedProx 0.9761/0.9526/0.0478.
- Conclusion preliminar: con MQTTset, local-only/FedAvg/FedProx quedan
  practicamente empatados con el centralizado; no hay evidencia de mejora
  por federacion. La simulacion se ejecuto con procesos Python locales
  (no contenedores Docker), desviacion documentada.

## Fase 0: auditoria de validez y atajos (2026-12-30)

Scripts nuevos: `src/validity_audit.py` y `src/shortcut_audit.py` (con tests
`tests/test_validity_audit.py` y `tests/test_shortcut_audit.py`; suite total
**31 tests OK**). Criterio de reutilizacion: no se reentrena nada en
`shortcut_audit.py`; `validity_audit.py` entrena los 6 modelos con la misma
particion y semillas de `baseline.py` y guarda los scores para reanalizar con
`--reuse-scores`.

```powershell
.\.venv\Scripts\python.exe -m src.validity_audit
.\.venv\Scripts\python.exe -m src.validity_audit --reuse-scores
.\.venv\Scripts\python.exe -m src.shortcut_audit
```

### 1. Validez, saturacion e igualdad a igual FPR (`out/validity_*`)

- **Threshold-free (test, media 3 semillas)**: AE-MQTT ROC-AUC 1.0000,
  PR-AUC 1.0000, mejor balanced accuracy 1.0000, recall a FPR 1 % = 1.0 y a
  FPR 5 % = 1.0, tanto temporal como agrupado. RandomForest, Mahalanobis y
  PCA empatan en ranking perfecto (ROC-AUC 1.0; recall 1.0 a FPR 1/5 %).
  Isolation Forest: ROC-AUC 0.9999/0.9903 agrupado/temporal, pero recall a
  FPR 1 % temporal solo 0.6508. MLP temporal ROC-AUC 0.8870 (recall 0.878 a
  FPR 1 %); agrupado ROC-AUC 0.0033 (invertido).
- **A igual FPR** (umbral sobre benignos de test, consciente de empates):
  AE-MQTT, Mahalanobis y PCA son indistinguibles: temporal bal. acc 0.9950
  (FPR 1 %) y 0.9750 (FPR 5 %); agrupado 0.9951 y 0.9751. RandomForest
  alcanza recall 1.0 con FPR realizado 0.0000 (sus probabilidades benignas
  son 0.0 y se separa con umbral minimo > 0).
- **Saturacion del umbral AE-MQTT**: el umbral p95/p99 de validacion benigna
  transfiere casi exacto al test (FPR nominal 5.0/1.0 % -> 4.96/1.04 %
  temporal y 4.93/0.94 % agrupado; KS val-test 0.0141/0.0110). El score de
  ataque minimo es **9.7e5x** (temporal p99) a **1.7e7x** (agrupado p95) el
  umbral; la mediana es 3.6e6x a 7.4e8x; **100 %** de las ventanas de ataque
  superan el maximo benigno de test; fraccion de meseta de separacion
  0.0278 (temporal) / ~1e-5 (agrupado); benignos de validacion unicos
  0.9998 (sin empates masivos).
- **Por familia** (`out/validity_per_family.csv`): recall AE 1.0 en todas
  (temporal: malformed 34, bruteforce 29; agrupado: malaria 1089,
  malformed 34); mediana de score/umbral 3.6e3x (bruteforce) a 9.0e8x
  (malaria).

### 2. Ablacion por grupos y regla simple (`out/shortcut_group_ablation.csv`, `out/shortcut_simple_rule.csv`)

- **Solo un grupo de features** (Mahalanobis benigno, p95): `topic` da
  bal. acc 0.9707 temporal / 0.9682 agrupado; `timing` 0.9748 / 0.9740;
  `payload` 0.9745 / 0.9731; AE completo 0.9752 / 0.9753. `drop_group` no
  baja el resultado de 0.9724–0.9753 en ningun caso. `protocol` solo
  degenera (FPR 100 %) porque `qos_mean` benigno es constante 0.
- **Regla simple de una feature** (direccion aprendida en train, umbral
  p95 benigno de validacion): `payload_len_mean > umbral` da temporal
  bal. acc **0.9739**, macro-F1 0.5906, FPR 0.0521, recall 1.0, ROC-AUC 1.0;
  agrupado **0.9747**, macro-F1 0.9499, FPR 0.0506, recall 1.0. Iguala al
  AE-MQTT a 4 decimales en balanced accuracy. `topic_len_mean` tambien
  funciona en agrupado (0.9570) pero no en temporal (0.7094) porque la
  direccion aprendida de malaria/slowite no transfiere a
  malformed/bruteforce. **Puerta 1 disparada: no se afirma superioridad del
  AE.**

### 3. Fuga clase-captura (`out/shortcut_capture_leakage.json`)

- Cada una de las 5 familias de ataque es **una sola captura**
  (malaria 1089 ventanas, malformed 34, bruteforce 29, slowite 20, flood 5);
  los benignos son una captura estacionaria de 8 dias.
- **Cero** ventanas de ataque caen dentro del rango temporal benigno; la
  separacion minima es 73.39 s (flood) y el resto 1.5e5–2.8e7 s. Ningun
  cliente de ataque coincide con los 5 clientes benignos.
- El **100 %** de las ventanas de ataque tiene al menos una feature fuera
  del rango benigno train p0.5–p99.5 (media 7.86–10.0 de 12 features fuera).
- Un RF con validacion cruzada identifica la **captura** con exactitud
  0.99997 y macro-F1 **0.9893** desde las 12 features; en cambio identifica
  el **dia benigno** con exactitud 0.131 y macro-F1 0.1247 (azar = 0.125).
  Deriva benigna maxima entre dias: 0.047 desviaciones y KS 0.0224.
- Distancia de centroides al centroide benigno (unidades estandar): dias
  benignos 0.01–0.05; capturas de ataque 147.6–27 764.7.

### 4. Solapamiento/stride y split aleatorio (`out/shortcut_overlap_stride.json`, `out/shortcut_leaky_split_demo.csv`)

- `stride=50`, `overlap=false` en `mqttset_windows_meta.json`; verificacion
  directa: 100 % de pares consecutivos por captura sin solape temporal
  (`time_disjoint_fraction=1.0`). Autocorrelacion lag-1 media absoluta 0.079
  (benigno 0.167; razon de muestras efectivas ~0.71 -> n efectivo menor que
  61 274).
- Demo de fuga: RF con split aleatorio estratificado 70/30 por
  label+familia da bal. acc 1.0000, macro-F1 1.0000, recall 1.0, FPR 0;
  el split agrupado da 0.9898 / 0.9932 / 0.9795 / 0. En este dataset el
  techo ya esta saturado, pero el split aleatorio elimina toda duda de
  memorizacion de captura.

### Artefactos Fase 0

`out/validity_threshold_free(.csv/_summary.csv)`,
`out/validity_saturation(.csv/_summary.csv)`,
`out/validity_per_family.csv`, `out/validity_equal_fpr(.csv/_summary.csv)`,
`out/validity_summary.json`, `out/validity_scores_{temporal,grouped}.csv.gz`,
`out/shortcut_group_ablation.csv`, `out/shortcut_simple_rule.csv`,
`out/shortcut_capture_leakage.json`, `out/shortcut_overlap_stride.json`,
`out/shortcut_leaky_split_demo.csv`, `out/shortcut_summary.json`.
