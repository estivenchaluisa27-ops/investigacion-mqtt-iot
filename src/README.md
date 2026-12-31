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
  `payload_len` = bytes del payload de aplicacion: en PUBLISH,
  `max(mqtt.len - 2 - len(topic_crudo_utf8) - (2 si QoS > 0), 0)`;
  en eventos de control = 0. `source_client = mqtt.clientid` o `ip.src`.
  `retain_ratio` queda en 0 en este subconjunto (el campo retain no aparece
  en los mensajes cliente->broker usados); se documenta como limitacion.

### Correccion de `payload_len` (2026-12-30)

La version anterior usaba `payload_len = mqtt.len`, que en MQTTset/tshark es la
longitud restante MQTT (variable header + payload), no los bytes de payload de
aplicacion del contrato de `features.py`. `src/prepare_mqttset.py` ahora calcula
`max(mqtt.len - 2 - len(topic_crudo_utf8) - (2 si QoS > 0), 0)` para PUBLISH y
0 para eventos de control. Cambiaron las 62 451 ventanas en
`payload_len_mean` (max |delta| 70.02 bytes); medianas nuevas benigno/malaria/
malformed/flood = 1.36/99.52/1.84/2.44, bruteforce/slowite = 0.00. Evidencia:
`out/payloadlen_fix_audit.json`, `tests/test_prepare_mqttset.py`; baseline y
auditorias se regeneraron. Estado previo preservado en el tag
`pre-payloadlen-fix` (commit `95bac05`).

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
| temporal | **AE-MQTT** | p95 | 0.9745 | 0.5930 | 1.0000 | 0.0509 | 1.0000 |
| temporal | **AE-MQTT** | p99 | 0.9951 | 0.7909 | 1.0000 | 0.0097 | 1.0000 |
| temporal | MLP | 0.5 | 0.6720 | 0.7384 | 0.7951 | 0.0000 | 0.3439 |
| temporal | RandomForest | 0.5 | 0.7857 | 0.8629 | 0.9527 | 0.0000 | 0.5714 |
| temporal | Mahalanobis | p95 | 0.9744 | 0.5924 | 1.0000 | 0.0512 | 1.0000 |
| temporal | Mahalanobis | p99 | 0.9952 | 0.7906 | 1.0000 | 0.0097 | 1.0000 |
| temporal | PCA | p95 | 0.9753 | 0.5958 | 1.0000 | 0.0494 | 1.0000 |
| temporal | PCA | p99 | 0.9949 | 0.7851 | 1.0000 | 0.0101 | 1.0000 |
| temporal | IsolationForest | p95 | 0.9754 | 0.5962 | 0.4200 | 0.0492 | 1.0000 |
| temporal | IsolationForest | p99 | 0.9601 | 0.7600 | 0.4200 | 0.0110 | 0.9312 |
| grouped | **AE-MQTT** | p95 | 0.9754 | 0.9512 | 1.0000 | 0.0492 | 1.0000 |
| grouped | **AE-MQTT** | p99 | 0.9952 | 0.9901 | 1.0000 | 0.0096 | 1.0000 |
| grouped | MLP | 0.5 | 0.5003 | 0.4324 | 0.2376 | 0.0000 | 0.0006 |
| grouped | RandomForest | 0.5 | 0.9853 | 0.9902 | 1.0000 | 0.0000 | 0.9706 |
| grouped | Mahalanobis | p95 | 0.9730 | 0.9467 | 1.0000 | 0.0540 | 1.0000 |
| grouped | Mahalanobis | p99 | 0.9955 | 0.9907 | 1.0000 | 0.0090 | 1.0000 |
| grouped | PCA | p95 | 0.9744 | 0.9494 | 1.0000 | 0.0512 | 1.0000 |
| grouped | PCA | p99 | 0.9954 | 0.9904 | 1.0000 | 0.0093 | 1.0000 |
| grouped | IsolationForest | p95 | 0.9739 | 0.9484 | 0.9994 | 0.0522 | 1.0000 |
| grouped | IsolationForest | p99 | 0.9930 | 0.9883 | 0.9994 | 0.0101 | 1.0000 |

Estas cifras se recalcularon tras corregir `payload_len` (ver «Correccion de
`payload_len`»). Precisión de ataque: temporal p95 AE 0.119 (p99 0.416);
grouped p95 AE 0.865 (p99 0.971). El macro-F1 bajo temporal se explica por la
prevalencia (63 ataques frente a 9 206 benignos), no por el ranking (PR-AUC 1.0).
Los resultados anteriores al arreglo quedan archivados en el tag
`pre-payloadlen-fix` (commit `95bac05`) y no deben usarse.

### MLP: diagnóstico

`out/mlp_debug.json`: en grouped, el MLP alcanza AUC de entrenamiento 1.0
pero AUC de validación 0.5 en 2 de 3 semillas; se probaron `class_weight`
(1/10/50/100), 120 épocas y monitores `val_loss`/`val_auc` sin mejorar. No es
un error de implementación: con solo 49 ataques de `bruteforce`/`slowite` en
train, el MLP memoriza esas dos familias y no generaliza a `malaria`/`malformed`
del test; Random Forest sí lo logra con las mismas features.

### Ablación de características (`out/feature_ablation.csv`)

- **Una característica sola** con Mahalanobis 1D (p95): `topic_len_mean`
  alcanza 0.9745 en ambos splits; `payload_len_std` 0.9738 temporal / 0.9734
  agrupado; `payload_len_mean` 0.9727 / 0.9721; `inter_arrival_std_ms` 0.9668
  / 0.9739. A p99, `payload_len_mean` llega a 0.9946 / 0.9956. **Hay riesgo de
  atajo**: el largo del tópico y del payload separan ataques en MQTTset; debe
  discutirse como amenaza a la validez.
- **Drop-one con AE-MQTT** (3 semillas): quitar cualquier característica deja
  balanced accuracy 0.9719–0.9770 (temporal) y 0.9734–0.9775 (agrupado), con
  PR-AUC 1.0; quitar `retain_ratio` no cambia nada (constante 0). El modelo no
  depende de una sola feature, pero tampoco aporta una señal que las features
  individuales no tengan.
- **Activación de salida** (`out/ae_activation_comparison.csv`): `linear`
  (temporal bal. acc/macro-F1 0.9745/0.5930; agrupado 0.9754/0.9512) vs `tanh`
  (0.9751/0.5952; 0.9759/0.9523). La diferencia es ~0.0005–0.0006; se mantiene
  `linear` para no cambiar la especificación preregistrada.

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

## M4: cuantizacion INT8 y TFLM (2026-12-30, regenerado tras corregir `payload_len`)

- `src/quantize.py` convierte `models/AE_MQTT_fp32.keras` a `models/AE_MQTT_int8.tflite`
  con cuantizacion post-entrenamiento INT8 (dataset representativo: 1000 ventanas
  benignas del split agrupado). Resultado: **9 056 B** (FP32 Keras 66 694 B),
  **2 164 parametros**, 6 ops `FULLY_CONNECTED`.
- Cuantizacion: input int8 `scale=0.0315958634`, `zero_point=-3`;
  output int8 `scale=0.0317353606`, `zero_point=-6`.
- Metricas host (`out/int8_metrics.csv`, `out/int8_compare.json`):
  - p95: FP32 bal_acc 0.9745, FPR 0.0509, precision ataque 0.8612;
    INT8 bal_acc 0.9743, FPR 0.0515, precision ataque 0.8599.
  - p99: FP32 bal_acc 0.9947, FPR 0.0107, precision ataque 0.9673;
    INT8 bal_acc 0.9955, FPR 0.0090, precision ataque 0.9723.
  - Umbrales: FP32 p95/p99 0.000920/0.002777; INT8 0.004543/0.006941.
    Mediana de diferencia absoluta de score 0.00233; la diferencia maxima se
    debe a valores atipicos del test (ver JSON).
- Firmware: `firmware/main/inference.cc` usa `esp-tflite-micro` con
  `MicroMutableOpResolver<1>` (`AddFullyConnected`), arena de 8 192 B
  (2 108 B usados), entrada/salida int8 con `scale`/`zero_point` y umbral
  p95 **`0.00382812615`** (recalibrado con scores TFLM en placa).
  `src/export_tflm.py` genera `model_data.c/.h`.
- Evidencia en placa COM3 (build final, 2026-12-30): `TFLM listo: arena_usada=2108 B
  de 8192 B`; vector dorado **TFLM score 0.00346292** vs TFLite ~0.00453693;
  la diferencia se explica por 1 LSB en dos salidas INT8 (TFLM vs TFLite con
  XNNPACK; la salida TFLM queda por debajo del umbral benigno). Inferencia
  en vivo (60 sobres `normal` simulados): `infer_us` 387-401 us, mediana ~394 us
  (~0.39 ms; un pico aislado de 950 us por planificacion).

### Recalibracion del umbral p95 con TFLM en placa (2026-12-30)

- Modo reproducible: `firmware/main/CMakeLists.txt` compila `APP_TFLM_CALIB=1`
  solo si `$env:MQTTSTF_CALIB='1'`; ESE build lee por UART0 lineas de 12
  features escaladas, llama a `infer_score_scaled` y responde
  `SCORE <valor> <rc>`. El build normal no incluye el modo.
- `src/calibrate_tflm.py` reinicia la placa en ese modo, envia las **8 749**
  ventanas benignas de validacion del split agrupado (todas) y las **4 677**
  ventanas de test (3 554 benignas + 1 123 de ataque), guarda los scores
  reales y recalcula percentiles. Evidencia: `out/tflm_calibration.json`,
  `out/tflm_calibration_scores_val.csv`, `out/tflm_calibration_scores_test.csv`,
  `out/tflm_metrics.csv` (0 NaN; 8749 y 4677 filas unicas).
- Umbral TFLM placa: **p95 `0.00382812615`**, p99 `0.0069435211` (TFLite INT8
  previo: p95 `0.0045425161`, p99 `0.0069405618`; delta p95 -0.00071439).
  Distribucion val TFLM: min 0.0003254, mediana 0.0020400, max 0.4144337.
- Metricas test con scores TFLM de la misma placa:
  - p95: bal_acc 0.9734, macro-F1 0.9475, FPR 0.05318 (189 FP), recall 1.0,
    precision ataque 0.8559, TP 1123 / FN 0 / TN 3365.
  - p99: bal_acc 0.9956, macro-F1 0.9910, FPR 0.00872 (31 FP), recall 1.0,
    precision ataque 0.9731, TP 1123 / FN 0 / TN 3523.
- El umbral firmware de `firmware/main/main.c` se actualizo a
  `0.00382812615f`; el build normal se recompilo sin `APP_TFLM_CALIB` y se
  verifico en placa `M4 score=42308.843750 thr=0.003828 anomaly=1` con el
  sobre sintetico `normal` (score alto por sus features; el score minimo de
  ataque en test TFLM es 131.91655, muy por encima del umbral). Queda cerrado
  el caveat de calibracion.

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

## Fase 0: auditoria de validez y atajos (2026-12-30, datos con `payload_len` corregido)

Scripts nuevos: `src/validity_audit.py` y `src/shortcut_audit.py` (con tests
`tests/test_validity_audit.py`, `tests/test_shortcut_audit.py`,
`tests/test_prepare_mqttset.py` y `tests/test_calibrate_tflm.py`; suite total
**43 tests OK**). Criterio de
reutilizacion: no se reentrena nada en `shortcut_audit.py`; `validity_audit.py`
entrena los 6 modelos con la misma particion y semillas de `baseline.py` y
guarda los scores para reanalizar con `--reuse-scores`. Las cifras de esta
seccion sustituyen a las del estado `pre-payloadlen-fix` (`95bac05`).

```powershell
.\.venv\Scripts\python.exe -m src.validity_audit
.\.venv\Scripts\python.exe -m src.validity_audit --reuse-scores
.\.venv\Scripts\python.exe -m src.shortcut_audit
```

### 1. Validez, saturacion e igualdad a igual FPR (`out/validity_*`)

- **Threshold-free (test, media 3 semillas)**: AE-MQTT ROC-AUC 1.0000,
  PR-AUC 1.0000, mejor balanced accuracy 1.0000, recall a FPR 1 % = 1.0 y a
  FPR 5 % = 1.0, tanto temporal como agrupado. RandomForest: temporal
  ROC-AUC 0.9762 / PR-AUC 0.9527 / bal. acc 0.9762 (recall @FPR 1 % 0.9524);
  agrupado 1.0000/1.0000/1.0000. Mahalanobis y PCA empatan con AE en ranking
  perfecto (ROC-AUC 1.0; recall 1.0 a FPR 1/5 %). Isolation Forest:
  ROC-AUC temporal 0.9945 / PR-AUC 0.4200; agrupado 0.9998/0.9994;
  recall @FPR 1 % temporal 0.9312. MLP temporal ROC-AUC 0.8022 / PR-AUC
  0.7951; agrupado 0.0076/0.2376 (ranking invertido).
- **A igual FPR** (umbral sobre benignos de test, consciente de empates):
  AE-MQTT, Mahalanobis y PCA son indistinguibles: temporal bal. acc 0.9950
  (FPR 1 %) y 0.9750 (FPR 5 %); agrupado 0.9951 y 0.9751; recall 1.0.
  RandomForest agrupado recall 1.0 con FPR realizado 0.0000; temporal recall
  0.9524 con FPR realizado 0.0002 (bal. acc 0.9761). Isolation Forest
  temporal recall 0.9312/1.0 a FPR 1/5 %; agrupado 0.9961/1.0.
- **Saturacion del umbral AE-MQTT**: FPR nominal 5.0/1.0 % de validacion ->
  real en test 5.09/0.97 % (temporal) y 4.92/0.96 % (agrupado); KS val-test
  0.0085/0.0130; benignos de validacion unicos 0.9997/0.9998 (sin empates
  masivos). **100 %** de ventanas de ataque superan el maximo benigno de test.
  Score minimo de ataque / umbral: temporal p95 1.74e4x, p99 4.82e3x;
  agrupado p95 2.53e4x, p99 7.50e3x. Mediana ataque/umbral: temporal p95
  1.30e6x, p99 3.30e5x; agrupado p95 1.10e9x, p99 3.20e8x. Fraccion de meseta
  temporal 2.4e-4; agrupado ~1e-8.
- **Por familia** (`out/validity_per_family.csv`): recall AE 1.0 en todas
  (temporal: malformed 34, bruteforce 29; agrupado: malaria 1089,
  malformed 34).

### 2. Ablacion por grupos y regla simple (`out/shortcut_group_ablation.csv`, `out/shortcut_simple_rule.csv`, `out/shortcut_two_sided_rule.csv`)

- **Solo un grupo de features** (Mahalanobis benigno, p95): `topic` da
  bal. acc 0.9707 temporal / 0.9682 agrupado; `timing` 0.9748 / 0.9740;
  `payload` 0.9753 / 0.9741; AE completo 0.9745 / 0.9754. `drop_group` queda
  0.9720–0.9747; ningun grupo baja de ~0.972. `protocol` solo degenera
  (FPR 100 %) porque `qos_mean` benigno es constante 0.
- **Regla simple de una cara** (direccion aprendida en train, umbral p95
  benigno de validacion): `payload_len_mean > umbral` ahora da temporal
  bal. acc **0.7193** (FPR 0.117, recall 0.556) y agrupado **0.9570**
  (`topic_len_mean`, FPR 0.057, recall 0.971). Ninguna regla de una cara
  iguala ya al AE con el dato corregido.
- **Regla simple de dos caras** (`|z|` respecto a train benigno con umbral
  p99): `payload_len_mean` da temporal bal. acc **0.9946** (FPR 0.0109,
  recall 1.0, ROC/PR-AUC 1.0) y agrupado **0.9956** (FPR 0.0087, recall 1.0);
  `payload_len_std` da 0.9953/0.9949; ambos igualan o superan al AE p99
  (0.9951/0.9952). **Puerta 1 sigue disparada: no se afirma superioridad del
  AE.**

### 3. Fuga clase-captura (`out/shortcut_capture_leakage.json`)

- Cada una de las 5 familias de ataque es **una sola captura** (malaria 1089,
  malformed 34, bruteforce 29, slowite 20, flood 5 ventanas); los benignos son
  una captura estacionaria de 8 dias.
- **Cero** ventanas de ataque caen dentro del rango temporal benigno; la
  separacion minima es 73.39 s (flood) y el resto 1.55e5–2.80e7 s. Ningun
  cliente de ataque coincide con los 5 clientes benignos.
- **100 %** de ventanas de ataque tiene al menos una feature fuera del rango
  benigno train p0.5–p99.5 (media 7.4–10.0 de 12 features fuera: bruteforce
  8.07, flood 7.40, malaria 10.00, malformed 8.94, slowite 8.00).
- Un RF con validacion cruzada identifica la **captura** con exactitud
  0.99995 y macro-F1 **0.9895**; el **dia benigno** con exactitud 0.131 y
  macro-F1 0.125 (azar 0.125). Deriva benigna maxima entre dias: 0.0474
  desviaciones y KS 0.0224.
- Distancia de centroides al centroide benigno (unidades estandar): dias
  benignos 0.022–0.053; capturas de ataque 77.6–27 812.7.

### 4. Solapamiento/stride y split aleatorio (`out/shortcut_overlap_stride.json`, `out/shortcut_leaky_split_demo.csv`)

- `stride=50`, `overlap=false` en `mqttset_windows_meta.json`; verificacion
  directa: 100 % de pares consecutivos por captura sin solape temporal
  (`time_disjoint_fraction=1.0`). Autocorrelacion lag-1 media absoluta en
  benigno 0.149 (razon de muestras efectivas ~0.74 -> n efectivo menor que
  61 274).
- Demo de fuga: RF con split aleatorio estratificado 70/30 por
  label+familia da bal. acc 1.0000, macro-F1 1.0000, recall 1.0, FPR 0;
  el split agrupado da 0.9853 / 0.9902 / recall 0.9706 / FPR 0. En este
  dataset el techo ya esta saturado, pero el split aleatorio elimina toda
  duda de memorizacion de captura.

### Artefactos Fase 0

`out/validity_threshold_free(.csv/_summary.csv)`,
`out/validity_saturation(.csv/_summary.csv)`,
`out/validity_per_family.csv`, `out/validity_equal_fpr(.csv/_summary.csv)`,
`out/validity_summary.json`, `out/validity_scores_{temporal,grouped}.csv.gz`,
`out/shortcut_group_ablation.csv`, `out/shortcut_simple_rule.csv`,
`out/shortcut_capture_leakage.json`, `out/shortcut_overlap_stride.json`,
`out/shortcut_leaky_split_demo.csv`, `out/shortcut_summary.json`.

## Fase 1 — protocolo preregistrado y E0 (2026-12-30)

- Protocolo: `docs/FASE1_PROTOCOLO.md` (v1). AE-MQTT sigue siendo el modelo central;
  el benchmark difícil es el instrumento de validación. Testbed propio en Mosquitto
  dedicado (puerto 1884), MQTTset solo como antecedente de validez.
- E0: `.venv\Scripts\python.exe -m src.e0_matrix` genera
  `out/fase1_e0_attack_feature_matrix.csv`, `out/fase1_e0_summary.json` y
  `out/fase1_e0_planned_coverage.csv`.
- Criterio E0: una feature "se mueve" si `|Cliff's δ| ≥ 0.33` o ≥5 % de ventanas de
  ataque fuera del soporte benigno train p0.5-p99.5. En MQTTset todas las familias
  mueven ≥1 feature (flood 8/12, malaria 10/12, malformed 10/12, bruteforce 8/12,
  slowite 8/12). Cobertura planificada: flooding y dispositivo comprometido → AE;
  suscripción no autorizada → parcial (`subscribe_rate`); anomalía de sesión/auth →
  no observable por el AE, se cubre con ACL/reglas y log del broker.

### Piloto E1 (2026-12-30)

- `src/fase1_tap.py`: tap TCP pasivo MQTT 3.1.1 (proxy transparente) para
  capturar metadatos sin tshark/Npcap ni privilegios de administrador.
- `src/fase1_pilot.py`: broker Mosquitto dedicado en `127.0.0.1:11884` +
  tap en `127.0.0.1:1884`, ACL/passwd efímeros, tráfico mixto benigno +
  flooding desde `dev_c` (cliente comprometido dentro de su ACL), suscripción
  no autorizada y autenticación fallida.
- Comando: `.venv\\Scripts\\python.exe -m src.fase1_pilot --benign-seconds 12`.
- Resultado: **557/557** publishes recuperados (`event_recovery_frac=1.0`),
  `feature_parity_max_abs_diff=0.0`, 509 ventanas W=50 stride 1; errores del
  tap: 0. Evidencia: `out/fase1_pilot/pilot_summary.json`,
  `tap_events.jsonl`, `manifest.json`, `pilot_windows.csv`, `broker_pilot.log`.
- Hallazgo: `auth_fail` aparece en el log (`not authorised`), pero un
  `SUBSCRIBE` denegado por ACL devuelve `SUBACK` concedido y Mosquitto no
  registra la denegación (filtra en silencio). El AE no puede ver la decisión
  ACL; se documenta como limitación y se cubre con reglas/log.

### E2 de desarrollo (2026-12-30)

- `src/fase1_episodes.py`: simulador de episodios benignos/ataque con las 12
  features congeladas (solo desarrollo, no testbed).
- `src/fase1_e2.py`: entrena AE-MQTT (12 features y sin `payload_len_mean`) y
  mide placebo, FPR en OOD cercano/deriva y recall de sanity.
- Comando: `.venv\\Scripts\\python.exe -m src.fase1_e2`.
- Resultado (semillas 42/43/44, umbral p99): placebo AUC 0.5034/0.4949;
  OOD cercano FPR 1.32 %/1.17 %; OOD con deriva FPR 99.05 %/72.66 %
  (falla el gate E2 de desarrollo). Evidencia: `out/fase1_e2/e2_summary.json`,
  `e2_metrics.csv`, `e2_placebo.csv`, `e2_split_summary.json`.
- Lección: una primera corrida con `client_id` de distinta longitud entre
  splits dio FPR OOD ~99 % por fuga artificial en `topic_len_mean`; se igualó
  la longitud antes de fijar los resultados.

### E2 calibración (desarrollo)

- `src/fase1_e2_cal.py`: compara umbral `val_p99` con umbrales calibrados en
  bloques benignos OOD separados de test (`cal_near`, `cal_shift`, `cal_mix`).
- Comando: `.venv\\Scripts\\python.exe -m src.fase1_e2_cal`.
- Resultado p99: `cal_mix` baja FPR OOD deriva a 7.68 % (AE12) / 3.02 %
  (AE11), aún >2 %; `cal_shift` da 6.05 % (AE12) y 1.72 % medio en AE11
  (semillas 2.78/1.12/1.25 %), con recall compromised 1.0 en AE11 y 0.0 en
  mimic_l1. Evidencia: `out/fase1_e2_cal/*`.

### Bloque piloto OOD real (1884)

- `src/fase1_real_ood.py`: captura real en broker dedicado 1884 con el tap
  pasivo: 8 clientes `near` + 8 `shift`, 600 publishes/cliente.
- Comando: `.venv\\Scripts\\python.exe -m src.fase1_real_ood --messages 600`.
- Resultado: 9600/9600 publishes recuperados, 0 errores, paridad 0.0; 96
  ventanas no solapadas por grupo (insuficiente para el mínimo de 3000) y
  4408 stride 1 por grupo; deriva real reproducida (near payload 23.7 B vs
  shift 66.2 B; entropy 0.83 vs 1.93; qos 0.12 vs 0.46; retain 0 vs 0.020).
  Evidencia: `out/fase1_real_ood/*`.

### Captura larga real por particiones (1884)

- `src/fase1_real_capture.py`: captura benigna por partición (`train`, `val`,
  `test`, `ood_near`, `ood_shift`, `cal_near`, `cal_shift`) con IDs únicos de
  5 caracteres, ACL/passwd efímeros y tap pasivo.
- Comandos: `.venv\\Scripts\\python.exe -m src.fase1_real_capture --partition train`
  y `--partition val`.
- Resultado train: 64×2450 publishes = 156800, recovery 1.0, paridad 0.0, 3136
  ventanas no solapadas (≥3000); val 16×800 = 12800, 256 ventanas; test
  64×2450 = 156800 recuperados (recovery 1.0) con 3136 ventanas no solapadas.
  Crudos grandes locales ignorados; se versionan `summary.json` y
  `windows_stride50.csv`. OOD: `ood_near` y `ood_shift` 64×2450 cada uno,
  recovery 1.0, 3136 ventanas no solapadas por bloque; shift con payload
  66.33 B, qos 0.44, entropy 1.95, retain 0.0248. Calibración real: `cal_near`
  y `cal_shift` 64×800 = 51200 publishes cada uno, recovery 1.0, 1024 ventanas
  no solapadas por bloque. Dataset real completo (train/val/test/ood/cal).

### Evaluación real benigna (AE12/AE11/reglas |z|)

- `src/fase1_real_eval.py`: entrena AE12 y AE11 con `train` real benigno y mide
  FPR en test/ood_near/ood_shift con umbrales val/cal. Resultado cal_mix_p99:
  FPR test/ood_near 0 % y ood_shift 0.02 % (AE12) / 0.06 % (AE11); con val_p99
  FPR ood_shift 99.54 % (AE12) / 90.26 % (AE11). No hay ataques reales aún:
  no se calcula recall/AUC de ataque. Evidencia `out/fase1_real_eval/*`.

### Ataques reales mixtos y evaluación (testbed 1884)

- `src/fase1_real_attacks.py`: captura mixta concurrente `attack_test` con 32
  benignos + 90 atacantes (30 por familia flood/compromised/subscribe; 10 por
  variante L0/L1/L2); 49150/49150 publishes, 800/800 subscribes, recovery 1.0,
  paridad 0.0; 976 ventanas (700 ataque, 276 benignas). Estratos 11-25 y 26-49
  vacíos (0 ventanas).
- `src/fase1_real_attack_eval.py`: AE11 recall@FPR1 77.90 % (IC95
  69.70–85.19) vs `max|z|` 73.57 % (+4.33 pp, <5 → Puerta 2: funcional sin
  superioridad); AE12 71.62 %. `val_p99` recall 85–86 % pero FPR ood_shift
  90–99 %; `cal_mix_p99` FPR ≤0.06 % pero recall 0–0.76 %. Evidencia
  `out/fase1_real_attack_eval/*`.

### Auditoria de atajo subscribe y v2 congelado (desarrollo)

- `src/fase1_dev_shortcut_audit.py`: sin familia `subscribe`, recall@FPR1
  flood+compromised AE11 70.07 %, AE12 66.74 %, `max|z|` 75.11 %; regla
  `subscribe_rate > 0` detecta 100 % de subscribe con 0 % FPR benigno en v1
  porque ningun benigno v1 se suscribia. Bootstrap pareado L2 AE11-max|z|
  +24.09 pp (IC95 +8.83 a +39.94), global -5.04 pp en flood+compromised.
  Evidencia `out/fase1_dev_shortcut_audit/*`.
- `src/fase1_dev_fusion_cusum.py`: fusion AE11+max|z| sin CUSUM ~0.5 pp por
  debajo de AE11; CUSUM piloto con 8 ventanas/cliente no mejora (recall
  0.595-0.630). Solo desarrollo; evidencia `out/fase1_dev_fusion_cusum/*`.
- `src/fase1_v2_capture.py`: banco corregido con SUBSCRIBE benigno cada 25
  publishes y `final_test` escalonado (32 benignos, 16 L2, 16 L1_sub; cambio
  tras 1200 publishes). Protocolo v2 congelado en Enmienda 12 antes de capturar.
- `src/fase1_v2_final_eval.py`: evaluacion final congelada a igual 1 falsa
  alarma/hora, AE12 principal, AE11 ablacion, max|z| y fusion, con CUSUM.
  Resultado en `final_test` (semilla 20261230, 3200 ventanas, 832 ataque,
  3.747 h benignas): recall global AE12 20.51 %, AE11 24.52 %, fusion
  25.40 %, max|z| 38.58 %; L2 5.61/5.29/5.21/1.92 %; L1_sub
  35.42/43.75/45.59/75.24 %; CUSUM ~0. Fusion no mejora; puertas 1 y 2
  siguen activas. Evidencia `out/fase1_v2_final_eval/*`, Enmienda 13.

### Placebo de etiquetas v2

- `src/fase1_v2_placebo.py`: sobre los 32 clientes realmente benignos del
  `final_test` (1600 ventanas; excluye ventanas benignas de clientes que luego
  se comprometen), etiqueta al azar un cliente benigno como pseudo-atacante y
  calcula AUC; 200 sorteos por modelo y semilla (42/43/44). No reentrena ni
  ajusta el modelo.
- Resultado: AUC placebo medio AE12 0.5064, AE11 0.4943, `max|z|` 0.5015;
  los tres dentro de 0.45-0.55. No hay evidencia de fuga de etiqueta. El AUC
  por sorteo es ancho por heterogeneidad de clientes benignos, no por fuga.
  Evidencia `out/fase1_v2_placebo/*`, Enmienda 14.

### Protocolo de tau local por FA/h

- `src/fase1_tau_protocol.py`: calibra tau solo con `cal_near` (1024
  ventanas, 1.543 h), `cal_shift` (1024, 2.018 h) o `cal_mix` (2048,
  3.561 h), para presupuestos 0.1/0.5/1.0/2.0 FA/h; no carga `final_test`
  ni `test`/`ood_*` v1. `--external-csv` queda listo para un bloque benigno
  independiente.
- A 1 FA/h: tau `cal_near` AE12 0.134 / AE11 0.105 / max|z| 3.155;
  in-sample 0.65/0.65/0 FA/h, pero en `cal_shift` cross-profile
  499.2/488.2/507.5 FA/h. Tau `cal_shift` AE12 105.07 / AE11 179.41 /
  max|z| 68.38 con 0.99 FA/h in-sample y 0 en near. Tau `cal_mix`
  AE12 102.65 / AE11 178.69 / max|z| 68.32 con 0 FA/h en near y 1.49 en
  shift (0.84 agregado).
- Limite: 3.561 h solo permiten 3 FA a 1 FA/h; para ~10 alarmas esperadas
  hacen falta >=10 h por sitio (100 h para 0.1 FA/h). Los tau actuales son
  preeliminares. Evidencia `out/fase1_tau_protocol/*`, Enmienda 15.

### Validacion externa del tau (holdout benigno v2)

- `holdout_near` (hnNNN) y `holdout_shift` (hsNNN): bloques benignos nuevos
  capturados con `fase1_v2_capture`; 64 clientes x 2450 publishes cada uno;
  3200 ventanas por bloque; 4.854 h y 6.658 h; recovery 1.0 y paridad 0.0.
- A 1 FA/h con tau `cal_mix`: AE12 1.48 FA/h, AE11 1.74 FA/h y
  `max|z|` 5.73 FA/h en holdout_mix (shift: 2.55/3.00/9.91 FA/h).
  **No se cumple el presupuesto en clientes nuevos**; `cal_near` se rompe
  en shift (~459-476 FA/h).
- `holdout_*` queda quemado como validacion; no se usa para elegir tau.
  Siguiente: umbral por cliente o calibracion robusta con mas cobertura de
  clientes, congelar y capturar un holdout nuevo. Evidencia
  `out/fase1_tau_protocol_external_{near,shift,mix}/*`, Enmienda 16.

### Calibracion robusta por cliente y validacion val2

- `threshold_cluster_bootstrap` (`--calibration-method cluster_bootstrap`,
  `B=400`, cuantil 0.95, tie-aware): remuestrea clientes de `cal_near` o
  `cal_shift` y congela el umbral antes de validar en bloques nuevos
  `val2_near`/`val2_shift` (64x2450 cada uno, 3200 ventanas, 4.8309 h y
  7.3190 h; recovery 1.0, paridad 0.0). Evidencia
  `out/fase1_v2_capture/val2_{near,shift}/*`.
- A 1 FA/h (media 3 semillas): `val2_near` AE12 6.486 FA/h (7/67/20 FA),
  AE11 4.002 (11/43/4), `max|z|` 0.207 (1/1/1); `val2_shift` AE12 0.638
  (5/4/5), AE11 0.683 (5/5/5), `max|z|` 0.683 (5/5/5). **El criterio
  preregistrado <=1 FA/h en ambos bloques emparejados no se cumple para
  AE12/AE11**; `max|z|` si cumple en val2, sin recall. `val2_*` queda
  quemado y no se reajusta. Evidencia
  `out/fase1_tau_protocol_val2_{near,shift}/*`, Enmienda 17.

### Calibracion agregada y validacion val3 (Enmienda 18)

- `--pool-val2-calibration` reutiliza `val2_*` (ya quemado) como calibracion:
  `cal_near+val2_near` y `cal_shift+val2_shift` (128 clientes, 4224 ventanas,
  6.3743 h y 9.3367 h; `calibration_length_adequate=false`). Umbrales
  congelados antes de capturar `val3_near`/`val3_shift` (64x2450, semilla
  20261230, prefijos wn/ws, 3200 ventanas, 4.7590 h y 6.9885 h; recovery 1.0,
  paridad 0.0, 0 errores).
- A 1 FA/h con tau congelado: **0 FA en las 3 semillas para AE12, AE11 y
  `max|z|`** en ambos bloques (0.000 FA/h; cota superior Poisson 95 % 0.630 y
  0.429 FA/h, ambas <1). Criterio <=1 FA/h: **cumple**. `val3_*` quemado; sin
  reajuste. Evidencia `out/fase1_v2_capture/val3_{near,shift}/*`,
  `out/fase1_tau_protocol_val3_{near,shift}/*`.

### Validacion de ataque con tau congelado attack_val3 (Enmienda 19)

- `src/fase1_v2_attack_val3_eval.py` evalua `attack_val3` (captura nueva
  semilla 20261231: 3200 ventanas, 832 ataque L2/L1_sub, 2368 benignas,
  3.6006 h; 156800/156800 pubs, 6208/6208 subs, 0 errores, paridad 0.0) con
  los tau congelados de `out/fase1_tau_protocol_val3_near/` (perfil near
  agregado, sin recalibrar), entrenando AE/scaler solo con train/val v2.
- A 1 FA/h: FA/h AE12 0.000, AE11 0.093 (1 FA en semilla 44), `max|z|` 0.000;
  recall global 6.65 / 10.10 / 14.18 %; L2 1.92 / 3.21 / 0.24 %; L1_sub 11.38
  / 16.99 / 28.13 %. Bootstrap pareado global AE12-`max|z|` -7.53 pp
  (IC95 -12.18 a -3.13), AE11-`max|z|` -4.09 pp (-8.05 a -0.32). Control
  FA/h cumple; superioridad AE **no cumple**; `attack_val3` quemado; Puertas
  1 y 2 activas; `final_test` intacto. Evidencia
  `out/fase1_v2_attack_val3_eval/*`, Enmienda 19.

### Candidatos AE v3 y spike de conversion TFLM (Enmienda 20)

- `src/fase1_v3_models.py`: constructores preregistrados `dae` (`12->32->16->8->16->32->12`),
  `vae` (encoder con `mu`/`logvar`, decoder desde `mu`), `conv1d` (AE
  convolucional sobre secuencia `5x12`; admite `batch_size=1` solo para la
  variante de conversion) y `gru` (AE GRU `5x12`, referencia PC). No entrena
  ni calibra: las especificaciones congeladas viven en `CANDIDATE_SPECS` y
  `SEEDS=(42,43,44)`.
- `src/fase1_v3_tflm_spike.py` convierte los modelos **sin entrenar** a
  TFLite FP32/INT8, inspecciona ops contra
  `firmware/managed_components/espressif__esp-tflite-micro/.../micro_ops.h` y
  guarda `out/fase1_v3_tflm_spike/spike_summary.json`. Resultado (TF 2.22.1 /
  Keras 3.16.0, 512 vectores benignos): `ae12_control` 6192 B INT8
  `FULLY_CONNECTED`; `dae` 6192 B `FULLY_CONNECTED`; `vae` 6904 B
  `FULLY_CONNECTED` con 3 salidas `[8,12,8]`; `conv1d` 13128 B
  `CONV_2D/FULLY_CONNECTED/RESHAPE` con lote fijo 1; `gru` falla la conversion
  (`TensorListReserve`) y queda **PC-only**.
- Riesgos abiertos (no bloquean el spike): fijar orden/semantica de las 3
  salidas del VAE con vector dorado; copiar pesos del Conv1D dinamico al de
  lote fijo y verificar paridad; construir el control de AE denso sobre 60
  celdas; medir arena/latencia en ESP32-S3. Los tamanos del spike son
  estructurales de modelos sin entrenar, no resultados de deteccion.
- Pruebas: `tests/test_fase1_v3_tflm_spike.py` (9 tests). Evidencia:
  `out/fase1_v3_tflm_spike/*`, `out/fase1_v3_tflm_spike_run.log`,
  `docs/FASE1_PROTOCOLO.md` Enmienda 20. **No hay modelos entrenados ni
  evaluados; Puertas 1 y 2 activas; `final_test` intacto; `MQTTset` excluido.**

### Entrenamiento v3 y capturas val4 (Enmienda 21)

- `src/fase1_v3_data.py` construye las secuencias `(N,5,12)` por cliente desde
  el tap crudo (subventanas de 10 mensajes) con paridad agregada 0.0 contra
  `windows_stride50.csv`; rechaza desalineaciones. `src/fase1_v3_train.py`
  entrena 7 modelos x 3 semillas (21 `.keras`): `ae12`, `ae11_nopayload`,
  `dae` (ruido gaussianos sigma=0.05), `vae` (loss `MSE+0.1*KL`, score
  `-ELBO` con `z=mu` y sensibilidad `vae_mse`), `ae_flat60`, `conv1d`, `gru`;
  `max_abs_z_12`/`max_abs_z_60` se calculan sin entrenar. Escaladores solo
  `train`, early stopping en `val` benigno.
- Tau congelado por perfil (`near`/`shift`) sobre
  `cal_*+holdout_*+val2_*+val3_*` (10624 ventanas; 15.9871 h y 22.9832 h;
  256 clientes por perfil) con `threshold_cluster_bootstrap` B=400,
  alpha=0.95, objetivo primario 1 FA/h; `calibration_length_adequate=true`.
  Evidencia `out/fase1_v3_train/{models/,scalers.json,training_summary.csv,
  training_history.csv,tau_thresholds_per_seed.csv,tau_thresholds_summary.csv,
  tau_primary_1fa_h.csv,v3_train_summary.json}`.
- Capturas nuevas `val4_near` (xn) y `val4_shift` (xs): 64x2450, seed
  20261230, 156800/156800 publishes, 6208/6208 subscribes, 3200 ventanas,
  paridad 0.0, `capture_ok=true`; `attack_val4` nuevo (seed 20270101)
  156800/156800 pubs, 6208/6208 subs, 3200 ventanas (832 ataque L2/L1_sub),
  paridad 0.0, `capture_ok=true`.
- `src/fase1_v3_eval.py` evalua `val4_near` (tau near), `val4_shift` (tau
  shift) y `attack_val4` (tau near) sin recalibrar. A 1 FA/h: solo `vae_elbo`
  cumple FA/h en los tres bloques (0.067/0/0.654) y supera a `max_abs_z_12`
  en recall global: **45.51 % vs 37.14 %, +8.37 pp (IC95 pareado por cliente
  +4.33 a +12.70; IC99 Bonferroni +3.45 a +14.42)**; L1_sub 87.82 % vs
  72.60 % (+15.22 pp, IC95 +8.81 a +21.80); L2 3.21 % vs 1.68 % (+1.52 pp,
  IC95 -0.96 a +4.57, no significativo). `dae` -24.44 pp, `conv1d` -16.63 pp,
  `gru` -6.77 pp (y FA/h 5.14), `vae_mse` +1.24 pp (IC95 cruza 0); `ae12`,
  `ae11_nopayload`, `ae_flat60` y `gru` fallan el control de FA/h.
- Resultado confirmatorio favorable para el candidato VAE en el banco
  controlado; **no** generaliza a MQTT real, **no** afirma superioridad de
  todos los AE y **no** esta desplegado en TinyML: falta conversion INT8 del
  VAE (orden/semantica de salidas `mu/recon/logvar`), vector dorado, paridad
  FP32/INT8/TFLM, arena y latencia en ESP32-S3. `val4_*`/`attack_val4`
  quemados; `final_test` intacto; Puertas 1 y 2 se reevaluan con la evidencia
  TinyML pendiente. Evidencia `out/fase1_v3_eval/*`, Enmiendas 21-22.

### Diagnóstico v3.1, candidato y auditoría externa (Enmiendas 23-25)

- `src/fase1_v3_diagnose.py` descompone el score `vae_elbo` en MSE/KL y
  errores por feature sobre `attack_val4` (quemado, solo desarrollo):
  AUC ELBO 0.986 en L1_sub y 0.872 en L2; los mayores errores L2 están en
  `distinct_topics`, `payload_len_mean`, `qos_mean`, `topic_entropy`.
  `src/fase1_v3_score_probe.py` calibra scores derivados en los pools
  benignos: `MSE + 0.3*KL` mejora a 48.84 % global (L2 5.29 %, L1_sub
  92.39 %, 0.935 FA/h); `val4_near` 0.067, `val4_shift` 0.0 FA/h.
- **Atajo L2:** en todos los bloques `near`, `distinct_topics` máximo 3;
  en `attack_val4` L2 tiene >=4 en 98.80 % de ventanas de ataque. La regla
  trivial `distinct_topics >= 4` da 0 FA en 2368 ventanas benignas y
  98.80 % recall L2 / 97.84 % L1_sub; en `shift` el benigno llega a 5
  topics y la regla no vale. L2 tal como se generó sale del soporte near.
- `src/fase1_v31_train.py` entrena 5 variantes VAE × 3 semillas (15
  modelos); ninguna supera al VAE v3 con score beta 0.3. Candidato
  congelado `vae_elbo_b03` en `out/fase1_v31_freeze/` (modelo v3 original,
  score `MSE + 0.3*KL`, τ near 1.8584/2.1257/1.8605 y shift
  1286.24/688.12/733.00); **solo desarrollo, captura nueva obligatoria**.
- `src/fase1_v3_external_audit.py`: MQTTEEB-D descargado (222,813 filas,
  13 columnas, CC BY 4.0) pero solo `qos_mean` está presente y 2 features
  de inter-arribo son derivables; faltan 9/12 (topic/client_id/PUBLISH/
  SUBSCRIBE/retain/payload). Zero-shot y recalibración de τ no son
  válidos; hace falta captura externa con tap MQTT o adaptador nuevo.
  Evidencia `out/fase1_v3_diagnose/*`, `out/fase1_v3_score_probe/*`,
  `out/fase1_v31_train/*`, `out/fase1_v31_freeze/*`,
  `out/fase1_v3_external_audit/*`, Enmiendas 23-25.

