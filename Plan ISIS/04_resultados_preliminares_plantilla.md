# Sección 4 — Resultados preliminares (PLANTILLA)

> **IMPORTANTE:** este archivo no contiene resultados fabricados. Cada `[[POR MEDIR]]` debe sustituirse por una medición real antes del 5 de enero. Si una fila no llega a tiempo, elimínela y declárela en «Amenazas a la validez» antes que estimarla.

## 4.1 Conjunto de datos y partición (Tabla 1)

| Fuente | Unidad de análisis | Filas / ventanas | Benigno | Ataques incluidos | Entrenamiento | Validación | Prueba | Esquema de split |
|---|---|---|---|---|---|---|---|---|
| MQTTset | Ventana MQTT | `[[POR MEDIR]]` | `[[POR MEDIR]]` | PUBLISH flood, DoS | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | Temporal con *purge* |
| MQTTset | Ventana MQTT | `[[POR MEDIR]]` | `[[POR MEDIR]]` | PUBLISH flood, DoS | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | Agrupado por `capture_id`/`scenario_id` |
| Testbed propio (Mosquitto + `K_FL` contenedores + 2 ESP32‑S3) | Ventana MQTT | `[[POR MEDIR]]` | `[[POR MEDIR]]` | PUBLISH flood, topic-hijack, anomalía de sesión | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | Agrupado por `capture_id`/`scenario_id` |
| Testbed propio (Mosquitto + `K_FL` contenedores + 2 ESP32‑S3) | Ventana MQTT | `[[POR MEDIR]]` | `[[POR MEDIR]]` | PUBLISH flood, topic-hijack, anomalía de sesión | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | Temporal con *purge* |
| NF-ToN-IoT-v3 | Flujo NetFlow | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | Temporal con *purge* |
| NF-BoT-IoT-v3 | Flujo NetFlow | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | Temporal con *purge* |

*Nota:* `N_placas = 2` (ESP32‑S3 N16R8, solo inferencia); `K_FL = 5` clientes federados simulados en contenedores (principal; ablación `K_FL = 3`). Unidad de análisis: ventana MQTT con `window_id`, `session_id`, `capture_id`, `scenario_id`, `client_id`, `timestamp` y etiqueta. El split temporal usa `W = 50` y *purge* de al menos `W` ventanas en cada frontera; el split agrupado usa `GroupShuffleSplit` por `capture_id` o `scenario_id`. Verificar que no existen filas duplicadas ni solapamiento de sesiones o ventanas entre particiones y reportar ambos esquemas por separado.

## 4.2 Comparación de detección (Tabla 2)

| Modelo | Balanced accuracy | Macro-F1 | PR-AUC | FPR (≤ 1 alerta/h) | Recall benigno | Recall flood | Recall topic-hijack | Recall sesión |
|---|---|---|---|---|---|---|---|---|
| Reglas MQTT + ACL mínima (sin ML) | `[[POR MEDIR]]` | — | — | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` |
| Centralizado FP32 (techo) | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` |
| Centralizado INT8 | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` |
| Local-only (sin FL), INT8 | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` |
| **FedAvg + `τ_k` local (propuesto)** (`K_FL = 5`; ablación `K_FL = 3`), INT8 | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` |
| FedProx + `τ_k` local (ablación) (`K_FL = 5`; ablación `K_FL = 3`), INT8 | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `[[POR MEDIR]]` |

## 4.3 Huella de recursos en ESP32‑S3 (Tabla 3)

| Métrica | Modelo desplegado (FedAvg + `τ_k` local) | Ablación (FedProx + `τ_k` local) | Forma de medición |
|---|---|---|---|
| Placa y toolchain | `[[ESP32-S3 N16R8, ESP-IDF vX, TFLM vX]]` | ídem | `idf.py --version` |
| Tamaño del modelo (KB flash) | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `ls -l detector_int8.tflite` |
| SRAM pico (KB) | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `heap_caps_get_minimum_free_size()` |
| Latencia inferencia p50 / p95 (ms) | `[[POR MEDIR]]` | `[[POR MEDIR]]` | `esp_timer_get_time()` sobre ≥ 1000 inferencias |
| Latencia extremo-a-alerta (ms) | `[[POR MEDIR]]` | `[[POR MEDIR]]` | timestamp de captura → alerta MQTT |
| Corriente en reposo `I_idle` (mA) | `[[POR MEDIR]]` | `[[POR MEDIR]]` | INA219 + Arduino UNO, Wi‑Fi apagado, 3 ventanas de 10 s |
| Energía por inferencia (mJ) | `[[POR MEDIR]]` | `[[POR MEDIR]]` | INA219 + Arduino UNO (lector I2C), fuente 3.3 V, una placa DUT a la vez, Wi‑Fi apagado, 3 repeticiones de ≥ 1000 inferencias; media ± SD y reposo restado |
| Diferencia frente a multímetro (%) | `[[POR MEDIR]]` | `[[POR MEDIR]]` | Calibración/verificación previa del INA219 |
| Payload de actualización (bytes/ronda/cliente simulado) | `[[POR MEDIR]]` | `[[POR MEDIR]]` | log del tópico `fl/<id>/update` (contenedor) |
| Rondas hasta F1 objetivo | `[[POR MEDIR]]` | `[[POR MEDIR]]` | curva de convergencia; F1 objetivo: macro-F1 = 0.80 |

*Nota:* `N_placas = 2` (ESP32‑S3 N16R8); `K_FL = 5` clientes simulados en contenedores (principal; ablación `K_FL = 3`); las placas solo infieren. La medición energética usa INA219 + Arduino UNO; no se usa PPK2. Frontera de medición: riel de 3,3 V del DevKit (pin `3V3`) con USB desconectado; incluye el conjunto alimentado por ese riel, no exclusivamente el chip, y no incluye la radio Wi‑Fi ni la captura en tiempo real. El INA219 se alimenta desde el Arduino UNO; GND común; `SDA` = A4, `SCL` = A5; verificar polaridad y tensión con multímetro antes de energizar.

**Figura 2 (por generar):** curvas de macro-F1 y FPR frente a ronda de comunicación para FedAvg + `τ_k` local vs. FedProx + `τ_k` local, con `K_FL = 5` principal y `K_FL = 3` como ablación en contenedores, `N_placas = 2` y banda de desviación sobre 3 semillas (42, 43, 44).

**Figura 3 (por generar):** frente de Pareto macro-F1 vs. energía por inferencia (INT8 FP32, con/sin poda global) y contraste con [A5], [A10] y [A15].

## 4.4 Amenazas a la validez (párrafo a redactar con las cifras reales)

Los resultados anteriores son preliminares: se obtienen con `K_FL = 5` clientes simulados en contenedores (ablación `K_FL = 3`), `N_placas = 2` placas ESP32‑S3 (solo inferencia), `[[POR MEDIR]]` de duración de captura y un único modelo de placa. El tráfico benigno procede de las fuentes descritas en la Tabla 1 (`MQTTset` y testbed propio; cobertura `[[POR MEDIR]]`), por lo que la tasa de falsos positivos en producción podría diferir; los ataques se generan en un entorno controlado con tres familias (flooding, topic-hijack, anomalía de sesión) y no agotan el espacio de evasión adaptativa ni incluyen RETAIN [A18], [A19]. La federación se simula en contenedores sobre un mismo host, por lo que no reproduce Wi‑Fi, latencia de red real ni restricciones de cómputo/energía de un nodo físico; no se evalúa entrenamiento on-device. La energía se mide solo sobre el riel de 3,3 V con Wi‑Fi apagado y vectores prealmacenados, y no incluye la radio ni la captura en tiempo real; la incertidumbre del INA219 se reporta como `[[POR MEDIR]]`. El split temporal con *purge* comparte capturas entre particiones por construcción; el split agrupado por captura es la prueba más estricta de generalización y ambos se reportan por separado. La comparación con NF-ToN-IoT-v3 y NF-BoT-IoT-v3 evalúa comportamiento de flujo, no semántica MQTT, y por tanto no debe interpretarse como evidencia específica del protocolo. La evaluación de deriva temporal, robustez ante clientes comprometidos y privacidad diferencial queda para la versión completa.
