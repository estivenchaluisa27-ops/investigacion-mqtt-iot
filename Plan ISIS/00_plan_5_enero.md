# Plan de trabajo acelerado — Checkpoint 5 de enero de 2027

**Meta del checkpoint:** entregar **Secciones 1–3 + resultados preliminares** de un artículo científico sobre detección de anomalías MQTT con TinyML federado personalizado: **federación simulada con `K_FL = 3–5` clientes en contenedores (principal `K_FL = 5`, ablación `K_FL = 3`) + inferencia en 2 placas ESP32‑S3 N16R8**. En este plan, **«personalizado» significa calibración local del umbral `τ_k` por cliente/nodo**; FedAvg es el agregador base y FedProx una ablación de heterogeneidad. No hay entrenamiento on-device ni prototipos EMA en el checkpoint.

**Horizonte:** 28 dic 2026 → 5 ene 2027 (9 fechas de calendario, 8 días de diferencia; ~6 días hábiles con el 1 de enero feriado).

**Notación:** `N_placas = 2` (placas físicas ESP32‑S3 N16R8, solo inferencia) y `K_FL = 3–5` (clientes federados simulados en contenedores; principal `K_FL = 5`, ablación `K_FL = 3`). La federación se ejecuta en PC/contenedores; las placas validan inferencia, memoria, latencia y energía.

**Regla de oro:** ningún número experimental inventado. Todo valor que no se haya medido queda como `[[POR MEDIR]]` en `04_resultados_preliminares_plantilla.md`. Es preferible entregar dos tablas reales y bien medidas que diez tablas estimadas.

---

## Cronograma día a día

| Día | Objetivo | Entregable | Dependencia |
|---|---|---|---|
| **Lun 28 dic** | Cerrar alcance, título y pregunta; revisar Secciones 1–3 redactadas | `01_introduccion.md`, `02_estado_del_arte.md`, `03_diseno_metodologia.md` | Ninguna |
| **Mar 29 dic** | Descargar datasets y construir features MQTT + split con purge y grupos sin fuga | `src/features.py`, `data/` procesado, split guardado en disco | Acceso a MQTTset / NF-ToN-IoT-v3 / NF-BoT-IoT-v3 |
| **Mié 30 dic** | Baseline Python (autoencoder + RF/MLP) y tabla de métricas por clase | `src/baseline.py`, `out/baseline_metrics.csv` | Split del día anterior |
| **Jue 31 dic** | Cuantización INT8 (`.tflite`) + primer firmware TFLM en ESP32‑S3 N16R8 + montaje y calibración de INA219 (sin medición final) | `firmware/`, `models/detector_int8.tflite`, medición de flash/SRAM/latencia, `out/ina_setup.md` | 2 × ESP32‑S3 N16R8 + Mosquitto + contenedores |
| **Vie 1 ene** | Simulación FL no-IID (`K_FL = 5` principal; `K_FL = 3` ablación; FedAvg + `τ_k` local vs. FedProx + `τ_k` local) | `src/fl_sim.py`, curvas de convergencia y bytes/ronda | Baseline del 30 dic |
| **Sáb 2 ene** | **Mañana (09:00–12:00):** ataques propios (3 familias: flooding, topic-hijack, anomalía de sesión; 3–4 variantes) contra Mosquitto, captura y etiquetado por ventana. **Compuerta go/no-go a las 12:00.** **Tarde:** medición energética obligatoria con INA219 + Arduino UNO (3 repeticiones de ≥1000 inferencias, Wi‑Fi apagado, reposo restado) y prueba de estrés MQTT si queda tiempo | `data/attacks/`, `out/energy.csv`, `out/energy_protocol.md`, captura de tráfico | Firmware del 31 dic + ACL + gateway de captura |
| **Dom 3 ene** | Ensamblar Secciones 1–3 + resultados preliminares en formato final | Borrador completo del 50 % | Todas las tablas anteriores |
| **Lun 4 ene** | Revisión de consistencia (cifras, citas, tablas, figuras) | Versión revisada | Borrador |
| **Mar 5 ene** | Entrega | PDF/DOCX/LaTeX + artefactos | Versión revisada |

**Compuerta del 2 de enero:** si a las 12:00 no están listos al menos flooding y anomalía de sesión con captura etiquetada, se retira el ataque propio del entregable principal y se declara como trabajo futuro; no se sacrifican A ni B. La medición energética no se cancela por esta compuerta: es obligatoria en la tarde del 2 de enero.

**Responsables tentativos (2 investigadores):** Investigador A — datasets, features, split, baseline y redacción de 01–02; Investigador B — firmware, TFLM, montaje INA219/Arduino UNO, ataques propios y captura; ambos — simulación FL, medición energética, revisión y ensamblaje. La asignación definitiva se confirma el 28 de diciembre.

## Checklist mínimo para el 5 de enero

- [ ] Título y pregunta de investigación cerrados (`01_introduccion.md`).
- [ ] Matriz comparativa de 20 trabajos 2024–2026 con arXiv/DOI verificados (`02_estado_del_arte.md`; 20 filas de matriz y 25/25 referencias verificadas en arXiv API y Crossref).
- [ ] Arquitectura y metodología completas: features, split, métricas, baselines, ablaciones y parámetros fijos (`03_diseno_metodologia.md`).
- [ ] Figura 1: arquitectura `N_placas = 2` ESP32‑S3 (inferencia) + `K_FL` contenedores ↔ broker MQTT ↔ gateway FL y gateway de captura `mirror/<node>/#`.
- [ ] Tabla 1: dataset y partición (filas/ventanas por partición, unidad de análisis y `purge`/grupo).
- [ ] Tabla 2: centralizado vs. local-only vs. FedAvg/FedProx con `τ_k` local (balanced accuracy, macro-F1, PR-AUC, FPR y recall por ataque).
- [ ] Tabla 3: recursos en ESP32‑S3 (flash, SRAM pico, latencia p95, mJ/inferencia con 3 repeticiones, bytes/ronda).
- [ ] Figura 2: convergencia de la federación (`K_FL = 5` principal y `K_FL = 3` ablación; 3 semillas no-IID).
- [ ] Párrafo explícito de **amenazas a la validez** y carácter *preliminar* de los resultados.
- [ ] Parámetros fijos registrados: `K_FL = 5`, `W = 50`, `d = 12`, `μ = 0.01` (solo FedProx), `τ_k` percentil 95, macro-F1 objetivo 0.80 y 3 semillas.

## Decisiones cerradas (2026-12-28)

1. **Eje del dataset:** MQTT real (**MQTTset + testbed propio**) con TON_IoT/BoT-IoT como apoyo; no se retitula TON_IoT/BoT-IoT como «MQTT».
2. **Placa:** **2 × ESP32‑S3‑DevKitC‑1 N16R8** (2 placas físicas; no ESP32 clásico ni ESP32‑C6). Las placas **solo infieren**.
3. **Federación:** **`K_FL = 3–5` clientes simulados en contenedores**, con `K_FL = 5` como configuración principal y `K_FL = 3` como ablación. **FedAvg** es el agregador base; **FedProx** se evalúa como ablación de heterogeneidad. **«Personalizado» = calibración local del umbral `τ_k`** por cliente/nodo; los prototipos EMA, la ponderación por similitud y el agrupamiento quedan como trabajo futuro. El entrenamiento se ejecuta en contenedores/PC; las placas reciben el modelo final y no participan en las rondas.
4. **Energía:** **INA219 + Arduino UNO** como lector I2C, fuente regulada de 3.3 V, una placa DUT a la vez y sin USB conectado en la placa medida. No se usa PPK2. La medición es **obligatoria** el 2 de enero: 3 repeticiones de ≥1000 inferencias, Wi‑Fi apagado, reposo restado y protocolo en `03_diseno_metodologia.md`.
5. **Ataques propios:** **3 familias** —PUBLISH flooding, secuestro/suscripción no autorizada de tópico y anomalía de sesión— con 3–4 variantes generadas desde contenedores contra Mosquitto, etiquetado por ventana. El abuso de RETAIN queda como trabajo futuro. Compuerta go/no-go el **2 de enero a las 12:00**.
6. **Formato de entrega:** pendiente de definir (LaTeX IEEEtran / Word / Markdown).
7. **Broker:** Mosquitto local con **ACL mínima por tópico obligatoria** en el checkpoint (necesaria para el baseline de reglas + ACL). mTLS se intenta; si no alcanza el tiempo, se documenta como trabajo futuro.
8. **Captura para el DUT:** Mosquitto → gateway de captura en PC → tópico espejo `mirror/<node>/#` con sobre de metadatos MQTT → ESP32‑S3. Sin esta vía no se calculan en la placa las características que dependen de tráfico ajeno.

## Alcance deliberadamente excluido del checkpoint

Clasificación fina de las 10 familias de BoT-IoT · 10+ clientes federados · generación de tráfico con GothX · poda/compresión avanzada · evaluación adversarial (DQN/poisoning) · privacidad diferencial con barrido de ε · unlearning · entrenamiento federado dentro de las placas (las placas solo infieren) · Wi‑Fi 6 / capa física · ataque de abuso de RETAIN · prototipos EMA, ponderación por similitud y agrupamiento de clientes. Todo eso va a la versión completa del artículo o a un segundo trabajo.

---

## Estado de los archivos de este paquete

| Archivo | Estado |
|---|---|
| `01_introduccion.md` | Borrador ajustado a `N_placas = 2`, `K_FL = 3–5` y definición operativa de «personalizado» (sin datos experimentales) |
| `02_estado_del_arte.md` | Matriz verificada con 20 referencias 2024–2026 y 5 fuentes fundacionales (25 referencias); nota de alcance añadida |
| `03_diseno_metodologia.md` | Diseño con federación simulada en contenedores, 2 placas ESP32‑S3, gateway de captura, ACL mínima, split anti-fuga y protocolo INA219 + Arduino UNO |
| `04_resultados_preliminares_plantilla.md` | Plantilla vacía, con `[[POR MEDIR]]`; **sin resultados fabricados** |
| `src/` | Pendiente (features, baseline, FL) — puedo generarlo a continuación |
