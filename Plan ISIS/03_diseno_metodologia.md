# Sección 3 — Diseño del sistema y metodología experimental

> **Notación y alcance (ajustado el 2026-12-28):** `N_placas = 2` placas físicas ESP32‑S3 N16R8 (solo inferencia); `K_FL = 3–5` clientes federados simulados en contenedores sobre el mismo broker MQTT, con `K_FL = 5` como configuración principal y `K_FL = 3` como ablación. La federación se ejecuta en contenedores/PC; las placas validan inferencia, memoria, latencia y energía. No se realiza entrenamiento on-device. **«Personalizado» se define operativamente como la calibración local del umbral `τ_k` por cliente o nodo**; FedAvg es el agregador base y FedProx una ablación de heterogeneidad. Los prototipos EMA, la ponderación por similitud y el agrupamiento quedan fuera del checkpoint.

## 3.1 Modelo de amenazas y supuestos

Se considera un testbed con `N_placas = 2` nodos físicos ESP32‑S3 N16R8 que publican/consumen telemetría y `K_FL = 3–5` clientes federados simulados en contenedores que representan el despliegue distribuido, todos conectados a un broker MQTT (Mosquitto) bajo un esquema de **defensa en profundidad**:

- **Capa 1 — Prevención:** **ACL mínima por `clientId` y tópico, obligatoria en el checkpoint**, necesaria para ejecutar el baseline de reglas + ACL y para reproducir la restricción de suscripción no autorizada. mTLS se intenta; si no se implementa a tiempo, se declara como limitación y trabajo futuro. Los canales de control usan la ACL mínima; mTLS queda como refuerzo opcional.
- **Capa 2 — Detección de comportamiento (objeto de este trabajo):** cada nodo físico inspecciona el **sobre de metadatos MQTT** que el gateway de captura publica en `mirror/<node>/#` (topic, QoS, flags, longitud, timestamp, `source_client` y metadatos de sesión cuando estén disponibles); cada cliente simulado inspecciona su propio tráfico local en Python. En las placas, ventana, features e inferencia se ejecutan en el firmware; en los contenedores, el mismo pipeline se ejecuta en Python. En ningún caso se envía telemetría cruda al agregador FL ni se almacenan payloads de aplicación.
- **Capa 3 — Coordinación federada (simulada):** un gateway en PC agrega únicamente actualizaciones de parámetros de los `K_FL` contenedores y distribuye el modelo global. Las placas reciben el modelo exportado a TFLM y no participan en las rondas.

**Supuestos:** el agregador es *honest-but-curious* (no recibe datos crudos); los clientes simulados son honestos en el checkpoint y la evaluación de clientes comprometidos queda en la versión final. Los ataques considerados en el checkpoint son **tres familias**: *PUBLISH flooding*, *secuestro/suscripción no autorizada de tópico* y *anomalía de sesión* (KeepAlive, paquetes malformados o cambios de cadencia). El abuso de mensajes RETAIN se reserva para trabajo futuro. Los ataques propios se generan desde contenedores contra el broker y se etiquetan por ventana temporal.

**Observación del DUT:** un ESP32‑S3 conectado al broker solo ve su propio tráfico MQTT. Para que las features de protocolo sean observables, el gateway de captura escucha el tráfico autorizado del testbed, suscribe `#` en un entorno controlado y publica en `mirror/<node>/#` un sobre JSON/CBOR con `{source_client, topic, qos, retain, payload_len, ts, session_event}`. El DUT se suscribe únicamente a `mirror/<node>/#`; los eventos de conexión/desconexión y fallos de autenticación se obtienen de un log o plugin del broker y se publican en el mismo sobre. Si un evento no está disponible en el broker, la feature correspondiente se excluye del vector en la placa y se declara en limitaciones.

## 3.2 Arquitectura del sistema

```
                    ┌─────────────────────────────────────────────────────────┐
                    │  Broker MQTT (Mosquitto + ACL mínima; mTLS opcional)    │
                    │  telemetry/+   alerts/+   fl/global/weights             │
                    │  fl/<id>/update   mirror/<node>/#                       │
                    └───────▲──────────────────────────────▲──────────────────┘
                            │ PUBLISH / SUBSCRIBE          │ fl/global/weights
          ┌─────────────────┴──────────────┐   ┌───────────┴────────────────┐
          │ K_FL = 5 clientes FL simulados │   │ Gateway FL (PC)            │
          │ (contenedores Docker; ablación │   │ FedAvg base / FedProx      │
          │ K_FL = 3)                      │   │ ablación; calibración τ_k  │
          │ captura → ventana → features   │   │ Validación + selección     │
          │ → entrenamiento local → update │   │ CBOR / chunks 1–4 KB       │
          └────────────────────────────────┘   └────────────────────────────┘
                            │ modelo global exportado (TFLM INT8, fuera de banda)
          ┌─────────────────▼─────────────────────┐   ┌─────────────────────────┐
          │ N_placas = 2 × ESP32‑S3 N16R8         │◀──│ Gateway de captura (PC) │
          │ recibe mirror/<node>/# (metadatos)    │   │ escucha tráfico         │
          │ captura → ventana → features          │   │ autorizado → publica    │
          │ → TFLM INT8 → score → umbral τ_k      │   │ sobre en mirror/<node>/#│
          │ → alerta (solo inferencia)            │   │ (sin payload)           │
          └───────────────────────────────────────┘   └─────────────────────────┘
```

**Figura 1 (por generar):** diagrama anterior en formato vectorial (`figures/arquitectura.pdf`), con leyenda de tópicos y tamaños de payload.

**Flujo de inferencia en el nodo físico:** el firmware recibe el sobre de metadatos de `mirror/<node>/#`, mantiene una ventana deslizante de `W = 50` mensajes/segundos por cliente-tópico, calcula el vector de `d = 12` características, ejecuta el modelo INT8 en TFLM y compara el error de reconstrucción (o la distancia al prototipo más cercano, si se habilitara en el futuro) contra un umbral `τ_k` calibrado localmente con datos benignos de validación. Si supera el umbral, publica una alerta ligera (`clientId`, `topic_hash`, `score`, `timestamp`) en `alerts/<node>`. **El payload de telemetría no sale del nodo hacia el agregador FL.** La placa no actualiza pesos ni prototipos por retropropagación.

**Flujo federado (simulado en contenedores):** en cada ronda `t`, el gateway publica `fl/global/weights` (fragmentado, QoS 1). Cada cliente simulado `k` entrena localmente sobre su partición no‑IID y devuelve a `fl/<id>/update` un vector compacto de parámetros/estadísticas. El agregador base es FedAvg [A23]:

$$w_{t+1} = \sum_{k=1}^{K_{\mathrm{FL}}}\frac{n_k}{n}w_k$$

Como ablación de heterogeneidad se evalúa FedProx [A24], que añade el término proximal:

$$\min_{w}\; \sum_{k=1}^{K_{\mathrm{FL}}}\frac{n_k}{n}F_k(w) + \frac{\mu}{2}\lVert w - w_t\rVert^{2}$$

con `μ = 0.01` fijo antes de evaluar. **La personalización operativa es la calibración local del umbral `τ_k`** en cada cliente simulado o nodo físico, usando un percentil de las puntuaciones benignas de su conjunto de validación (principal `p = 95`). Los prototipos EMA, la ponderación por similitud [A4] y el agrupamiento [A3] no se implementan en el checkpoint; se documentan como trabajo futuro. **El modelo global final se exporta a INT8 (TFLM) y se despliega en las 2 placas; las placas no envían actualizaciones al gateway.**

## 3.3 Características MQTT (diseño consciente del presupuesto)

Se priorizan características calculables en enteros o coma fija sobre una ventana de `W = 50` mensajes (principal; `W = 100` como sensibilidad), sin almacenar cargas útiles. Todas se calculan sobre el sobre de metadatos de `mirror/<node>/#`; las que dependen de eventos de sesión requieren el log/plugin del broker y se excluyen si esa vía no está implementada.

| Grupo | Características | Ataque que ayudan a revelar | Observabilidad |
|---|---|---|---|
| Cadencia | tasa PUBLISH, tasa SUBSCRIBE, ratio PUBLISH/SUBSCRIBE, media y desviación del intervalo interllegada | Flooding, enumeración de tópicos | Sobre `mirror` |
| Tópico | longitud media, profundidad (`/`), número de tópicos distintos, entropía de tópicos, coincidencia con prefijo autorizado | Secuestro, suscripción masiva | Sobre `mirror` |
| Cabecera MQTT | distribución de QoS, proporción de flags RETAIN y WILL, `Remaining Length` medio/desviación, ratio de paquetes duplicados | Abuso RETAIN (futuro), malformados, replay | Sobre `mirror` |
| Sesión | entropía de `clientId`, tasa de conexiones/desconexiones, `KeepAlive` declarado, ratio de fallos de autenticación | Spoofing, abuso de sesión | Log/plugin del broker |
| Agregados de flujo (opcional) | bytes/s, paquetes/s, ratio entrada/salida | Compatibilidad con NF-ToN-IoT-v3 / NF-BoT-IoT-v3 | Fuera del DUT; solo análisis en PC |

**Selección final:** `d = 12` features elegidas por importancia *offline* (SHAP/Gini sobre el baseline de entrenamiento), con `d = 8` y `d = 16` como sensibilidad si el tiempo lo permite; se contrastan con el presupuesto del MCU. Se descartan explícitamente timestamps absolutos, direcciones IP y puertos que identifiquen el escenario de captura y provoquen fuga de datos. La lista exacta de las 12 columnas y su orden se congela en `src/features.py` antes de entrenar.

## 3.4 Modelo candidato, compresión y protocolo energético

**Modelo principal (vía mínima):** autoencoder denso `d → 32 → 16 → 8 → 16 → 32 → d` con activaciones ReLU en codificador y tanh/sigmoid en la salida, entrenado **solo con tráfico benigno** (AD semisupervisada); las entradas se estandarizan con estadísticas calculadas solo en entrenamiento. Puntuación de anomalía: `s(x) = ||x − x̂||₂²`, con umbral `τ_k` calibrado por percentil sobre datos de validación benignos del cliente simulado o de la placa `k`.

**Alternativa ligera (trabajo futuro):** proyección a embeddings de 16–32 dimensiones + prototipos normales por prefijo de tópico con EMA [A15], sin decoder. No forma parte del checkpoint; si se evalúa en la versión final, se reportará como comparación separada.

**Optimización para ESP32‑S3 N16R8:** post-training quantization a INT8 con TFLM [A25], activación del kernel optimizado `esp-nn` (ESP32‑S3) y **poda global en lugar de poda por capa**, siguiendo la evidencia de [A7] sobre *input-layer starvation*. Tras cualquier poda se recalculan las estadísticas de normalización con datos benignos sin etiquetar. Se reportan flash, SRAM pico (`esp_get_free_heap_size()` + `heap_caps_get_minimum_free_size()`), latencia p50/p95 y energía por inferencia.

**Protocolo energético obligatorio (INA219 + Arduino UNO):**

1. **Montaje:** fuente regulada de 3.3 V → `VIN+` del INA219 → `VIN−` → pin `3V3` del ESP32‑S3 DUT; GND de fuente, DUT, INA219 y Arduino UNO en común. INA219 `VCC` a 5 V del Arduino UNO; `SDA` = A4 y `SCL` = A5 del Arduino UNO; Arduino UNO conectado a la PC por USB. La placa DUT no tiene USB conectado durante la medición. Se verifica polaridad y tensión con multímetro antes de energizar y se comprueba que la fuente soporta los picos de Wi‑Fi (~340 mA; usar fuente de ≥500 mA).
2. **Frontera medida:** riel de 3,3 V del DevKit (pin `3V3`) con USB desconectado; incluye el conjunto alimentado por ese riel, no exclusivamente el chip. No incluye el Arduino UNO ni la fuente; el INA219 se alimenta desde el Arduino para no cargar al DUT.
3. **Reposo:** con Wi‑Fi apagado, modelo cargado y sin ejecutar inferencias, registrar `I_idle` durante tres ventanas de 10 s; usar la media.
4. **Inferencias:** ejecutar `N_inf ≥ 1000` inferencias consecutivas sobre vectores de entrada prealmacenados en flash/RAM (Wi‑Fi apagado durante la ventana), midiendo `t_total` con `esp_timer_get_time()`. Repetir el bloque tres veces.
5. **Cálculo:** `P_activa = V · I_activa`, `P_idle = V · I_idle`, `E_inf = (P_activa − P_idle) · t_total / N_inf`. Reportar media, desviación estándar e incertidumbre combinada de tres repeticiones, junto con la resolución del INA219 y la diferencia frente a una referencia de multímetro. Nombrar la métrica como «energía por inferencia estimada a partir de corriente media medida con INA219», no como medición directa de energía.
6. **Alcance:** la medición aísla inferencia TFLM + cómputo de features sobre vectores prealmacenados; **no mide la radio Wi‑Fi ni la captura en tiempo real**. Si la placa se reinicia durante la prueba, se documenta y se aumenta la capacidad de la fuente antes de repetir.

## 3.5 Conjuntos de datos y protocolo de validación

| Fuente | Rol en el checkpoint | Observación |
|---|---|---|
| **MQTTset [A21]** | Fuente principal de tráfico MQTT benigno + flooding/DoS | Semántica MQTT preservada |
| **Testbed propio (Mosquitto + `K_FL` contenedores + 2 ESP32‑S3)** | Validación en tiempo real y captura de ataques controlados | 3 familias (flooding, topic-hijack, anomalía de sesión), 3–4 variantes; generados desde contenedores; etiquetado por ventana |
| **NF-ToN-IoT-v3 / NF-BoT-IoT-v3 [A22]** | Evaluación complementaria de comportamiento general y comparabilidad | Sin semántica MQTT: **no** se usan para justificar afirmaciones específicas de MQTT |
| **CICIoT2023 / CICIoMT2024** | Reservado para versión final (ataques MQTT adicionales) | — |
| **GothX [A12]** | Reservado para generar tráfico reproducible en versión final | — |

**Unidad de análisis:** en MQTTset y el testbed propio, cada fila es una ventana de comportamiento MQTT con `window_id`, `session_id`, `capture_id`, `scenario_id`, `client_id`, `timestamp` y etiqueta; en NF-ToN-IoT-v3 y NF-BoT-IoT-v3, cada fila es un flujo NetFlow con su identificador de captura. Las ventanas solapadas se marcan como tales.

**Protocolo anti-fuga (dos esquemas separados, nunca mezclados):**

- **(a) Split temporal con *purge*:** ordenar por tiempo y dividir 70 % / 15 % / 15 %. En cada frontera se elimina un *purge* de al menos `W` ventanas y se verifica que ninguna sesión o ventana solapada cruce entre entrenamiento y prueba. Se reporta como evaluación de generalización temporal, declarando que proviene de las mismas capturas.
- **(b) Split agrupado por escenario/captura:** `GroupShuffleSplit` usando `capture_id` o `scenario_id` como grupo, de modo que **ninguna captura o escenario aparezca a la vez en entrenamiento y prueba**. Se reporta como evaluación de generalización a capturas no vistas.

Se eliminan duplicados exactos y atributos identificativos del escenario. **Queda prohibido el split aleatorio a nivel de fila.** La Tabla 1 de `04_resultados_preliminares_plantilla.md` reporta ambos esquemas por separado.

**Partición no-IID para FL:** asignar a cada cliente simulado `k` un subconjunto dominado por un prefijo de tópico, un tipo de sensor o una franja temporal distinta; documentar la distribución de clases por cliente (conteo por escenario o τ de Dirichlet) para que la heterogeneidad sea reproducible. La configuración principal usa `K_FL = 5` clientes en contenedores; la ablación usa `K_FL = 3`. Las `N_placas = 2` placas físicas no participan en el entrenamiento.

## 3.6 Métricas, baselines, parámetros fijos y ablaciones

**Métricas de detección:** macro-F1, *balanced accuracy*, PR-AUC, **recall por tipo de ataque** (flooding, topic-hijack, anomalía de sesión) y **FPR a presupuesto fijo de alertas** (≤ 1 alerta/hora/nodo cuando la duración de captura lo permita; en su defecto, FPR a umbral `τ_k` con percentil 95). Se prioriza macro-F1, balanced accuracy y FPR sobre accuracy por el desequilibrio extremo de clases [A6], [A7]. Cada métrica se reporta como media ± desviación estándar sobre 3 semillas (42, 43, 44) e intervalo de confianza del 95 % por bootstrap en prueba.

**Métricas de despliegue:** flash ocupada (KB), SRAM pico (KB), latencia de inferencia p50/p95 (ms), latencia extremo-a-alerta (ms), energía por inferencia (mJ) medida con INA219 + Arduino UNO, tamaño de actualización (bytes/ronda/cliente simulado, tópico `fl/<id>/update`) y rondas hasta alcanzar el F1 objetivo.

**Baselines obligatorios:**

1. **Centralizado** (techo): mismo modelo entrenado con todos los datos en PC; reportar FP32 e INT8.
2. **Local-only**: cada cliente simulado entrena/calibra únicamente con sus datos, sin federación.
3. **Reglas de protocolo + ACL mínima**: baseline sin ML sobre la ACL obligatoria del testbed, para cuantificar el valor añadido del detector de comportamiento.
4. **No federado ligero**: Isolation Forest o autoencoder ejecutado en PC sin agregación (si el tiempo lo permite; si no, se declara ausencia).
5. **FedAvg + `τ_k` local (propuesto)** frente a **FedProx + `τ_k` local (ablación de heterogeneidad)**.

**Parámetros fijos del checkpoint** (se congelan antes de evaluar y no se ajustan con el conjunto de prueba):

| Parámetro | Valor principal | Sensibilidad / ablación |
|---|---:|---|
| `K_FL` | 5 | 3 |
| `W` (ventana) | 50 mensajes | 100 |
| `d` (features) | 12 | 8, 16 si hay tiempo |
| `μ` (FedProx) | 0.01 | no se barre |
| Percentil de `τ_k` | 95 | 90, 99 si hay tiempo |
| Rondas FL | 20 | hasta 20; se reporta convergencia |
| F1 objetivo (criterio de parada) | macro-F1 = 0.80 | — |
| Semillas | 3 (42, 43, 44) | — |
| `N_inf` energía | ≥ 1000 por repetición | 3 repeticiones |

**Ablaciones previstas para la versión final:** con/sin features semánticas MQTT · INT8 vs FP32 · poda global vs por capa · `K_FL = 3` frente a `K_FL = 5` · IID vs no-IID · ruido diferencial `ε` · cliente malicioso (model poisoning) y agregación selectiva [A20] · prototipos EMA/similitud/agrupamiento.

## 3.7 Ética, validez y límites

Los datos experimentales se generan en un testbed controlado o provienen de conjuntos públicos anonimizados; no se captura tráfico de terceros. Se reportan explícitamente como **resultados preliminares** con `K_FL = 5` principal (`K_FL = 3` ablación), `N_placas = 2` placas y un único modelo de placa. Se declaran las amenazas a la validez: (i) realismo del tráfico benigno frente a producción; (ii) representatividad limitada de los ataques propios —tres familias, sin RETAIN ni ataques cero-día/evasivos—; (iii) ausencia de evaluación adversarial, de privacidad diferencial y de deriva a largo plazo (*concept drift*); (iv) generalización a otros brokers y variantes de ESP32‑S3; (v) la federación se simula en contenedores sobre un mismo host, por lo que no reproduce Wi‑Fi, latencia de red real ni restricciones de cómputo/energía de un nodo físico; las placas solo validan inferencia; (vi) el split temporal con *purge* comparte capturas entre particiones por construcción, mientras que el split agrupado por captura es la prueba más estricta de generalización y ambas deben reportarse por separado; (vii) la energía se mide solo sobre el riel de 3,3 V con Wi‑Fi apagado y vectores prealmacenados: no incluye radio ni captura en tiempo real ni la incertidumbre completa del INA219; (viii) `K_FL` pequeño (3–5) y dos placas limitan la extrapolación a federaciones grandes.
