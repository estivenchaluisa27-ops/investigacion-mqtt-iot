# Detección de anomalías MQTT con TinyML en una ESP32-S3 y aprendizaje federado simulado: estudio preliminar

## Resumen

Este estudio evalúa la detección de anomalías MQTT con un autoencoder TinyML en una ESP32-S3 (N16R8) y aprendizaje federado (FL) simulado en PC (K=5, ablación K=3, 10 semillas), con datos de MQTTset [21] y de un banco controlado local, no de campo. En MQTTset, AE12 y una regla bidireccional sobre `payload_len_mean` casi empatan a FPR ≈ 1 % y se detectó fuga por captura. En el banco, un AE de 9 señales no superó a Alt-Z4 ni a MQTT-HSD; HSD destacó en deriva, sin demostrar superioridad. En FL no-IID K=5, local-only superó a FedAvg en cobertura (Δ −10,04 pp) y en FA/h; en IID fueron equivalentes. En AE12 la personalización se limitó al umbral τ_k local, según el plan; no se midió su efecto frente a un umbral global. FP32 cumplió la paridad Keras/TFLite y PC/placa e INT8 no. En una sola placa, el modelo ocupa 11 888 B, la arena 1 288 B y la inferencia tarda 131 µs (p50), sin extraer características. La energía queda [[POR MEDIR]]. No se afirma superioridad del AE, de FedAvg ni de HSD.

**Palabras clave:** MQTT; TinyML; ESP32-S3; aprendizaje federado; detección de anomalías; estudio preliminar.

---

## 1. Introducción

Los sistemas IoT basados en MQTT publican y suscriben telemetría mediante un broker; la misma flexibilidad del protocolo permite abusos de tópicos, suscripciones, QoS y cadencia de publicación. Un detector en el nodo debe operar con memoria, cómputo y energía limitados, mientras que un detector centralizado añade latencia y expone los datos. Este trabajo estudia dos preguntas relacionadas: si la inferencia TinyML cabe en una placa ESP32-S3 y si conviene federar el modelo entre nodos heterogéneos o entrenar cada nodo por separado.

La pregunta original del plan es:

> ¿Puede un nodo ESP32-S3 ejecutar inferencia TinyML cuantizada en tiempo real sobre firmas de comportamiento de tráfico MQTT, y puede un esquema de aprendizaje federado personalizado —simulado con `K_FL = 5` clientes en contenedores (ablación `K_FL = 3`) sobre un broker MQTT— superar al entrenamiento puramente local bajo tráfico no-IID, sin transmitir telemetría cruda y dentro de un presupuesto medible de memoria, latencia y energía?

Los objetivos son:

1. Medir en una ESP32-S3 la paridad numérica, la memoria y la latencia de inferencia del modelo, y dejar preparada —sin medirla aún— la energía.
2. Comparar, en aprendizaje federado simulado en PC, el entrenamiento local por nodo frente a FedAvg bajo particiones no-IID e IID, a igual presupuesto de falsas alarmas.
3. Examinar el límite del autoencoder frente a ataques MQTT de alta imitación y presentar MQTT-HSD como respuesta a ese límite, sin dar por demostrada su superioridad.
4. Diagnosticar la validez de los resultados iniciales en MQTTset, en particular la posible separación por captura de origen.

---

## 2. Estado del arte

Se revisaron 36 referencias (25 de la revisión inicial de 2024–2026 y clásicas, más 11 incorporadas desde el cierre de v1). Todas las cifras citadas provienen de los resúmenes o textos enlazados; la lista completa con enlaces y estado de verificación está en la sección 8.

**IDS y anomalías en MQTT.** Pang y Li [11] aplican LSTM con atención sobre MQTTset, MQTT, BoT-IoT e IoT-23; el modelo es pesado y no está orientado a un microcontrolador. Binh et al. [2] validan en P4/BMv2 una defensa de sesión MQTT con 98 % de verdaderos positivos y latencia sub-milisegundo, pero requiere un plano de datos programable. Alshehri y Tunc [1] combinan FL, Zero Trust y mTLS sobre Raspberry Pi con F1 = 0,9091 y ROC-AUC = 1,0, sin despliegue en MCU. ARTEMIS [26] detecta desviaciones del comportamiento normal de dispositivos suscritos a tópicos MQTT bajo ataques MQTT. ADRIoT [27] usa en el borde captura, preprocesamiento y detectores dedicados por tipo de dispositivo (LSTM autoencoder no supervisado), de modo que el perfilado por dispositivo/cliente ya existe. MISSION [28] consolida flujos MQTT con conciencia de proceso, redescubre procesos predefinidos y detecta dos ataques en una red IoT simulada. MGIDS [29], un IDS híbrido por grafo para tráfico cifrado y no cifrado, declara que no aborda explícitamente escenarios adversarios ni de envenenamiento y deja la deriva de concepto a largo plazo como trabajo futuro. Alsabbagh et al. [35] documentan ataques con un cliente MQTT rogue en IIoT y mitigaciones por ACL, MAC, mTLS y monitorización. GothX [12] aporta tráfico MQTT reproducible y etiquetado; MQTTset [21] sigue siendo el conjunto público específico más usado, mientras que los conjuntos de flujo estándar [22] no conservan la semántica de tópicos MQTT. EdgeStream [13] propone analítica de flujo en el borde con MQTT, pero no TinyML ni federación; el texto recuperado de [13] contiene «92,8 %» sin unidad y esa cifra no se usa.

**TinyML en microcontroladores.** TFLM [25] permite ejecutar modelos pequeños en MCU. ArrythML [5] usa un autoencoder INT8 con TFLM en ESP32-S3 para ECG: aproximadamente 180 KB, 9 ms y F1 = 0,79. Bhattarai et al. [14] reportan una CNN INT8 de 3,32 KB de SRAM y 74,68 % de exactitud en un enlace óptico. Zewail et al. [15] validan prototipos contrastivos con actualización EMA en ESP32-S3 para audio, con 82,35–95 % de exactitud, pero sin federar el modelo. Bonazzi et al. [10] advierten que, en diez dispositivos de menos de un vatio, la latencia depende del tráfico de memoria y no solo de los MACs. La revisión de Samanta et al. [9] señala que la cuantización ronda el 50 % y que los estudios reportan de forma inconsistente flash, RAM, latencia y energía.

**Aprendizaje federado heterogéneo y robustez.** FedAvg [23] y FedProx [24] son las referencias base. Ofeidis et al. [3] (CLAD) obtienen +30 % relativo con 80 % de clientes sin etiquetas y la mitad de coste comunicacional. Vitale et al. [4] reportan +46,52 % de F1 frente a entrenamiento local aislado y −51,24 % de falsos positivos frente a FedAvg en procesos industriales; su resultado favorable a la federación corresponde a otro banco, otra tarea y otra formulación, y no contradice directamente el resultado negativo de este estudio. Liu et al. [6] identifican la heterogeneidad no-IID, la escasez de etiquetas y la ausencia de benchmarks federados como retos abiertos. Milasheuski et al. [16] muestran que compartir solo el decoder en modelos generativos iguala a la federación completa con menor coste; Bandaru et al. [17] estudian el compromiso latencia–precisión en LPWAN con SCAFFOLD; Kamiguchi y Nishio [20] proponen agregación selectiva para actualizaciones contaminadas. Nguyen et al. [33] estudian envenenamiento y backdoor en IDS IoT basados en FL, y Yang et al. [34] el label-flipping con detección ligera de participantes anómalos; en este estudio el envenenamiento no se evaluó. Biswas [7] muestra *input-layer starvation*: la poda uniforme al 80 % reduce el macro-F1 de 0,542 a 0,271 en CICIoT2023. North et al. [18] logran tasas de evasión del 61,9–98,3 % contra IDS desplegados en Raspberry Pi 3B+ usando DQN; Coutinho et al. [19] muestran que las redes *weightless* también son vulnerables a perturbaciones. Liang [8] propone SECUREVENT, una arquitectura híbrida de CEP, IA y FL validada solo con flujos de eventos sintéticos.

**Deriva de concepto.** ADTCD [30] propone detección adaptativa ante deriva en IoT y discute latencia de actualización, peso desigual de datos nuevos y *self-poisoning* por auto-actualización. Qiao et al. [31] analizan la deriva con proyección residual dinámica para botnets y reportan mejoras del 15–26 % frente a modelos sin análisis de deriva en Bot-IoT. La revisión sistemática de Abdulrahaman et al. [32] confirma que la deriva en detección de anomalías IoT tiene literatura metodológica amplia; la deriva, por tanto, no es novedad atribuible a este trabajo.

**Hueco.** El perfilado por cliente/dispositivo ya existe [26–29] y la deriva está ampliamente estudiada [30–32]. PRISM-MQTT [36] es el trabajo más próximo a este estudio en MQTT de borde: separa vistas de protocolo, usa z-scores robustos normalizados por deriva, umbral conformal y actualización de baseline acotada con CUSUM; pero es un *preprint* no revisado por pares, con evidencia solo de emulador, y advierte de que los ataques lentos pueden ser absorbidos por la adaptación. MGIDS [29] declara no abordar envenenamiento ni deriva a largo plazo, y el envenenamiento en FL para IDS IoT ya tiene literatura [33, 34]. En la búsqueda acotada [1–36] no se identificó un estudio revisado por pares que reúna a la vez: (i) características de sesión MQTT con perfilado por cliente, (ii) inferencia TinyML medida en ESP32-S3 con paridad PC/placa, (iii) comparación local-only frente a FL en no-IID e IID con diferencia pareada y presupuesto de FA/h fijado antes de evaluar, y (iv) diagnóstico anti-atajo con datos controlados. Este estudio cubre solo parcialmente (i)–(iii), con una placa, sin energía y con FL simulado en PC; no presenta el perfilado por cliente como novedad ni afirma la inexistencia universal de estudios similares.

---

## 3. Metodología

### 3.1 Datos y bloques

**MQTTset [21].** 62 451 ventanas no solapadas de 50 mensajes: 61 274 benignas y 1 177 de ataque (malaria 1 089; malformed 34; bruteforce 29; slowite 20; flood 5). Particiones anti-fuga temporal 70/15/15 con purga de 50 mensajes (43 715/9 367/9 269 ventanas; 63 ataques en test) y agrupada por día/captura (49 020/8 754/4 677; 1 123 ataques en test). Este bloque se usó para el diagnóstico de atajo, no para el FL.

**Banco controlado.** Capturas nuevas generadas por el equipo contra un broker local. **No es tráfico de campo ni de producción.** Los bloques `conf42_ben_a–d` (128 clientes benignos nuevos cada uno; 512 clientes y 313,765 h en total) fueron la validación benigna de HSD frente a Alt-Z4 y se reutilizaron después en el AE9 exploratorio y en el FL (entrenamiento `conf42_ben_a`, calibración `conf42_ben_c`, prueba benigna `conf42_ben_b`); esta reutilización entre estudios se declara en la sección 6. Las escalas y CDF de HSD/Alt-Z4 y sus umbrales vienen de la calibración histórica `cal10i–l`, no de `conf42`.

El bloque de ataque del FL, `attack_conf47`, es nuevo para ese estudio: 106 clientes (90 atacantes y 16 benignos base), 4 397 ventanas y 742 etiquetadas de ataque. La cobertura primaria del FL usa 80 atacantes y excluye el control nulo FL-CMP-C (sección 3.3).

### 3.2 Ventana, características y etiquetado

La ventana es de 50 mensajes no solapados. Una ventana es de ataque si contiene **al menos un mensaje de ataque**. Las 12 características son de metadatos, sin contenido del payload: `publish_rate`, `subscribe_rate`, `inter_arrival_mean_ms`, `inter_arrival_std_ms`, `topic_len_mean`, `topic_depth_mean`, `distinct_topics`, `topic_entropy`, `qos_mean`, `retain_ratio`, `payload_len_mean` y `payload_len_std`. Los estadísticos de flujo están inspirados en el conjunto estándar de [22], adaptados a MQTT.

### 3.3 Ataques: dos generadores con nombres distintos

Los ataques del FL y los de HSD provienen de generadores distintos y **no comparten niveles**. Se les dan nombres distintos en todo el documento; las etiquetas internas originales constan en el Anexo A.

**Tabla 1. Ataques del FL (generador `fase1_v47_capture.py`, verificado).** Tres familias × tres variantes; 10 clientes por celda. En todos los casos hay 1 250–2 000 publishes benignos previos y luego la fase post.

| Nombre | Familia | Definición verificada en el generador |
|---|---|---|
| FL-INU-A | Inundación | Tópico nuevo `lab/<cid>/x0`; intervalo post uniforme 12–20 ms; payload 24 ± 2 B; QoS 0, retain 0. |
| FL-INU-B | Inundación | Tópicos propios; intervalo post = base × factor uniforme 0,35–0,50; payload, QoS y retain como el benigno. |
| FL-INU-C | Inundación | Tópicos e intervalo propios como el benigno; cada 50 publishes post, ráfaga de 5 publishes extra a 2 ms en el mismo tópico (solo la ráfaga se etiqueta ataque). |
| FL-CMP-A | Compromiso | Tópicos nuevos `lab/<cid>/c0–c5`; payload con media ×2; QoS con p = 0,5 y retain con p = 0,2. |
| FL-CMP-B | Compromiso | Tópicos propios; payload con media +8 B; QoS con p = 0,5 y retain con p = 0,2. |
| FL-CMP-C | Compromiso | Tópicos propios en ciclo determinista (`post_count mod n`); offsets de payload por tópico de ±3 B compensados a media cero. **Control nulo del FL: fuera de la cobertura primaria (80 clientes) y reportado aparte.** |
| FL-SUS-A/B/C | Suscripción | Publishes benignos propios en toda la sesión; SUBSCRIBE a un único destino ajeno fijo con QoS 0 cada 8 (A), 16 (B) o 25 (C) publishes post. En la fase post sustituye a la suscripción autorizada, que solo ocurre en el pre. |

**Tabla 2. Ataques HSD (generador `fase1_v35_ladder.py` vía `fase1_v42_capture.py`, verificado).** Cuatro variantes detectables (24 clientes cada una) más un control nulo (16 clientes); cambio tras un warm-up limpio.

| Nombre | Definición verificada en el generador |
|---|---|
| HSD-NUL | Mímica exacta: mismos marginales y mismo instante de cambio que el benigno emparejado; solo cambia el sufijo del tópico propio (`c{k}` frente a `d{k}`). **Control nulo de HSD: excluido de la cobertura primaria y reportado aparte.** |
| HSD-SEC | Misma cardinalidad y marginales de tópico, pero secuencia post en bloques: el mismo tópico se repite durante bloques de 8 publishes. |
| HSD-COND | Mismos marginales globales, pero payload, QoS y retain condicionados al tópico: offsets de payload por tópico que preservan las medias globales (η² payload–tópico > 0 en ataque). |
| HSD-DER | Deriva gradual tras el cambio: tasa +30 % efectivo (el intervalo se divide por 1 + 0,30·progreso) y payload +6 B lineales, con la misma cardinalidad de tópicos. |
| HSD-APR | Publicación en el espacio de tópicos de otro cliente (`lab/<objetivo>/t{k}`). |

### 3.4 Detectores

**AE12.** Autoencoder denso 12→32→16→8→16→32→12, entrenado solo con benignos; el score es el MSE de reconstrucción. En FL se entrenó por nodo (local-only) o se agregó con FedAvg. El umbral τ_k se calibró por nodo con `conf42_ben_c` a 0,8 FA/h *tie-aware* como métrica principal y el percentil 95 solo como descriptivo. **En AE12 la personalización se limitó al umbral τ_k local, según el plan; no se midió su efecto frente a un umbral global.**

**AE9 (exploratorio).** Autoencoder sobre 9 señales derivadas: `s_cond` = MA4(`payload_topic_eta2`), `s_seq` = `topic_repeat_run_mean_frac`, y desviaciones por cliente `MA4(clip4(|x − mediana de las primeras 20 ventanas| / σ_global))` de `publish_rate`, `payload_len_mean`, `inter_arrival_mean_ms`, `qos_mean`, `retain_ratio`, `subscribe_rate` y `topics` (media de las desviaciones de `distinct_topics` y `topic_entropy`), con escalas estimadas solo en `conf42_ben_c+d`. Se probaron tres arquitecturas × tres semillas y se seleccionó `ae9_l` (9-64-32-8-32-64-9, 5 969 parámetros) solo por FA/h benigna, sin mirar el ataque. Se puntúan ventanas `window_index >= 23`, con umbral a 0,8 FA/h realizada en calibración.

**Regla de tópicos.** Marca una ventana si contiene al menos un **PUBLISH** cuyo tópico cae fuera de `lab/<client_id>/` (`foreign_namespace_share > 0`). No inspecciona el payload, no evalúa SUBSCRIBE y no detecta cambios entre tópicos propios. Se aplica con OR por igual a AE9, AE12, Alt-Z4 y HSD en la Tabla 4; explica por sí sola HSD-APR en todos los métodos.

**MQTT-HSD: las tres puntuaciones.** HSD no usa ningún autoencoder. Para cada cliente usa una línea base = mediana de las primeras 20 ventanas y descarta las ventanas 0–22 (la primera ventana puntuable es la 23):

- `s_cond` (acoplamiento payload–tópico): `payload_topic_eta2` es, dentro de la ventana, `1 − SS_dentro/SS_total` agrupando el `payload_len` por tópico (recortado a [0, 1]; 0 si `SS_total <= 1e-18`). `s_cond` es su media móvil de 4 ventanas (MA4).
- `s_seq` (secuencia de tópicos): `topic_repeat_run_mean_frac` es la longitud media de las rachas de publishes consecutivos con el mismo tópico dividida por el número de publishes de la ventana. Sin media móvil.
- `s_drift` (deriva): para `publish_rate` y `payload_len_mean`, `z_f(t) = min(|x_f(t) − base_f| / escala_f, 4)`, donde `escala_f` es la desviación estándar combinada de los residuos intra-cliente congelada en `cal10i–l` (0,185378 para `publish_rate`; 0,536871 para `payload_len_mean`); `z = media(z_rate, z_payload)` y `s_drift` es su MA4.

Cada puntuación se transforma a rango de cola con la CDF empírica congelada de `cal10i–l`: `u_j = (1 + #{cal: s_j <= x}) / (1 + n_cal)`. El score combinado es `S = max(u_cond, u_seq, u_drift)`; hay alarma si `S >= τ_S = 0,9997430230765277` o si la regla de tópicos se cumple.

**Alt-Z4.** Detector simple de |z| por cliente con el mismo suavizado que HSD en cada señal: baseline = mediana de las primeras 20 ventanas, escalas globales de `cal10i–l`, `z = |x − baseline| / escala` por señal (`payload_topic_eta2` ya con MA4, `topic_repeat_run_mean_frac` sin media móvil, `publish_rate` y `payload_len_mean` con |z| y luego MA4), score = máximo de los cuatro z, alarma si `>= τ_AltZ4 = 5,264852434933531` o si la regla de tópicos se cumple. Ninguno de los dos umbrales se recalibró con los datos de evaluación.

### 3.5 FL simulado y análisis pareado

Particiones: no-IID K=5 (principal), no-IID K=3 (ablación) e IID round-robin K=5 (control), asignadas por perfil benigno pre-ataque (KMeans en `conf42_ben_a`; atacante al centroide más cercano usando solo sus ventanas pre-cambio). Heterogeneidad entre nodos (η²): K=5, `publish_rate` 0,568, `payload_len_mean` 0,686, `distinct_topics`/`topic_entropy` 0,833; K=3, 0,720/0,006/0,757/0,757; IID, ≤ 0,063. El tamaño de nodo fue desigual (entrenamiento en K=5: 9,07–21,40 h por nodo en calibración).

El escalador local es propio de cada nodo (media/desviación de su bloque de entrenamiento; desviación < 1e-8 → 1). FedAvg agregó solo estadísticos suficientes por nodo (`n_k`, `μ_k`, `σ²_k`, varianza combinada), sin enviar ventanas crudas. Local-only entrenó 20 épocas con los datos de su nodo; FedAvg ejecutó 20 rondas × 1 época local, Adam 1e-3 nuevo en cada nodo y ronda (el estado del optimizador no se conserva ni se comparte), batch 1024 y MSE. Se usaron 10 semillas (42–51). La métrica principal es la cobertura por cliente de ataque (80 clientes, excluido FL-CMP-C) y la FA/h en 128 clientes benignos de `conf42_ben_b` (79,26 h). Δ = FedAvg − local; IC95 por bootstrap pareado de clientes (B = 10 000), estratificado por las 8 celdas de la cobertura primaria.

Criterios fijados antes de evaluar: FedAvg relevante si Δcobertura ≥ +5 pp con límite inferior del IC95 > 0 y límite superior del IC95 de ΔFA/h ≤ +0,25 FA/h; **local relevante** si Δcobertura ≤ −5 pp con límite superior del IC95 < 0 y límite inferior del IC95 de ΔFA/h ≥ −0,25 FA/h; equivalentes si ambos IC95 quedan dentro de [−5, +5] pp y [−0,25, +0,25] FA/h; en otro caso, no concluyente o compromiso. Nótese que la condición de FA/h de «local relevante» solo exige que FedAvg no mejore la FA/h en más de 0,25; un IC95 de ΔFA/h que incluya 0 cumple esa condición sin demostrar diferencia de FA/h (relevante para K=3, sección 4.3).

**Brazo secundario exploratorio:** FedAvg con escalador local por nodo y la misma agregación de pesos, solo en no-IID K=5. No forma parte del veredicto principal (sección 4.3 y discusión en la sección 5).

### 3.6 Protocolo HSD frente a Alt-Z4

La métrica principal fijada antes de evaluar es la diferencia pareada de cobertura HSD−Alt-Z4 por cliente, en 96 clientes de ataque y 6 359 ventanas post-cambio, excluyendo HSD-NUL. Éxito: Δcobertura ≥ +5 pp **y** límite inferior del IC95 > 0; además, el límite superior del IC95 de ΔFA/h debe ser ≤ +0,25 FA/h y cada método debe tener límite superior del IC95 Poisson de FA/h ≤ 1. HSD-DER es métrica secundaria fijada antes de evaluar y no decide el éxito. No se usa *point-adjust*. La comparación se hizo con umbrales congelados sobre validación benigna nueva (313,765 h).

### 3.7 Despliegue: paridad, placa y energía

Se partió de los dos modelos FL guardados y verificados por cliente: FedAvg semilla 45 y local-only semilla 42, nodo 0. La selección fue por menor FA/h en `conf42_ben_b`, por lo que esa FA/h **no es una estimación independiente** para esos dos modelos. Se convirtieron a TFLite FP32 y se verificó la paridad Keras/TFLite en `conf42_ben_b` con umbrales calibrados solo en `conf42_ben_c` a 0,8 FA/h: coincidencia ≥ 99,9 %, cobertura de alarmas de referencia ≥ 95 % y Pearson ≥ 0,999. Para INT8 se aplicaron los mismos criterios sobre el `.tflite` generado previamente; al no cumplirlos, **INT8 no se usó para detección** y solo se reporta como referencia de coste.

En una ESP32-S3 N16R8 (COM3, ESP-IDF 6.1.1, TFLM) se midió la paridad PC/placa sobre 8 192 ventanas benignas (4 096 de `conf42_ben_c` + 4 096 de `conf42_ben_b`; criterios: diferencia absoluta máxima ≤ 1e-4 y Pearson ≥ 0,99999), el flash de la aplicación, la arena, el incremento de heap, el stack HWM y la latencia p50/p95 de 3 repeticiones × 1 000 inferencias (3 000 invocaciones), con Wi-Fi/MQTT apagados. El firmware de banco ejecuta 3 repeticiones de IDLE/WORK con ≥ 1 000 inferencias y marcadores UART; **sin INA219 conectado, la energía queda [[POR MEDIR]]**, sin estimaciones. Latencia y energía miden solo `infer_score_scaled`; no incluyen la extracción de características ni el escalado previo.

### 3.8 Cambios respecto al plan original

| Plan original | Ejecutado | Motivo |
|---|---|---|
| 2 placas ESP32-S3 | 1 placa | Restricción de la fase |
| Inferencia INT8 en placa | FP32 en placa; INT8 solo referencia de coste | INT8 no cumplió la paridad numérica |
| `K_FL` en contenedores y broker MQTT | Simulación en PC en un proceso | No se evaluó comunicación real ni bytes por ronda |
| FedProx como ablación | No se evaluó | No se evaluó: sin brazo FedProx en el protocolo ejecutado |
| Personalización τ_k y variantes | Solo τ_k en AE12; escalador local como brazo exploratorio | No se evaluó τ_k frente a un umbral global |
| Energía obligatoria con INA219 | [[POR MEDIR]]; firmware listo | Sin INA219 conectado |
| Features de sesión ampliadas (KeepAlive, Remaining Length, WILL, client_id) | 12 features de ventana | Contrato reducido para MCU |
| Comparación centralizado/local/reglas | FL: local-only frente a FedAvg; AE9 frente a HSD/Alt-Z4 aparte | Alcance acotado por el protocolo |
| Tráfico real o de campo | MQTTset + banco controlado local | No hubo captura de campo |
| Todos los baselines en el bloque final | AE12/AE9 y comparadores HSD/Alt-Z4 | Se conservan los diagnósticos previos |

---

## 4. Resultados

### 4.1 MQTTset: evidencia de atajo

**Tabla 3. Atajo y fuga en MQTTset.** Separación temporal y agrupada por captura; umbral fijado por p99.

| Evaluación | Método | Balanced accuracy | FPR |
|---|---|---:|---:|
| Temporal, p99 | AE12 | 0,9951 | 0,0097 |
| Temporal, p99 | Regla bidireccional sobre `payload_len_mean` | 0,9946 | 0,0109 |
| Agrupada por captura, p99 | AE12 | 0,9952 | 0,0096 |
| Agrupada por captura, p99 | Regla bidireccional sobre `payload_len_mean` | 0,9956 | 0,0087 |

A FPR ≈ 1 %, AE12, Mahalanobis y PCA empatan en balanced accuracy (0,9951). La regla bidireccional sobre una sola característica iguala al AE.

**Fuga de captura:** 5 familias de ataque, una captura por familia; **0** ventanas de ataque dentro del rango temporal benigno; **100 %** de las ventanas de ataque tienen al menos una característica fuera del rango benigno p0,5–p99,5 (media de 7,40 a 10,00 de 12 características según la familia). El Random Forest identifica la captura de origen con exactitud 0,99995 y macro-F1 0,9895; los días benignos quedan en 0,131/0,125 (azar 0,125).

Lectura: el «éxito» en MQTTset refleja en gran parte la captura de origen y no una detección generalizable de ataques. Es un diagnóstico de validez, no un resultado de detector.

### 4.2 Límite del autoencoder con 9 señales

**Tabla 4. AE9 frente a Alt-Z4 y MQTT-HSD (exploratoria, datos ya vistos).** Cobertura en ventanas post-cambio; umbral a 0,8 FA/h realizada en calibración; todos incluyen la regla de tópicos con OR. La cobertura global **excluye HSD-NUL** (control de mímica exacta de la Tabla 2); no excluye FL-CMP-C, que pertenece al generador del FL (Tabla 1) y no forma parte de esta tabla.

| Método | Cobertura global (excl. HSD-NUL) | HSD-SEC | HSD-COND | HSD-DER | HSD-APR | HSD-NUL (control) | FA/h benigna |
|---|---:|---:|---:|---:|---:|---:|---:|
| AE9 (`ae9_l`, 5 969 p, media 3 semillas) | 58,10 % | 95,65 % | 36,02 % | 15,48 % | 96,30 % | 0,01 % | 0,402 (semillas 0,475/0,572/0,158) |
| AE12 (media 3 semillas) | 21,48 % | 0,05 % | 0,10 % | 0,15 % | 96,30 % | 0,14 % | 0,930 (semillas 0,962/0,865/0,962) |
| Alt-Z4 | 79,43 % | 95,65 % | 81,87 % | 42,69 % | 96,30 % | 0 % | 0,706 [0,536–0,913] |
| MQTT-HSD | 89,41 % | 95,69 % | 90,33 % | 74,83 % | 96,30 % | 0,05 % | 0,585 [0,431–0,775] |

Entre paréntesis constan los valores de FA/h por semilla, no un IC95 de la media: **no se calculó IC95 bootstrap entre semillas** para AE9 ni AE12. Los intervalos [0,536–0,913] y [0,431–0,775] de Alt-Z4 y HSD son IC95 Poisson de cada método. Cobertura de AE9 frente a Alt-Z4: Δ −21,33 pp [−23,89, −18,80]; frente a HSD: −31,30 pp [−34,64, −27,99]; Alt-Z4 frente a HSD: −9,97 pp [−11,61, −8,42].

**Lectura.** El AE9 no fue competitivo: pierde sobre todo en HSD-COND y HSD-DER, y su cobertura global queda por debajo de Alt-Z4 y de MQTT-HSD. La regla de tópicos explica HSD-APR en todos los métodos; todos detectan HSD-SEC cerca del 95,7 %. MQTT-HSD destaca en HSD-DER (74,83 % frente a 42,69 % de Alt-Z4), pero esa diferencia no se usó aquí para declarar superioridad. El resultado es **exploratorio** (datos ya vistos), no confirmatorio.

### 4.3 FL simulado: local-only frente a FedAvg

**Tabla 5. Cobertura y FA/h en FL simulado.** 10 semillas (42–51), AE12, umbral τ_k local a 0,8 FA/h fijado antes de evaluar. Δ = FedAvg − local; IC95 bootstrap pareado de clientes, B = 10 000, estratificado por celda.

| Partición | Método | Cobertura primaria | Δ cobertura (pp) [IC95] | FA/h (79,26 h) | Δ FA/h [IC95] | Veredicto registrado |
|---|---|---:|---:|---:|---:|---|
| no-IID, K=5 | local-only | 48,22 % | — | 0,966 | — | — |
| no-IID, K=5 | FedAvg | 38,17 % | **−10,04** [−13,73, −6,51] | 1,141 | **+0,174** [+0,047, +0,295] | **local relevante** |
| no-IID, K=3 | local-only | 54,28 % | — | 0,939 | — | — |
| no-IID, K=3 | FedAvg | 38,57 % | **−15,71** [−19,51, −12,23] | 1,040 | +0,101 [−0,020, +0,219] | **local relevante**; ΔFA/h no concluyente |
| IID, K=5 | local-only | 36,06 % | — | 1,099 | — | — |
| IID, K=5 | FedAvg | 36,96 % | +0,90 [−1,13, +3,21] | 1,041 | −0,058 [−0,157, +0,018] | equivalentes |
| no-IID, K=5 (brazo secundario exploratorio) | FedAvg + escalador local | 44,78 % | −3,44 [−5,23, −1,71] | 1,028 | +0,062 [−0,000, +0,122] | no concluyente o compromiso |

En K=3 el veredicto registrado es **local relevante**, porque se cumple la regla fijada antes de evaluar (Δcobertura ≤ −5 pp, límite superior del IC95 < 0 y límite inferior del IC95 de ΔFA/h = −0,020 ≥ −0,25). Pero el IC95 de ΔFA/h incluye 0: **en K=3 hay pérdida de cobertura demostrada y la diferencia de FA/h es no concluyente**; no debe afirmarse pérdida de FA/h en K=3. En K=5 sí la hay (IC95 de ΔFA/h íntegramente > 0).

**Tabla 6. Cobertura descriptiva por variante del FL (media de 10 semillas; %).** FL-A/B/C agrupan las tres familias del FL (Tabla 1); la columna FL-C excluye el control FL-CMP-C (solo FL-INU-C y FL-SUS-C).

| Partición | Método | FL-A | FL-B | FL-C |
|---|---|---:|---:|---:|
| no-IID K=5 | local-only | 97,30 | 29,50 | 2,67 |
| no-IID K=5 | FedAvg | 84,63 | 17,10 | 0,10 |
| no-IID K=3 | local-only | 96,84 | 39,94 | 11,94 |
| no-IID K=3 | FedAvg | 84,41 | 18,40 | 0,06 |
| IID K=5 | local-only | 86,76 | 9,29 | 0,15 |
| IID K=5 | FedAvg | 87,52 | 10,63 | 0,60 |

**Lectura.** La ventaja de local-only en no-IID se concentra en FL-A/FL-B y se reduce en FL-C; en IID las diferencias desaparecen. Las FA/h realizadas (0,939–1,141) superan el objetivo de 0,8 FA/h en varios casos, lo que refleja selección y variabilidad finita, no una recalibración.

**Brazo de escalador local (exploratorio).** FedAvg con escalador local por nodo obtuvo 44,78 % de cobertura y 1,028 FA/h, frente a 38,17 % y 1,141 FA/h de FedAvg con escalador agregado: mejora en ambas magnitudes, pero sigue por debajo de local-only (48,22 %; 0,966 FA/h), con Δcobertura −3,44 pp [−5,23, −1,71] y ΔFA/h +0,062 [−0,000, +0,122] frente a local; su veredicto registrado es **no concluyente o compromiso**. Es un brazo secundario en una sola partición (no-IID K=5): sugiere que parte de la pérdida de FedAvg se asocia al desajuste de escala entre nodos, pero no lo demuestra y no modifica el veredicto primario. Se discute como exploratorio en la sección 5.

### 4.4 Paridad numérica y recursos en ESP32-S3

**Tabla 7. Paridad numérica.** Keras/TFLite FP32 e INT8 contra Keras FP32; PC/placa FP32 sobre 8 192 ventanas benignas (4 096 + 4 096). Criterios Keras/TFLite fijados antes de evaluar: coincidencia ≥ 99,9 %, alarmas de referencia cubiertas ≥ 95 %, Pearson ≥ 0,999. PC/placa: diferencia absoluta máxima ≤ 1e-4 y Pearson ≥ 0,99999.

| Modelo / comparación | Coincidencia | Alarmas de referencia cubiertas | Pearson | Max abs diff | Resultado |
|---|---:|---:|---:|---:|---|
| FP32 fedavg_s45: Keras vs TFLite | 100 % | 81/81 (100 %) | 1,000000 | 1,79e-6 | PASA |
| FP32 local_s42_n0: Keras vs TFLite | 100 % | 15/15 (100 %) | 1,000000 | 6,55e-6 | PASA |
| INT8 fedavg_s45 vs FP32 Keras | 99,9726 % | 75/81 (92,59 %); 83 alarmas INT8 | 0,980636 | — | NO CUMPLE |
| INT8 local_s42_n0 vs FP32 Keras | 99,9197 % | 14/15 (93,33 %); 54 alarmas INT8 | 0,815609 | — | NO CUMPLE |
| FP32 fedavg_s45: PC vs placa | — | — | 0,99999999999999 | 1,148e-6 | PASA |
| FP32 local_s42_n0: PC vs placa | — | — | 0,99999999999990 | **4,255e-6** | PASA (cota ≤ 4,26e-6) |

**Tabla 8. Recursos y latencia en ESP32-S3 N16R8.** 3 repeticiones × 1 000 inferencias (3 000 invocaciones), Wi-Fi/MQTT apagados. La latencia cubre solo `infer_score_scaled`.

| Configuración | Flash app (B) | Modelo `.tflite` (B) | Arena usada/reservada (B) | Δ heap (B) | Stack HWM (B) | Latencia p50/p95 (µs) | Flash libre partición (B) |
|---|---:|---:|---:|---:|---:|---:|---:|
| fedavg_s45 FP32 | 966 832 | 11 888 | 1 288/32 768 | 132 | 1 044 | 131/132 | 81 744 |
| local_s42_n0 FP32 | 966 848 | 11 888 | 1 288/32 768 | 132 | 1 044 | 131/132 | 81 728 |
| fedavg_s45 INT8* | 964 128 | 9 056 | 2 108/32 768 | 132 | 724 | 124/125 | 84 448 |
| local_s42_n0 INT8* | 964 128 | 9 056 | 2 108/32 768 | 132 | 724 | 119/120 | 84 448 |

\* INT8: **sin paridad, solo referencia de coste**; no se usó para detección. La latencia no incluye la extracción de características; la energía sigue [[POR MEDIR]].

**Lectura.** FP32 cumple las dos paridades y deja margen sobrado de memoria; el modelo es pequeño, pero la latencia extremo a extremo no está medida. INT8 ocupa algo menos de flash y algo más de arena, y falla los criterios de decisión, por lo que no se puede presentar como despliegue válido.

### 4.5 MQTT-HSD frente a Alt-Z4

**Tabla 9. MQTT-HSD frente a Alt-Z4.** Validación benigna nueva: 512 clientes, 204 288 ventanas, 313,765 h. Ataque primario: 96 clientes y 6 359 ventanas post-cambio, excluyendo HSD-NUL. Umbrales congelados. IC95 bootstrap por cliente, B = 10 000.

| Métrica | MQTT-HSD | Alt-Z4 | Diferencia HSD−Alt-Z4 [IC95] | Lectura |
|---|---:|---:|---:|---|
| FA/h benigna (313,765 h) | 1,319 | 2,292 | −0,972 [−1,279, −0,672] | Ambos superan 1 FA/h |
| Cobertura primaria | 93,45 % | 88,75 % | **+4,71 pp [+2,98, +6,54]** | No alcanza +5 pp; sin superioridad |
| HSD-DER (secundaria) | 79,20 % | 60,26 % | +18,94 pp [+15,86, +21,97] | 24/24 clientes positivos; hallazgo secundario |
| HSD-SEC | — | — | −0,12 pp | Diferencia despreciable |
| HSD-COND | — | — | −0,00 pp | Diferencia despreciable |
| HSD-APR | — | — | 0,00 pp | Diferencia despreciable |
| HSD-NUL (control) | 3/1 026 ventanas (0,29 %); 1/16 clientes | 3/1 026 ventanas (0,29 %); 1/16 clientes | — | Ambos casi sin detección, como se espera del control |
| Clientes detectados (primaria) | 96/96 | 96/96 | — | Igual |
| Retardo mediano | 1,0 ventana | 1,0 ventana | — | Igual |

FA/h benigna: HSD 414 alarmas en 168 clientes; Alt-Z4 719 alarmas en 214 clientes. No se cumple el criterio de superioridad de cobertura fijado antes de evaluar (+4,71 pp < +5 pp) y ambos métodos exceden el presupuesto benigno de 1 FA/h. Por tanto, **no se demuestra superioridad de MQTT-HSD**; su ventaja en HSD-DER es un hallazgo secundario, no una confirmación.

### 4.6 Energía

No hay INA219 conectado. El firmware de banco está preparado (Wi-Fi/MQTT apagados, 3 repeticiones de IDLE/WORK de 1 000 inferencias, marcadores UART), pero no se registraron tensiones ni corrientes. **Energía: [[POR MEDIR]]**. No se presentan estimaciones.

---

## 5. Discusión

Este estudio responde negativamente a la parte fuerte de la pregunta original: en este banco controlado, **FedAvg no superó a local-only en no-IID**, mientras que en IID ambos fueron equivalentes. La lectura más plausible es que un modelo por nodo captura el perfil benigno local, mientras que FedAvg promedia perfiles heterogéneos y desplaza la reconstrucción hacia una media global; en IID, donde los nodos son intercambiables, la ventaja local desaparece. Es una hipótesis, no un mecanismo medido. El resultado no contradice a Vitale et al. [4], que obtuvieron ventaja federada en otro banco y otra tarea, ni a ADRIoT [27] o ARTEMIS [26], que muestran que perfilar por dispositivo/cliente ya era conocido.

El brazo exploratorio con escalador local apunta en la misma dirección: alinear la escala de cada nodo antes de promediar pesos mejora a FedAvg con escalador agregado (cobertura 38,17 % → 44,78 %; FA/h 1,141 → 1,028), pero no alcanza a local-only (48,22 %; 0,966 FA/h) y su veredicto registrado es no concluyente o compromiso. Con una sola partición y sin medir el efecto de τ_k frente a un umbral global, no puede afirmarse que el escalador local resuelva la heterogeneidad; solo que el desajuste de escala es un factor plausible de la pérdida. La personalización evaluada sigue siendo mínima: en AE12 se limitó al umbral τ_k local, según el plan; no se midió su efecto frente a un umbral global.

En detección, la regla de tópicos —que solo mira PUBLISH fuera del namespace propio— explica HSD-APR en todos los métodos y no es un detector de secuencia, condicional ni deriva. El AE9 perdió frente a comparadores simples en HSD-COND y HSD-DER. MQTT-HSD se presenta como respuesta a ese límite del AE: destaca en HSD-DER sin demostrar superioridad global (+4,71 pp < +5 pp; ambos métodos superan 1 FA/h en validación benigna nueva). Su línea base es una mediana de las primeras 20 ventanas **congelada**, sin adaptación continua, a diferencia de PRISM-MQTT [36], cuya actualización acotada con CUSUM corre el riesgo declarado de absorber ataques lentos; esa diferencia de diseño no se evaluó aquí. El envenenamiento del entrenamiento federado, documentado en [33, 34], tampoco se evaluó: un cliente comprometido que siga el protocolo de agregación no está dentro del modelo de amenaza de este estudio (hecho que MGIDS [29] también declara fuera de alcance).

Los ataques del FL (Tabla 1) y los de HSD (Tabla 2) provienen de generadores distintos y no deben agruparse como si fueran los mismos niveles. Por eso el límite del AE en HSD-COND/HSD-DER y la pérdida de FedAvg en FL-B no son directamente comparables ni se combinan en una sola cifra.

En despliegue, FP32 es viable en una sola ESP32-S3 y la inferencia es pequeña y rápida, pero la energía no está medida y la latencia no incluye la extracción de características. INT8 no es utilizable sin una recalibración o un rediseño que no se probó. La paridad PC/placa solo se verificó con ventanas benignas. El aporte principal es, por tanto, el protocolo de evaluación y los límites observados, no un detector superior.

---

## 6. Amenazas a la validez

1. **Atajo en MQTTset.** Hay fuga por captura y separación temporal; el rendimiento cercano a 0,995 no demuestra generalización. La captura benigna de origen también condiciona los resultados de TFLM de fases anteriores.
2. **Datos controlados, no de campo.** El banco local es sintético y reproducible, pero no representa despliegues reales. MQTTset es público y también tiene sesgos de captura.
3. **Reutilización de datos (corregida).** `attack_conf47` es un bloque nuevo del FL: antes de entrenar solo se puntuaron sus ventanas benignas y pre-cambio para la criba (3 632 ventanas; las 742 de ataque y las 765 post **no** se puntuaron) y su perfil pre-cambio (2 976 ventanas) se usó para asignar nodos; las ventanas post no se usaron para entrenar ni para calibrar τ_k. Después se usaron una vez para la cobertura del FL y de nuevo en la reconstrucción de la Enmienda 48 solo como verificación de identidad frente a las filas guardadas, no como evaluación independiente. Donde sí hay reutilización es en los bloques benignos `conf42_ben_a–d`, compartidos entre la validación HSD de la Enmienda 42, el AE9 exploratorio de la Enmienda 44 (datos ya vistos) y el FL de la Enmienda 47 (entrenamiento/calibración/prueba); además, `conf42_ben_b` se usó para seleccionar los dos modelos llevados a placa, por lo que su FA/h no es una estimación independiente de esos modelos. Los umbrales de HSD/Alt-Z4, en cambio, se calibraron en `cal10i–l` y estaban congelados antes de la validación `conf42`.
4. **Ruido entre semillas.** La variabilidad de FA/h entre semillas se declara comparable al margen de 0,25 FA/h; el bootstrap remuestrea clientes, no semillas. En K=3 el veredicto registrado es local relevante, pero la diferencia de FA/h es no concluyente (el IC95 incluye 0).
5. **Una sola placa y paridad solo benigna.** No hay segunda placa; la paridad PC/placa no cubre tráfico de ataque ni condiciones de energía.
6. **Sin energía ni latencia extremo a extremo.** No se midió con INA219; la latencia excluye extracción y escalado. No puede afirmarse «tiempo real» de extremo a extremo.
7. **FL simulado.** No hubo contenedores, broker de entrenamiento, comunicación real ni bytes por ronda. La privacidad y el coste de comunicación no se evaluaron, ni tampoco el envenenamiento [33, 34].
8. **Alcance de métodos.** Solo AE12/AE9 como modelos neuronales; FedProx no se evaluó; el brazo de escalador local es exploratorio y en una sola partición. La personalización se limitó a τ_k y no se comparó con un umbral global.
9. **Exposición limitada por nodo.** Algunos τ_k se sostienen con pocas alarmas de calibración por nodo en K=5 (13/17/12/7/10), con alta varianza.
10. **Dos bancos de ataque distintos.** FL (Tabla 1) y HSD (Tabla 2) no comparten generador ni niveles; ninguna conclusión los combina.

---

## 7. Conclusiones

### Respuesta directa a la pregunta original

1. **Placa.** La inferencia del autoencoder es viable en **una única** ESP32-S3 N16R8 en FP32: modelo de 11 888 B, arena de 1 288 B e inferencia de 131 µs (p50) por ventana. No se probó en dos placas. La latencia cubre solo `infer_score_scaled`; **no incluye la extracción de las 12 características ni el escalado previo**. INT8 no cumplió la paridad numérica y no se usa para detección. La energía **no se midió** (firmware preparado, [[POR MEDIR]]).
2. **FL frente a local.** **FedAvg no superó a local-only.** En no-IID K=5, local-only obtuvo 48,22 % de cobertura frente a 38,17 % de FedAvg (Δ −10,04 pp) y menor FA/h (0,966 frente a 1,141); en no-IID K=3 el veredicto registrado fue local relevante, con pérdida de cobertura demostrada (−15,71 pp) pero diferencia de FA/h no concluyente; en IID fueron equivalentes. La formulación correcta no es «el detector no supera a local-only», sino «FedAvg no superó a local-only en no-IID; en IID no hubo diferencia demostrada».
3. **Personalización.** En AE12 la personalización se limitó al umbral τ_k local, según el plan; no se midió su efecto frente a un umbral global. El brazo exploratorio con escalador local por nodo mejoró a FedAvg con escalador agregado sin alcanzar a local-only (44,78 % frente a 48,22 %) y con veredicto no concluyente o compromiso.
4. **Comunicaciones.** La federación se simuló en PC; no hubo contenedores, broker de entrenamiento ni tráfico de actualizaciones por MQTT. No se midió ancho de banda y no se realizó entrenamiento dentro de la placa. FedProx **no se evaluó**.
5. **Alcance.** El estudio usa un banco MQTT controlado y local, no tráfico de campo. El único dato público usado es MQTTset [21].

### Conclusiones

1. En una ESP32-S3, el AE12 FP32 cabe y cumple la paridad PC/placa; los recursos son pequeños (11 888 B de modelo, 1 288 B de arena, p50 131 µs), pero la latencia no incluye las características y la energía está pendiente.
2. INT8 no cumple los criterios de paridad fijados antes de evaluar y no es una opción de despliegue validada.
3. En no-IID, FedAvg perdió cobertura frente a local-only (K=5 y K=3; en K=3 la FA/h es no concluyente pese al veredicto registrado de local relevante); en IID fueron equivalentes.
4. La personalización se limitó al umbral τ_k local; el escalador local fue un brazo exploratorio que no cambió el veredicto primario.
5. El AE9 no superó a Alt-Z4/MQTT-HSD, y MQTT-HSD no demostró superioridad global (+4,71 pp < +5 pp; ambos métodos superan 1 FA/h). Su ventaja en HSD-DER es un hallazgo secundario.
6. El resultado no autoriza a afirmar superioridad del AE, de FedAvg ni de MQTT-HSD. El siguiente paso razonable es validación externa, energía medida y una segunda placa, no cambiar umbrales sobre estos datos.

---

## 8. Referencias y estado de verificación

Verificación: [1]–[20], metadatos arXiv/DOI y resúmenes consultados en la revisión inicial (28-dic-2026); [21]–[25], DOI/OpenAlex (02-ene-2027); [26]–[36], Crossref/editor según la sección 7 de `docs/INFORME_FINAL_V1.md`. No se auditó la reproducibilidad de cada artículo; las cifras provienen de resúmenes o textos enlazados. [13] es parcial (la cifra «92,8 %» carece de unidad en el texto recuperado y no se usa) y [36] es un *preprint* no revisado por pares.

1. **[1]** Alshehri, A. y Tunc, C. (2026). *Federated Learning and LLM-Driven Threat Intelligence for Zero Trust IoT Architecture*. MILCOM 2026. DOI: [10.1109/MILCOM67113.2026.11820218](https://doi.org/10.1109/MILCOM67113.2026.11820218); arXiv:2607.17035. Verificada.
2. **[2]** Binh, B. N. T. et al. (2026). *A Protocol-Aware P4 Pipeline for MQTT Security and Anomaly Mitigation in Edge IoT Systems*. ICOIN 2026. DOI: [10.1109/ICOIN68469.2026.11480559](https://doi.org/10.1109/ICOIN68469.2026.11480559); arXiv:2601.07536. Verificada.
3. **[3]** Ofeidis, I. et al. (2026). *CLAD: A Clustered Label-Agnostic Federated Learning Framework for Joint Anomaly Detection and Attack Classification*. arXiv:2605.06571. Verificada.
4. **[4]** Vitale, F. et al. (2026). *Process Mining-Enabled Federated Anomaly Detection for the Industrial IoT*. arXiv:2611.17869. Verificada.
5. **[5]** Nagarajan, S. y Kurian Polachan, R. (2026). *ArrythML: An Autoencoder-Based TinyML Approach for On-Device Arrhythmia Detection*. arXiv:2606.02256. Verificada.
6. **[6]** Liu, J. et al. (2026). *Generative AI and Federated Learning for Intrusion Detection Systems: A Survey*. arXiv:2607.01305. Verificada.
7. **[7]** Biswas, M. A. (2026). *Input-Layer Starvation: Why Per-Layer Pruning Breaks IoT Intrusion Detectors*. arXiv:2609.30729. Verificada.
8. **[8]** Liang, E. (2026). *SECUREVENT: Hybrid AI/ML Security Monitoring for Distributed Event-Based Systems*. arXiv:2606.01741. Verificada.
9. **[9]** Samanta, R., Saha, B. y Ghosh, S. K. (2026). *Edge AI and TinyML for Resource-Constrained Agriculture: Hardware Platforms, Model Optimization, and Deployment Strategies*. arXiv:2603.15085. Verificada.
10. **[10]** Bonazzi, P. et al. (2026). *TinyML Hits the Memory Wall: A Benchmark of Ten Sub-Watt Edge Devices*. arXiv:2611.03392. Verificada.
11. **[11]** Pang, Y. y Li, C. (2024). *Enhancing Cybersecurity in IoT Networks: A Deep Learning Approach to Anomaly Detection*. arXiv:2412.08301. Verificada.
12. **[12]** Poisson, M. et al. (2024). *GothX: a generator of customizable, legitimate and malicious IoT network traffic*. arXiv:2407.07456. Verificada.
13. **[13]** Atul, Shukla, V., Shukla, V. y Das, M. K. (2026). *Secure and Low-Latency IoT Analytics Using an Edge-Based Streaming Architecture*. arXiv:2606.14712. Parcial: metadatos verificados; la cifra «92,8 %» sin unidad no se usa.
14. **[14]** Bhattarai, S. et al. (2026). *Fault Detection and Bit-Error Rate Diagnostics in Optical Wireless Links Using Edge-AI*. arXiv:2610.21402. Verificada.
15. **[15]** Zewail, R. et al. (2026). *On-Edge Acoustic Continual Anomaly Detection: A Cross-Platform Comparative Study*. arXiv:2611.15465. Verificada.
16. **[16]** Milasheuski, U. et al. (2026). *On the Tradeoffs of On-Device Generative Models in Federated Predictive Maintenance Systems*. arXiv:2605.07860. Verificada.
17. **[17]** Bandaru, L. et al. (2026). *Federated learning for remote IoT over LPWAN*. arXiv:2611.11156. Verificada.
18. **[18]** North, L. A. et al. (2026). *Adversarial RL for Port-Scan Evasion: Attacker Feature Visibility in Edge-Deployed IDS*. arXiv:2610.08864. Verificada.
19. **[19]** Coutinho, L. S. et al. (2026). *Binarization as an Attack Surface in Weightless Neural Networks*. arXiv:2611.17646. Verificada.
20. **[20]** Kamiguchi, S. y Nishio, T. (2026). *Robust Unsupervised Network Intrusion Detection via Federated Learning with Selective Aggregation under Anomalous Sample Contamination*. arXiv:2607.25439. Verificada.
21. **[21]** Vaccari, I., Chiola, G., Aiello, M., Mongelli, M. y Cambiaso, E. (2020). *MQTTset, a New Dataset for Machine Learning Techniques on MQTT*. Sensors, 20(22), 6578. DOI: [10.3390/s20226578](https://doi.org/10.3390/s20226578). Verificada.
22. **[22]** Sarhan, M., Layeghy, S. y Portmann, M. (2021). *Towards a Standard Feature Set for Network Intrusion Detection System Datasets*. Mobile Networks and Applications. DOI: [10.1007/s11036-021-01843-0](https://doi.org/10.1007/s11036-021-01843-0). Verificada.
23. **[23]** McMahan, H. B., Moore, E., Ramage, D., Hampson, S. y Agüera y Arcas, B. (2017). *Communication-Efficient Learning of Deep Networks from Decentralized Data*. AISTATS 2017, PMLR 54, 1273–1282. arXiv:1602.05629. Verificada.
24. **[24]** Li, T., Sahu, A. K., Zaheer, M., Sanjabi, M., Talwalkar, A. y Smith, V. (2020). *Federated Optimization in Heterogeneous Networks*. MLSys 2020. arXiv:1812.06127. Verificada.
25. **[25]** David, R. et al. (2021). *TensorFlow Lite Micro: Embedded Machine Learning on TinyML Systems*. arXiv:2010.08678. Verificada.
26. **[26]** Ciklabakkal, E., Donmez, A., Erdemir, M., Suren, E., Yilmaz, M. K. y Angin, P. (2019). *ARTEMIS: An Intrusion Detection System for MQTT Attacks in Internet of Things*. SRDS 2019, 369–371. DOI: [10.1109/SRDS47363.2019.00053](https://doi.org/10.1109/SRDS47363.2019.00053). Verificada (Crossref/editor, vía `docs/INFORME_FINAL_V1.md` §7).
27. **[27]** Li, R., Li, Q., Zhou, J. y Jiang, Y. (2022). *ADRIoT: An Edge-Assisted Anomaly Detection Framework Against IoT-Based Network Attacks*. IEEE Internet of Things Journal, 9(13), 10576–10587. DOI: [10.1109/JIOT.2021.3122148](https://doi.org/10.1109/JIOT.2021.3122148). Verificada (Crossref/editor).
28. **[28]** Empl, P., Bohm, F. y Pernul, G. (2024). *Process-Aware Intrusion Detection in MQTT Networks* (MISSION). ACM CODASPY 2024, 91–102. DOI: [10.1145/3626232.3653271](https://doi.org/10.1145/3626232.3653271). Verificada (Crossref/editor).
29. **[29]** Kumar, R. y Swarnkar, M. (2026). *MGIDS: A Graph-based Intrusion Detection System for MQTT-based IoT Networks*. ACM Transactions on Internet of Things, 7(4), Article 39. DOI: [10.1145/3811424](https://doi.org/10.1145/3811424). Verificada (Crossref/editor).
30. **[30]** Xu, L., Ding, X., Peng, H., Zhao, D. y Li, X. (2023). *ADTCD: An Adaptive Anomaly Detection Approach Toward Concept Drift in IoT*. IEEE Internet of Things Journal, 15931–15942. DOI: [10.1109/JIOT.2023.3265964](https://doi.org/10.1109/JIOT.2023.3265964). Verificada (Crossref/editor).
31. **[31]** Qiao, H., Novikov, B. y Blech, J. O. (2022). *Concept Drift Analysis by Dynamic Residual Projection for Effectively Detecting Botnet Cyber-Attacks in IoT Scenarios*. IEEE Transactions on Industrial Informatics, 18(6), 3692–3701. DOI: [10.1109/TII.2021.3108464](https://doi.org/10.1109/TII.2021.3108464). Verificada (Crossref/editor).
32. **[32]** Abdulrahaman, M. D., Balogun, N. A., Oloyede, M. O. et al. (2026). *A Systematic Review of Concept Drift Approaches for Anomaly Detection in IoT Networks*. SN Computer Science, 7, 18. DOI: [10.1007/s42979-025-04624-8](https://doi.org/10.1007/s42979-025-04624-8). Verificada (Crossref/editor).
33. **[33]** Nguyen, T. D., Rieger, P., Miettinen, M. y Sadeghi, A.-R. (2020). *Poisoning Attacks on Federated Learning-based IoT Intrusion Detection System*. DISS 2020. DOI: [10.14722/diss.2020.23003](https://doi.org/10.14722/diss.2020.23003). Verificada (Crossref/editor).
34. **[34]** Yang, R., He, H., Wang, Y., Qu, Y. y Zhang, W. (2023). *Dependable federated learning for IoT intrusion detection against poisoning attacks*. Computers & Security, 132, 103381. DOI: [10.1016/j.cose.2023.103381](https://doi.org/10.1016/j.cose.2023.103381). Verificada (Crossref/editor).
35. **[35]** Alsabbagh, W., Amogbonjaye, S., Kim, C. y Langendorfer, P. (2024). *Pirates of the MQTT: Raiding IIoT Systems with a Rogue Client*. CSNet 2024. DOI: [10.1109/CSNet64211.2024.10851733](https://doi.org/10.1109/CSNet64211.2024.10851733). Verificada (Crossref/editor).
36. **[36]** Muleta, E. H. (2026). *PRISM-MQTT: Protocol-Resolved Information-Shift Monitoring with Attack-Proof Conformal Thresholds for Lightweight MQTT Anomaly Detection at IoT Edge Gateways*. Research Square. DOI: [10.21203/rs.3.rs-11655559/v1](https://doi.org/10.21203/rs.3.rs-11655559/v1). **Preprint no revisado por pares** (marcado como tal; evidencia solo de emulador según la fuente de v1).

---

## Anexo A. Equivalencias de etiquetas internas

| Etiqueta interna | Nombre en este documento |
|---|---|
| flood\|L0 / L1 / L2 (FL) | FL-INU-A / FL-INU-B / FL-INU-C |
| compromised\|L0 / L1 (FL) | FL-CMP-A / FL-CMP-B |
| compromised\|L2 (FL, control nulo) | FL-CMP-C |
| subscribe\|L0 / L1 / L2 (FL) | FL-SUS-A / FL-SUS-B / FL-SUS-C |
| L2-0 (HSD, control nulo) | HSD-NUL |
| L2-seq | HSD-SEC |
| L2-cond | HSD-COND |
| L2-drift | HSD-DER |
| L2-takeover | HSD-APR |
| ae9_l | AE9 (9-64-32-8-32-64-9) |

## Anexo B. Trazabilidad de tablas

| Tabla | Archivos de origen |
|---|---|
| 1 y 2 | `src/fase1_v47_capture.py` (`build_attack_plan`); `src/fase1_v35_ladder.py` (`_post_profile_v35`, `build_ladder_plan`) vía `src/fase1_v42_capture.py` |
| 3 | `out/baseline_metrics_summary.csv`; `out/shortcut_two_sided_rule.csv`; `out/validity_equal_fpr_summary.csv`; `out/shortcut_capture_leakage.json` |
| 4 | `docs/FASE1_V44_RESULTADO.md`; `out/fase1_v44_ae/eval/` |
| 5 y 6 | `out/fase1_v47_fl/results.json`; `out/fase1_v47_fl/per_seed_rows.csv`; `out/fase1_v47_fl/partition_v47.json` |
| 7 | `out/fase1_v49_fp32/*_parity.json`; `out/fase1_v48_int8/*_parity.json`; `out/fase1_v49_board/*/board_parity.json` |
| 8 | `out/fase1_v49_board/summary.json`; `out/fase1_v49_board/*/metrics.json` |
| 9 | `out/fase1_v42_eval/summary.json`; `out/fase1_v42_eval/integrity.json`; `docs/INFORME_FINAL_V1.md` |

## Anexo C. Marcas de no verificado o pendiente

- Energía: [[POR MEDIR]].
- Segunda placa: no existe; una sola ESP32-S3.
- Paridad PC/placa: solo con ventanas benignas.
- Cifra 92,8 % de [13]: sin unidad en el texto recuperado; no usada.
- Selección de modelos: usa `conf42_ben_b`; su FA/h no es independiente.
- `attack_conf47`: nuevo para el FL (sección 6.3); los bloques `conf42_ben_*` sí se reutilizan entre estudios.
- FedProx [24]: no se evaluó.
- Comunicación federada real, contenedores y bytes por ronda: no medidos.
- PRISM-MQTT [36]: preprint no revisado por pares, citado como trabajo próximo no validado por pares.

