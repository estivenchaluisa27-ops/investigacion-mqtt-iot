# Protocolo preregistrado — Fase 1: benchmark difícil para AE-MQTT

- **Versión:** 1.0 (preregistro) — 2026-12-30
- **Sistema:** MQTT-STF · **Modelo central:** AE-MQTT (autoencoder denso `12→32→16→8→16→32→12`, entrenado solo con benigno, score = error de reconstrucción, umbral `τ_k` en percentil de validación benigna).
- **Estado:** congelado antes de generar datos del testbed. Cualquier cambio posterior se documenta como enmienda con fecha y motivo, sin borrar esta versión.

## 1. Objetivo y postura

El objetivo es **validar AE-MQTT como detector no supervisado de anomalías en tráfico MQTT** para inferencia TinyML en ESP32-S3 con potencial de integración federada. El benchmark difícil de Fase 1 es el **instrumento de validación**, no el objetivo del proyecto. No se convierte la investigación en un artículo sobre sesgos de MQTTset.

Propiedades a demostrar:

1. **Capacidad de detección:** detecta distintas familias de ataques MQTT.
2. **Generalización:** detecta variantes y sesiones no vistas en entrenamiento ni calibración.
3. **Robustez:** mantiene detección ante ataques miméticos y tráfico benigno OOD.
4. **Viabilidad TinyML:** ejecuta el pipeline en ESP32-S3 con recursos limitados.

La superioridad frente a baselines es deseable pero no condiciona la existencia del aporte (Puertas 1 y 2 vigentes: no se afirma superioridad sin superarla a igual FPR en el test final).

## 2. Alcance del AE y arquitectura híbrida

Las 12 features congeladas (`src/features.py`) **no incluyen** `connect`, `disconnect` ni `auth_fail`; `subscribe_rate` cuenta suscripciones pero un evento aislado se diluye en `W=50`.

- **AE-MQTT:** abuso dentro de lo autorizado (flooding, dispositivo comprometido que publica en su ACL, variantes miméticas) y, si `subscribe_rate` se mueve, suscripciones anómalas.
- **ACL + reglas + log del broker:** autenticación fallida, conexiones/desconexiones anómalas y denegaciones ACL. Queda **fuera del alcance del AE** (se reporta como capa híbrida).
- La decisión de alcance se verifica con la matriz **E0** (ataque × feature).

## 3. Fuente de datos: testbed propio controlado

- **Fuente principal:** testbed propio sobre Mosquitto (**instancia dedicada en puerto 1884**, configuración, ACL, contraseñas y log propios, sin persistencia). El servicio del puerto 1883 queda congelado como banco.
- **MQTTset:** queda como caso de estudio de validez (evidencia de fuga clase-captura ya documentada en `out/shortcut_capture_leakage.json`). **No se rebanará** para fabricar ventanas parciales o mimetismo artificial.
- **Captura:**
  - `pcap`/tshark para las features (solo tráfico cliente→broker, reconstrucción de mensajes MQTT dentro de segmentos TCP, captura previa al CONNECT para mapear `client_id`).
  - Log del broker para decisiones de ACL/autenticación.
  - Manifiesto de los clientes solo para etiquetas.
  - El extractor offline y el online usan la misma definición de `src/features.py`; se verifica paridad.
- **Evitar sesgo de generador:**
  - Benigno y ataque concurrentes en capturas mixtas, con inicio, duración e intensidad aleatorios.
  - Atacante como dispositivo comprometido: misma librería, host, patrón de conexión y pool de IDs que clientes benignos.
  - Benigno con periodicidad + jitter, eventos, ráfagas, reconexiones y variación de QoS, retain y payload.
  - Al menos un cliente benigno de implementación distinta solo en test (p. ej. publicador en la ESP32-S3).
  - **Placebo:** etiquetar como atacante a un cliente benigno al azar; el AUC debe rondar 0.5.

## 4. Familias de ataque y mimetismo

| Familia | Descripción | Mimetismo |
|---|---|---|
| Flooding | PUBLISH de alta tasa dentro de tópicos permitidos | L0/L1/L2 |
| Dispositivo comprometido | Publica dentro de su ACL con tópico/payload/ritmo benignos; abuso multivariable o sutil | L1/L2 |
| Suscripción no autorizada / secuestro de tópico | SUBSCRIBE a tópicos ajenos o intento de control de tópico | L1/L2 |
| Anomalía de sesión / auth | CONNECT/DISCONNECT repetidos, `auth_fail`, denegaciones ACL | cubierto por ACL/reglas; **no AE** |

Niveles de mimetismo fijados **a priori** (nunca ajustados contra los detectores):

- **L0 ingenuo:** tópico, payload y ritmo distintos al benigno.
- **L1 copia tópico y longitud de payload benignos.**
- **L2 copia además ritmo y QoS.**

## 5. Ventanas, etiquetas y splits

- **Ventana:** `W=50` mensajes; flujo por nodo; buffer reiniciado en cada sesión/desconexión.
- **Stride:** 1 para ventanas parciales (se reporta también evaluación no solapada stride 50).
- **Etiqueta:** ataque si `k ≥ 1` mensaje de ataque en la ventana.
- **Estratos por fracción de ataque:** `k = 1`, `2–5`, `6–10`, `11–25`, `26–49`, `50` (reporte por familia × estrato; celdas vacías visibles).
- **Unidad de independencia:** episodio/sesión, no ventana.
- **Splits:** bloques completos y distintos para train, validación, calibración y test (por sesión/tiempo, sin solape de clientes atacantes entre particiones cuando aplique). Purga ≥49 mensajes si se corta dentro de una sesión; ventanas solapadas nunca cruzan particiones.
- **Mínimos:** ≥30 episodios independientes por celda principal; ≥3000 ventanas benignas **no solapadas** en test para FPR 1 %.
- **Benigno OOD:** bloque nuevo separado (clientes/sesiones/periodo no vistos en train) para medir deriva benigna.
- **Normalización:** ajustada solo con train benigno, aplicada a validación/test.

## 6. Modelos y experimentos

- **AE-MQTT 12 features** (principal).
- **AE-MQTT sin `payload_len_mean`** (prueba de aprendizaje multivariable).
- **Regla simple `|z|`** de dos caras respecto a train benigno (p99), y `max|z|` sobre las 12 features. La regla sobre `payload_len_mean` se declara **oráculo** (se eligió mirando ataques) y no sustituye a la regla `max|z|`.
- **Baselines:** PCA, Mahalanobis, IsolationForest, Random Forest y MLP (supervisados con las mismas features; evaluar dejando fuera familias/variantes en test).
- **Federación:** dimensión secundaria (entrenamiento federado simulado sin afirmar mejora ni validación física).
- **Ética:** no se fabrican ataques para favorecer al AE; los criterios y ataques se congelan antes de ver resultados de test.

## 7. Métricas y evaluación

- **Primarias:** recall @ FPR 1 % y recall @ FPR 5 % (umbral sobre benignos de test, tie-aware), por familia y por estrato de fracción de ataque.
- **Secundarias:** ROC-AUC, PR-AUC (depende de prevalencia artificial → se reporta con prevalencia), FPR realizado con umbral calibrado, detección por episodio, retardo hasta primera alarma, falsas alarmas/hora.
- **Incertidumbre:** bootstrap pareado por episodio/sesión (IC95 %); las 3 semillas (42, 43, 44) miden variabilidad de entrenamiento, no de los datos.
- **Comparaciones:** mismo split, mismas ventanas, misma calibración de umbral; FPR igualado separado de despliegue.

## 8. Puertas de decisión go/no-go (fijadas antes de test)

| Prueba | Go | Si falla |
|---|---|---|
| **E0** matriz ataque × feature | Cada familia mueve ≥1 feature: `|Cliff's δ| ≥ 0.33` o ≥5 % de ventanas fuera del soporte benigno train p0.5–p99.5 | Sacar la familia del alcance del AE (cubrir con ACL/reglas) |
| **E1** piloto y paridad | ≥99.9 % eventos recuperados; paridad PC↔placa de features/decisiones ≥99.9 % | Corregir captura o extractor |
| **E2** placebo y benigno OOD | AUC placebo 0.45–0.55; FPR en bloque benigno nuevo ≤2 % con nominal 1 % | Buscar artefacto o deriva |
| **E3** dificultad | Alguna celda ni saturada (recall@1 %=1 con margen enorme) ni al azar | Un solo rediseño con datos de desarrollo; el test no se toca |
| **E4** superioridad (test final) | AE supera al mejor no supervisado/regla en ≥5 puntos de recall@1 % y el IC95 excluye 0 | Aplicar Puerta 2: AE funcional sin superioridad; no reclamar ventaja |
| **E5** margen FL | Centralizado supera a local en ≥5 puntos | No invertir en FL; reportar negativo |

Los umbrales son propuestas fijadas antes de mirar resultados del testbed. El piloto nunca entra en test.

## 9. Escenarios de resultado

| Resultado experimental | Conclusión |
|---|---|
| AE detecta ataques difíciles y supera baselines | Capacidad y ventaja comparativa demostradas |
| AE detecta ataques difíciles, iguala baselines | Modelo funcional y viable, sin superioridad demostrada |
| AE solo detecta en condiciones fáciles | Generalización insuficientemente demostrada |

En los tres escenarios se evalúa la ejecución real en ESP32-S3 (el modelo desplegado, no solo FP32).

## 10. Trabajo futuro explícito

Energía con INA219 (no disponible), FL real en dos placas (solo 1 ESP32-S3), TLS, MQTT v5, atacante adaptativo, deriva larga y despliegue en producción. La federación queda como simulación; no se afirma mejora federada ni validación física.

## 11. Preregistro

Este archivo se versiona y se etiqueta con `fase1-preregistro-v1` antes de generar datos del testbed. Los cambios se registran en una sección de enmiendas al final.

## 12. Enmiendas

### Enmienda 1 — 2026-12-30: captura por tap TCP pasivo (sin tshark/Npcap)

El host no tiene `tshark`/`dumpcap`/Npcap instalado ni permisos de administrador para `pktmon`. Para no bloquear el piloto, la captura de metadatos se hace con un proxy TCP transparente en `127.0.0.1:1884` hacia el broker dedicado en `127.0.0.1:11884` (`src/fase1_tap.py`). Los clientes y el atacante no se instrumentan; el tap lee los bytes del socket, reenvía los paquetes intactos y registra solo metadatos (`client_id`, tipo de paquete, topic, qos, retain, `payload_len`, timestamp en ns). No guarda payload de aplicación. Si más adelante se instala Npcap/tshark, se comparará contra el tap como validación cruzada.

El log del broker (instancia dedicada, `log_type all`) se usa para decisiones de ACL/autenticación. El manifiesto del generador se usa solo para cuantificar recuperación de eventos, nunca para features.

### Hallazgo del piloto E1 (no cambia el preregistro; se reporta)

- `auth_fail` (CONNACK 5) sí aparece en el log del broker como `disconnected: not authorised`.
- Un `SUBSCRIBE` a un tópico denegado por ACL devolvió `SUBACK` concedido (`[1]`) y **no** generó línea de denegación en el log con `log_type all`: Mosquitto filtra los mensajes en silencio. El tap solo observa el intento de suscripción en el cable (`subscribe_rate`), no la decisión ACL.
- En consecuencia, las denegaciones silenciosas de suscripción quedan fuera del AE y se documentan como limitación de la capa de captura/ACL; para E2 se usará log/auditoría del broker y una regla explícita sobre suscripciones a tópicos ajenos si se decide incluirla.

### Enmienda 2 — 2026-12-30: E2 de desarrollo con episodios simulados

Antes de capturar bloques largos reales se ejecutó una prueba de **desarrollo** con episodios simulados (`src/fase1_episodes.py`, `src/fase1_e2.py`), manteniendo las 12 features congeladas. No sustituye al testbed ni cuenta como test final E3/E4.

- **Splits de desarrollo:** train 2880 ventanas benignas (24 clientes), val 640 (8), test ID 1440 (12), OOD cercano 3200 (16 clientes nuevos de la misma población), OOD con deriva 3200 (16 clientes con cambios de payload/QoS/tópicos/pausas), ataque de sanity 3012 (flood/compromised/mimic_l1).
- **Placebo (40 sorteos de cliente benigno por semilla):** AUC medio 0.5034 para AE12 y 0.4949 para AE sin `payload_len_mean`; dentro de 0.45–0.55.
- **FPR a umbral p99 de validación benigna:** test ID ~0; OOD cercano 1.32 % (AE12) y 1.17 % (AE sin `payload_len_mean`), ≤2 %; **OOD con deriva 99.05 % (AE12) y 72.66 % (AE sin `payload_len_mean`)**, >2 %.
- **Conclusión del desarrollo:** el harness de placebo no muestra sesgo de etiqueta, pero el AE es muy sensible a deriva benigna fuerte en las features (el OOD con deriva falla el gate E2). Antes de capturas largas hay que definir el bloque OOD realista, calibrar/adaptar el umbral o declarar la limitación y cubrirla con capas híbridas. **El gate E2 real sigue pendiente.**
- **Lección de simulador:** una primera corrida dio FPR OOD cercano ~99 % porque los `client_id` tenían distinta longitud entre splits y eso cambiaba `topic_len_mean` (fuga artificial). Se igualó la longitud de todos los `client_id` antes de fijar estos resultados; el artefacto quedó documentado, no oculto.

### Enmienda 3 — 2026-12-30: calibración con bloque benigno OOD separado (desarrollo)

Se probó si un umbral calibrado con un bloque benigno **separado** de test (8 clientes cercanos + 8 con deriva; `cn_*`/`cs_*`, 3200 ventanas) controla el FPR OOD no visto. Datos simulados de desarrollo; el testbed real sigue pendiente.

- **Umbral val_p99 (sin calibración OOD):** FPR OOD deriva 99.05 % (AE12) / 72.66 % (AE sin `payload_len_mean`).
- **Umbral cal_mix_p99 (bloque mixto):** FPR OOD deriva 7.68 % / 3.02 %; recall compromised 0.29 (AE12) / 1.0 (AE11). Sigue >2 %.
- **Umbral cal_shift_p99 (solo bloque con deriva):** FPR OOD deriva 6.05 % (AE12; 4.6–8.9 % por semilla) / 1.72 % (AE11; semillas 2.78/1.12/1.25 %, una semilla >2 %); recall flood 1.0, compromised 1.0 (AE11), mimic_l1 0.0.
- **Lectura:** quitar `payload_len_mean` mejora la robustez frente a deriva ligada al payload; la calibración específica de deriva casi alcanza el gate para AE11 pero no es consistente entre semillas, y AE12 falla. La deriva benigna fuerte sigue siendo una limitación real del AE sobre estas 12 features. **No se declara superado el gate E2.**
- **Siguiente:** medir el bloque OOD real (cercano y con deriva) en el testbed y repetir esta comparación; si la deriva real es grande, reportar la limitación y evaluar capa híbrida o rediseño de features.

### Enmienda 4 — 2026-12-30: bloque piloto OOD real en el testbed (1884)

Se capturó tráfico benigno real en el broker Mosquitto dedicado 1884 con el tap TCP pasivo ya validado (`src/fase1_real_ood.py`): 8 clientes `near` y 8 clientes `shift` con ACL/passwd efímeros, 600 publishes por cliente, 143.2 s, sin tocar el servicio 1883 y sin guardar payload.

- **Recuperación:** 9600/9600 publishes esperados y capturados (recovery 1.0), 0 errores de worker y 0 del tap; paridad de features ventana deslizante vs cálculo directo 0.0.
- **Ventanas por cliente:** 96 ventanas no solapadas (stride 50) por grupo (192 totales), **por debajo del mínimo de 3000**; 4408 ventanas stride 1 por grupo como referencia de solapamiento. Por tanto este bloque sirve para validar captura y deriva, no para declarar el gate E2.
- **Deriva real observada (medias):** `near` publish_rate 9.59, payload_len_mean 23.69 B, distinct_topics 2.0, topic_entropy 0.83, qos_mean 0.12, retain_ratio 0.0; `shift` publish_rate 6.35, payload_len_mean 66.18 B, distinct_topics 4.0, topic_entropy 1.93, qos_mean 0.46, retain_ratio 0.020, inter_arrival_std_ms 191.9 vs 9.8. La deriva benigna simulada es reproducible en tráfico real del testbed.
- **Lectura:** el testbed produce captura real con recuperación y paridad verificadas; el bloque piloto es demasiado corto para el gate. Siguiente: captura larga (≥3000 ventanas no solapadas/test) con train/val/cal/test reales y evaluación de AE12, AE11 y regla `|z|`; no se toca el test final.

### Enmienda 5 — 2026-12-30: captura larga real de train y val (1884)

Se ejecutó `src/fase1_real_capture.py` por primera vez con clientes de ID único de 5 caracteres (`trNNN`, `vaNNN`; topics de igual longitud `lab/<id>/tK`), ACL/passwd efímeros y tap pasivo 1884→11884.

- **train:** 64 clientes `near` × 2450 publishes = 156800 publishes; 389.6 s; **156800/156800 recuperados (recovery 1.0)**, 0 errores, paridad 0.0; **3136 ventanas no solapadas (stride 50)**, mínimo de 3000 cumplido; 153664 ventanas stride 1 locales.
- **val:** 16 clientes `near` × 800 publishes = 12800 publishes; 128.6 s; 12800/12800 recuperados, 0 errores, paridad 0.0; 256 ventanas no solapadas.
- **Medias de train (features reales):** publish_rate 9.02, inter_arrival_mean 119.8 ms, topic_len_mean 12.0, topic_depth 3.0, distinct_topics 2.08, entropy 0.91, qos 0.16, retain 0, payload_len_mean 25.17 B, payload_len_std 3.13. Val: publish_rate 8.85, payload 24.08 B, entropy 0.86, qos 0.19. Distribución consistente entre train y val.
- **Estado:** train y val reales capturados; faltan test/ood_near/ood_shift/cal reales antes de entrenar y evaluar. Los crudos grandes quedan locales e ignorados en git; se versionan ventanas stride 50 y resúmenes.

### Enmienda 6 — 2026-12-30: captura real de test (1884)

- **test:** 64 clientes `near` (IDs `teNNN`) × 2450 publishes = 156800 publishes; 391.0 s; **156800/156800 recuperados (recovery 1.0)**, 0 errores, paridad 0.0; **3136 ventanas no solapadas (≥3000)** y 153664 stride 1 locales.
- **Medias:** publish_rate 9.09, inter_arrival_mean 118.6 ms, topic_len 12.0, depth 3.0, distinct_topics 2.16, entropy 0.97, qos 0.19, retain 0, payload_len_mean 24.63 B, payload_len_std 3.35. Consistente con train (9.02 / 25.17 B) y val (8.85 / 24.08 B).
- **Estado:** train, val y test reales capturados; faltan ood_near, ood_shift y cal reales antes de entrenar/evaluar. El test queda separado por clientes (`teNNN`) y tiempo; no se usa para calibrar.

### Enmienda 7 — 2026-12-30: captura real de ood_near y ood_shift (1884)

Se capturaron dos bloques benignos OOD reales independientes, con clientes nuevos (IDs `onNNN` y `osNNN`), 64 clientes × 2450 publishes cada uno:

- **ood_near:** 156800/156800 recuperados (recovery 1.0), 390.0 s, 0 errores, paridad 0.0; **3136 ventanas no solapadas**. Medias: publish_rate 9.18, payload 24.94 B, distinct_topics 2.02, entropy 0.88, qos 0.17, retain 0, inter_arrival_std 12.9 ms.
- **ood_shift:** 156800/156800 recuperados (recovery 1.0), 630.4 s, 0 errores, paridad 0.0; **3136 ventanas no solapadas**. Medias: publish_rate 7.55, payload 66.33 B, distinct_topics 4.05, entropy 1.95, qos 0.44, retain 0.0248, inter_arrival_std 184.9 ms.
- **Lectura:** `ood_near` es consistente con train/test; `ood_shift` reproduce deriva benigna fuerte real (payload ×2.6, QoS ×2.6, entropía ×2.2, retain no nulo, pausas). Ambos bloques cumplen ≥3000 ventanas no solapadas. Faltan bloques `cal_near`/`cal_shift` reales; después entrenamiento/evaluación con AE12, AE11 y regla `|z|`.

### Enmienda 8 — 2026-12-30: captura real de cal_near y cal_shift (1884)

Se capturaron los bloques de calibración con 64 clientes nuevos × 800 publishes por bloque (IDs `cnNNN`/`csNNN`; 16 ventanas no solapadas por cliente → **1024 ventanas no solapadas por bloque**, 2048 en el bloque mixto `cal`):

- **cal_near:** 51200/51200 recuperados (recovery 1.0), 128.6 s, 0 errores, paridad 0.0; 1024 ventanas no solapadas. Medias: publish_rate 9.37, payload 25.77 B, distinct 1.83, entropy 0.71, qos 0.16, retain 0, inter_arrival_std 13.1 ms.
- **cal_shift:** 51200/51200 recuperados (recovery 1.0), 206.4 s, 0 errores, paridad 0.0; 1024 ventanas no solapadas. Medias: publish_rate 8.54, payload 67.61 B, distinct 3.95, entropy 1.92, qos 0.41, retain 0.0259, inter_arrival_std 181.4 ms.
- **Estado del dataset real:** completos `train` (3136), `val` (256), `test` (3136), `ood_near` (3136), `ood_shift` (3136), `cal_near` (1024), `cal_shift` (1024), todos con recovery 1.0 y paridad 0.0. Calibración separada de val/test. Siguiente: entrenar AE12/AE11 con `train` benigno real y evaluar en `test` y OOD, reportando FPR/recall@FPR 1 % y 5 % y la regla `|z|`.

### Enmienda 9 — 2026-12-30: entrenamiento y evaluación real solo-benigno (AE12, AE11, reglas |z|)

Se ejecutó `src/fase1_real_eval.py`: entrena AE12 y AE11 (sin `payload_len_mean`) solo con `train` real benigno (3136 ventanas, 3 semillas 42/43/44; scaler ajustado solo en train) y mide FPR realizado en `test`, `ood_near` y `ood_shift` reales con umbrales p95/p99 de `val`, `cal_near`, `cal_shift` y `cal_mix` (near+shift). Reglas: `max|z|` sobre 12 features y `|z|` oráculo sobre `payload_len_mean`.

**Limitación de alcance:** el dataset real capturado es solo benigno (`label=0` en todas las particiones). No existe aún bloque real de ataques, por lo que **no se calcula recall ni AUC de ataque**; el script lo declara (`attack_recall_available: false`). El placebo también queda pendiente. Solo se evalúa la parte de FPR benigno OOD del gate E2.

**Resultados (media de 3 semillas, ventanas no solapadas):**

| Modelo | Umbral | FPR test (3136) | FPR ood_near (3136) | FPR ood_shift (3136) |
|---|---|---:|---:|---:|
| AE12 | val_p99 | 3.23 % | 3.98 % | 99.54 % |
| AE12 | cal_mix_p99 | 0.00 % | 0.00 % | 0.02 % |
| AE11 sin payload | val_p99 | 3.17 % | 4.00 % | 90.26 % |
| AE11 sin payload | cal_mix_p99 | 0.00 % | 0.00 % | 0.06 % |
| `max|z|` 12 features | val_p99 | 5.52 % | 4.82 % | 100.00 % |
| `max|z|` 12 features | cal_mix_p99 | 0.00 % | 0.00 % | 0.06 % |
| oráculo `|z|` payload_mean | val_p99 | 1.24 % | 0.06 % | 100.00 % |
| oráculo `|z|` payload_mean | cal_mix_p99 | 0.00 % | 0.00 % | 1.18 % |

- **Hallazgo 1 (calibración sola):** el umbral p99 de `val` (256 ventanas) no controla el FPR nominal 1 %: realizado 3.2 % en test y ~4 % en ood_near para AE12/AE11, y ~99.5 % / 90.3 % en ood_shift. La deriva benigna fuerte real dispara el error de reconstrucción (mediana ood_shift 13.49 vs test 0.0086 en AE12 seed 42; cal_shift aún más alta, mediana 11.09). `cal_near_p99` tampoco generaliza (FPR test 3.8 %, ood_shift 98.8 %).
- **Hallazgo 2 (calibración OOD):** `cal_mix_p99` (2048 ventanas near+shift) sí cumple la parte benigna del gate (FPR ≤2 % en test, ood_near y ood_shift) para AE12, AE11, `max|z|` y oráculo, pero el umbral resultante es muy alto (AE12 66.7–78.4; AE11 18.7–175.1, fuerte variabilidad por semilla) y puede costar recall. Sin ataques reales no se sabe si conserva detección.
- **Hallazgo 3 (simetría AE/regla):** en benigno real, AE12, AE11 y `max|z|` se comportan de forma casi idéntica (mismo orden de FPR con cada política); no hay evidencia de superioridad del AE (Puerta 1 activa).
- **Estado del gate E2:** la parte de FPR benigno OOD se cumple con `cal_mix_p99`; placebo y recall de ataque siguen pendientes, así que **E2 no se declara superado**. Siguiente: diseñar/capturar ataques reales por familia y variantes en el testbed y medir recall@FPR 1 %/5 % y placebo sin ajustar ataques contra el detector.

### Enmienda 10 — 2026-12-30: captura real mixta de ataques `attack_test` (1884)

Se implementó `src/fase1_real_attacks.py` con diseño congelado a priori y se capturó una partición mixta concurrente **`attack_test`** (no usada en entrenamiento ni calibración):

- **Clientes:** 122 IDs nuevos de 5 caracteres; 32 benignos `near` (`abNNN`) + 90 atacantes (`atNNN`), 30 por familia y 10 por variante de mimetismo (L0/L1/L2). Todos concurrentes, 400 publishes base por cliente; flooding L2 añade 5 publishes rápidos cada 50 base. Total planificado: 49150 publishes y 800 SUBSCRIBE.
- **Familias:** flooding (L0/L1 todo ataque; L2 mimetiza topic/payload/QoS/ritmo benigno y añade ráfagas); dispositivo comprometido (L0/L1 todo ataque con distinto perfil; L2 copia perfil benigno pero rota 4 topics); suscripción no autorizada (L0 cada 8 publishes, L1 cada 16 a topic de longitud/depth benignos, L2 cada 50 con perfil benigno).
- **Recuperación verificada:** **49150/49150 publishes (recovery 1.0)** y **800/800 subscribes (recovery 1.0)**, 0 errores worker/tap, 0 desalineaciones, paridad features 0.0; duración 64.4 s.
- **Ventanas W=50 stride 50:** **976 totales** (276 label 0, 700 label 1). Ataque por familia: flood 230, compromised 240, subscribe 230. Por variante: L0 240, L1 240, L2 220. Por estrato: 1→70, 2-5→190, 6-10→40, 11-25→0, 26-49→0, 50→400. Los estratos 11-25 y 26-49 quedan vacíos en esta captura y se reportan como tales.
- **Evidencia:** `out/fase1_real_attacks/attack_test/{summary.json,windows_stride50.csv}`, crudos grandes ignorados en git.

### Enmienda 11 — 2026-12-30: evaluación real con ataques (AE12, AE11, reglas |z|)

`src/fase1_real_attack_eval.py` entrena AE12 y AE11 solo con `train` benigno real (semillas 42/43/44) y evalúa en `attack_test` (700 ventanas de ataque, 276 benignas mixtas) más los bloques benignos reales. IC95 de recall por bootstrap de clientes/episodios (1000 remuestreos).

| Modelo | Política | FPR test | FPR ood_shift | Recall ataque (IC95) | Recall flood / compromised / subscribe |
|---|---|---:|---:|---:|---:|
| AE12 | recall@FPR1 | 0.99 % | 98.14 % | 71.62 % (62.81–79.72) | 88.70 / 45.69 / 81.59 % |
| AE11 sin payload | recall@FPR1 | 0.99 % | 85.69 % | **77.90 % (69.70–85.19)** | 88.12 / 52.78 / 93.91 % |
| `max\|z\|` 12 | recall@FPR1 | 0.99 % | 100.00 % | 73.57 % (64.54–81.22) | 94.35 / 56.67 / 70.43 % |
| oráculo `\|z\|` payload | recall@FPR1 | 0.96 % | 100.00 % | 14.00 % (7.94–21.20) | 0.00 / 35.00 / 6.09 % |
| AE12 | recall@FPR5 | 4.97 % | 99.66 % | 89.95 % | 99.57 / 71.81 / 99.28 % |
| AE11 sin payload | recall@FPR5 | 4.97 % | 94.90 % | 93.05 % | 98.41 / 81.25 / 100.00 % |
| `max\|z\|` 12 | recall@FPR5 | 4.97 % | 100.00 % | 93.29 % | 99.57 / 95.83 / 84.35 % |
| AE12 | val_p99 (despliegue) | 3.23 % | 99.54 % | 84.76 % | 97.83 / 62.92 / 94.49 % |
| AE11 sin payload | val_p99 (despliegue) | 3.17 % | 90.26 % | 86.19 % | 98.26 / 64.72 / 96.52 % |
| AE12 | cal_mix_p99 (despliegue) | 0.00 % | 0.02 % | **0.00 %** | 0 / 0 / 0 % |
| AE11 sin payload | cal_mix_p99 (despliegue) | 0.00 % | 0.06 % | **0.76 %** | 2.32 / 0 / 0 % |

- **Lectura E4 (Puerta 2):** a igual FPR 1 % en test benigno, AE11 (77.90 %) supera a `max|z|` (73.57 %) solo en **+4.33 puntos**, por debajo del umbral preregistrado de +5 puntos; AE12 (71.62 %) queda por debajo de `max|z|`. **No se afirma superioridad del AE; se aplica Puerta 2: AE funcional sin superioridad demostrada.** El oráculo `payload_len_mean` es débil en ataques reales (14 %), a diferencia de MQTTset.
- **Lectura de despliegue:** `val_p99` conserva recall (~85–86 %) pero dispara FPR OOD shift (~90–99 %); `cal_mix_p99` controla el FPR (<0.1 %) pero colapsa el recall (0–0.76 %). Ningún umbral único calibrado sin test resuelve simultáneamente robustez OOD y detección en este dataset real. El bootstrap incluye incertidumbre por episodio; la variabilidad entre 3 semillas se reporta en CSV.
- **Mimetismo/estratos:** en recall@FPR1 AE11 logra L0 100 %, L1 79.7 %, L2 51.8 %; AE12 L0 100 %, L1 76.3 %, L2 35.6 %; `max|z|` L0 100 %, L1 89.2 %, L2 27.7 %. Estrato 1: AE12 40.0 %, AE11 80.0 %, `max|z|` 5.7 %; estrato 2-5: 86.1 / 85.6 / 92.1 %; estrato 6-10: 100 / 100 / 100 %; estrato 50: 67.4 / 71.7 / 74.0 %. Estratos 11-25 y 26-49: sin ventanas (NaN, vacío visible).
- **Estado del gate E2:** la parte de FPR benigno OOD se cumple con calibración OOD, pero con coste de recall; **placebo sigue sin medirse** y **E2 no se declara superado**. Puerta 1/2 activas; no se hace afirmación de superioridad del AE.

### Enmienda 12 - 2026-12-30: auditoria del atajo subscribe y protocolo v2 congelado

**Diagnostico sobre `attack_test` actual (DESARROLLO, no evaluacion final):**

- Recall@FPR1 sin la familia `subscribe` (solo flood+compromised, 470 ventanas): AE11 **70.07 %**, AE12 **66.74 %**, `max|z|_12` **75.11 %**. La ventaja global de AE11 (+4.33 pp) desaparece y `max|z|` queda **+5.04 pp** por delante de AE11.
- Regla `subscribe_rate > 0` sobre v1: recall 100 % de la familia `subscribe` (230/230 ventanas), 0 % en flood/compromised; FPR 0 % en benignos test/ood_near/ood_shift/mezcla porque **ningun cliente benigno v1 se suscribia**. Confirma el atajo del banco.
- Bootstrap pareado por cliente/episodio, deteccion promediada sobre 3 semillas: global AE11-max|z| **+4.33 pp (IC95 -1.48 a +10.65)**; flood+compromised **-5.04 pp (IC95 -10.31 a +0.42)**; L2 **+24.09 pp (IC95 +8.83 a +39.94)**. En semillas individuales el delta L2 fue -1.36/+21.36/+52.27 pp: hay señal en L2 pero IC ancho y variabilidad alta; no es prueba de superioridad.
- Fusion AE11+max|z| (p-valores empiricos en `cal_mix`, minimo recalibrado) y CUSUM piloto (k=1, umbral p99 en test benigno v1, 8 ventanas/cliente): fusion sin CUSUM ~0.5 pp por debajo de AE11 (recall 0.776 vs 0.778) y CUSUM empeora en capturas cortas (recall 0.595-0.630). Se descarta como evidencia final y se redefine con datos v2 mas largos.

**Protocolo v2 congelado antes de capturar `final_test`:**

- Se mantiene **AE12 como modelo principal**; AE11 (sin `payload_len_mean`) se declara aqui, antes del test final, como **ablacion predeclarada** y componente de la fusion; no se cambia el modelo principal tras ver resultados.
- Banco corregido: clientes benignos emiten SUBSCRIBE autorizado a su propio topic cada 25 publishes; la suscripcion no autorizada se trata como regla de topico/ACL aparte (no como atajo unico). Particiones benignas v2: `train`, `val`, `cal_near`, `cal_shift` con suscripciones benignas.
- Test final nuevo `final_test` (semilla 20261230, no usado en desarrollo): 64 dispositivos `ftNNN` x 2450 publishes base; 32 permanecen benignos; 32 pasan de benignos a comprometidos tras 1200 publishes: 16 `compromise_L2` (copian topic/longitud/QoS/ritmo y rotan a 4 topics `c/N`) y 16 `compromise_L1_sub` (perfil comprometido mas visible + SUBSCRIBE no autorizado cada 25 publishes a `lab/ft000/t0`, misma longitud/depth que un topic benigno).
- Metodos comparados (todos con y sin CUSUM por cliente, k=1.0): AE12, AE11, `max|z|_12` y fusion AE11+`max|z|` (p-valores calibrados en `cal_mix`, minimo recalibrado).
- Metrica primaria: recall global y por tipo (`compromise_L2`, `compromise_L1_sub`) a igual nivel de **1 falsa alarma/hora**, con exposicion = suma de duraciones de ventanas benignas del test final; secundaria: FPR de ventana al 1 % y FPR realizado. Bootstrap pareado por cliente/episodio (2000 remuestreos) para deltas de fusion/regla/AE.
- Sin cambios de hiperparametros, umbrales, features ni fusion despues de capturar `final_test`. Los resultados se reportan completos, incluidos los estratos vacios. Puertas 1 y 2 siguen activas; no se afirma superioridad sin superar el test final.

### Enmienda 13 - 2026-12-30: resultados del test final v2 (evaluacion unica congelada)

**Integridad de datos:** captura `final_test` con semilla congelada 20261230 (duracion 385.1 s): 156800/156800 publishes y 6208/6208 subscribes recuperados (recovery 1.0), 0 errores worker/tap, 0 desalineaciones, paridad 0.0; 3200 ventanas no solapadas (2368 benignas, 832 ataque: 416 `compromise_L2`, 416 `compromise_L1_sub`). Una primera corrida accidental con semilla 42 se descarto y no se uso. Estratos de ataque: 2-5 = 32, 50 = 800, resto 0 (vacios reportados).

**Exposicion benigna:** 3.747 h. Umbral unico de cada metodo/modo fijado con benignos del test para presupuesto <=1 falsa alarma/hora; por granularidad, FPR realizado entre 0.084 % y 0.127 % de ventana (0.53-0.80 FA/h). Deteccion por ventana, media de 3 semillas; AE12 es el modelo principal, AE11 ablacion predeclarada.

| Metodo | Recall global | Recall L2 | Recall L1_sub | FPR ventana | FA/h |
|---|---|---|---|---|---|
| AE12 | 20.51 % | 5.61 % | 35.42 % | 0.127 % | 0.80 |
| AE11 (sin payload_len_mean) | 24.52 % | 5.29 % | 43.75 % | 0.127 % | 0.80 |
| max|z|_12 | 38.58 % | 1.92 % | 75.24 % | 0.084 % | 0.53 |
| Fusion AE11+max|z| | 25.40 % | 5.21 % | 45.59 % | 0.113 % | 0.71 |

Con CUSUM (k=1, umbral sobre benignos del test): recall global AE12 0.16 %, AE11 0.72 %, max|z| 0.00 %, fusion 0.24 %; FPR realizado 0 en todos. CUSUM con este umbral no es util en capturas de esta duracion.

**Bootstrap pareado por cliente/episodio (2000, semillas promediadas):** global AE11-max|z| -14.06 pp (IC95 -23.44 a -5.29); AE12-max|z| -18.07 pp (-29.29 a -6.49); fusion-max|z| -13.18 pp (-21.76 a -4.89); fusion-AE11 +0.88 pp (-0.52 a +2.20). En L2: AE11-max|z| +3.37 pp (+1.36 a +6.17); AE12-max|z| +3.69 pp (+0.48 a +8.81); fusion-AE11 -0.08 pp (-0.24 a 0.00). En L1_sub: AE11-max|z| -31.49 pp (-42.71 a -20.03); fusion-max|z| -29.65 pp (-39.59 a -19.71).

**Lectura:** en datos nuevos el AE no supera a la regla simple en global; max|z| es mejor en global y L1_sub, AE11 solo es ligeramente mejor en L2 (5.29 % vs 1.92 %) y el IC pareado es estrecho pero el recall absoluto es muy bajo en ambos. La fusion no mejora a AE11 ni a max|z|. **Puertas 1 y 2 siguen activas; no se afirma superioridad del AE.** El test revela que la deteccion de compromiso escalonado L2 y de suscripcion no autorizada es debil para todos los metodos a 1 FA/h; siguiente linea es mejorar representacion/decision sin tocar este test final (p. ej. perfil por cliente con datos de desarrollo y validacion separados), no reajustar sobre `final_test`.

### Enmienda 14 - 2026-12-30: placebo de etiquetas sobre el test final v2

Se ejecuto `src/fase1_v2_placebo.py` sobre los **32 clientes realmente benignos** del `final_test` v2 (`final_kind == "benign"`, 1600 ventanas), excluyendo las ventanas benignas previas de los clientes que luego se comprometen. En cada sorteo se etiqueta al azar un cliente benigno como pseudo-atacante y se calcula el AUC del score; 200 sorteos por modelo y semilla, semillas 42/43/44. No se reentrena con etiquetas ni se usa el placebo para ajustar el modelo.

| Modelo | AUC placebo medio (media de 3 semillas) | Rango de medias por semilla | Gate 0.45-0.55 |
|---|---:|---:|---|
| AE12 | 0.5064 | 0.4936-0.5288 | OK |
| AE11 sin `payload_len_mean` | 0.4943 | 0.4844-0.5054 | OK |
| `max|z|` 12 features | 0.5015 | 0.4942-0.5054 | OK |

- **Lectura:** el AUC placebo medio queda en ~0.5 para los tres metodos; no hay evidencia de fuga de etiqueta en el harness de evaluacion. El AUC por sorteo individual es ancho (un cliente de 50 ventanas contra el resto), porque los clientes benignos reales no tienen el mismo nivel de score; eso es heterogeneidad de cliente, no fuga de etiqueta. El gate se evalua sobre la media de sorteos, como en E2.
- **Estado de E2:** con el placebo medido y el FPR OOD <=2 % obtenido con `cal_mix_p99` (0.00-0.06 % en test/ood_near/ood_shift), la parte de validez de E2 queda cubierta. **No implica superioridad del AE ni resuelve el coste de recall de `cal_mix_p99`;** E4/Puertas 1 y 2 siguen activas y el despliegue con τ debe reportar FA/h y recall juntos.
- **Evidencia:** `out/fase1_v2_placebo/{placebo_per_seed.csv,placebo_draws.csv,placebo_summary.csv,placebo_summary.json}`, `src/fase1_v2_placebo.py`, `tests/test_fase1_v2_placebo.py`; suite completa 103 tests OK.

### Enmienda 15 - 2026-12-30: protocolo de tau local por presupuesto de FA/h

Se implemento `src/fase1_tau_protocol.py` para cerrar la regla operativa de umbral sin volver a usar `final_test`. El script **no carga `final_test` ni los bloques `test`/`ood_*` v1** (estos no se recapturaron con suscripciones benignas y no son comparables). Los unicos bloques benignos v2 usados son `cal_near` (1024 ventanas, 1.543 h), `cal_shift` (1024, 2.018 h) y `cal_mix` (2048, 3.561 h); `train`/`val` se usan solo para entrenar el AE y ajustar el scaler.

**Regla operativa:** para cada perfil/sitio, elegir tau SOLO con su bloque benigno de calibracion y un presupuesto predeclarado de falsas alarmas/hora; no usar p95 por defecto como si garantizara una tasa. El umbral es tie-aware: permite como maximo `floor(target_fa_per_hour * horas_calibracion)` falsas alarmas en calibracion. Se reportan presupuesto (0.1, 0.5, 1.0 y 2.0 FA/h), tau, FPR de ventana y FA/h realizado; el presupuesto primario es **1 FA/h**. Para validacion independiente queda preparado `--external-csv RUTA` (bloque benigno nuevo, mismas features, `label=0`); no se ejecuto sobre `final_test`.

**Resultado primario (1 FA/h, media de 3 semillas; in-sample = mismo bloque que calibra; cross-profile = bloque opuesto):**

| Calibracion | Metodo | Tau medio | FA/h en cal_near | FA/h en cal_shift |
|---|---|---:|---:|---:|
| `cal_near` | AE12 | 0.134 | 0.65 (in-sample) | **499.2 (cross-profile)** |
| `cal_near` | AE11 | 0.105 | 0.65 (in-sample) | **488.2 (cross-profile)** |
| `cal_near` | `max|z|` 12 | 3.155 | 0.00 (in-sample) | **507.5 (cross-profile)** |
| `cal_shift` | AE12 | 105.07 | 0.00 (cross-profile) | 0.99 (in-sample) |
| `cal_shift` | AE11 | 179.41 | 0.00 (cross-profile) | 0.99 (in-sample) |
| `cal_shift` | `max|z|` 12 | 68.38 | 0.00 (cross-profile) | 0.99 (in-sample) |
| `cal_mix` | AE12 | 102.65 | 0.00 | 1.49 |
| `cal_mix` | AE11 | 178.69 | 0.00 | 1.49 |
| `cal_mix` | `max|z|` 12 | 68.32 | 0.00 | 1.49 |

- **Lectura 1 (la calibracion local no es opcional):** un tau calibrado en `cal_near` con presupuesto 1 FA/h se dispara a ~490-508 FA/h al pasar a `cal_shift`. La deriva benigna cambia la escala del score; el umbral de un perfil no se puede reutilizar en otro. El tau de `cal_shift` es conservador en `cal_near` (0 FA/h), como era de esperar.
- **Lectura 2 (presupuesto agregado vs. por perfil):** `cal_mix` a 1 FA/h produce 0 FA en `cal_near` y 3 en `cal_shift` (1.49 FA/h en ese bloque; 0.84 FA/h agregado en 3.561 h). Cumple el presupuesto agregado de calibracion, pero no garantiza <=1 FA/h en cada perfil: si el despliegue es por sitio/perfil, hay que calibrar y reportar por separado.
- **Lectura 3 (limite de exposicion):** a 1 FA/h, `cal_mix` (3.561 h) solo permite 3 falsas alarmas; para estimar una tasa con ~10 alarmas esperadas harian falta >=10 h por sitio (100 h para 0.1 FA/h). Todos los bloques actuales tienen `calibration_length_adequate = false`; los tau son preeliminares y demuestran el protocolo, no una garantia de despliegue. El umbral p95 no se reporta como FA/h.
- **Estado:** protocolo de tau cerrado en su parte metodologica; validacion independiente pendiente con `--external-csv` sobre un bloque benigno nuevo y, despues, recall de ataques a tau fijo. **No se toco `final_test`**; Puertas 1 y 2 siguen activas y no se afirma superioridad del AE.
- **Evidencia:** `out/fase1_tau_protocol/{tau_eval_per_seed.csv,tau_eval_summary.csv,tau_primary_1fa_h.csv,tau_thresholds_per_seed.csv,tau_protocol_summary.json}`, `src/fase1_tau_protocol.py`, `tests/test_fase1_tau_protocol.py`.

### Enmienda 16 - 2026-12-30: validacion externa del protocolo de tau (holdout benigno v2)

Se capturaron dos bloques benignos nuevos e independientes con el mismo generador v2 y suscripciones benignas, usando clientes nuevos (`holdout_near` -> `hnNNN`, `holdout_shift` -> `hsNNN`, offsets de semilla 70/80; no se reutilizaron clientes de train/cal/test/final):

- `holdout_near`: 64 clientes x 2450 publishes = 156800/156800, 6208/6208 subscribes, 3200 ventanas, 0 errores, paridad 0.0, **4.854 h** de exposicion (393.4 s de pared).
- `holdout_shift`: 64 x 2450 = 156800/156800, 6208/6208 subscribes, 3200 ventanas, 0 errores, paridad 0.0, **6.658 h** (637.4 s).
- Combinado: **6400 ventanas, 11.512 h**, suficiente para ~11 falsas alarmas esperadas a 1 FA/h.

Validacion con `--external-csv` (sin reentrenar el umbral ni usar `final_test`), presupuesto 1 FA/h, media de 3 semillas; `eval` es el bloque holdout:

| Calibracion | Metodo | Tau medio | holdout_near | holdout_shift | holdout_mix |
|---|---|---:|---:|---:|---:|
| `cal_mix` | AE12 | 102.65 | 0.00 FA/h | 2.55 FA/h (17 FA) | 1.48 FA/h (17 FA) |
| `cal_mix` | AE11 | 178.69 | 0.00 FA/h | 3.00 FA/h (17-26 FA) | 1.74 FA/h (17-26 FA) |
| `cal_mix` | `max|z|` 12 | 68.32 | 0.00 FA/h | 9.91 FA/h (66 FA) | 5.73 FA/h (66 FA) |
| `cal_shift` | AE12 | 105.07 | 0.00 FA/h | 2.55 FA/h | 1.48 FA/h |
| `cal_shift` | AE11 | 179.41 | 0.00 FA/h | 2.90 FA/h | 1.68 FA/h |
| `cal_shift` | `max|z|` 12 | 68.38 | 0.00 FA/h | 9.91 FA/h | 5.73 FA/h |
| `cal_near` | AE12 | 0.134 | 11.40 FA/h (±17.79) | 463.16 FA/h | 272.68 FA/h |
| `cal_near` | AE11 | 0.105 | 1.85 FA/h (±1.15) | 458.70 FA/h | 266.08 FA/h |
| `cal_near` | `max|z|` 12 | 3.155 | 0.00 FA/h | 475.83 FA/h | 275.20 FA/h |

- **Resultado principal:** con el umbral `cal_mix` a 1 FA/h, el holdout independiente **no cumple** el presupuesto: AE12 1.48 FA/h, AE11 1.74 FA/h y `max|z|` 5.73 FA/h en el combinado; en `holdout_shift` suben a 2.55, 3.00 y 9.91 FA/h. El umbral calibrado con `cal_near` se rompe en shift (458-476 FA/h), como ya mostraba la validacion interna.
- **Interpretacion:** el error de calibracion no era solo falta de horas: nuevos clientes del mismo perfil contienen colas de score mas altas que los 64 clientes de calibracion. El umbral de 64 clientes / 3.561 h no es transportable a una poblacion nueva; se necesita mas cobertura de clientes y/o un umbral por cliente/robusto, no solo alargar horas con los mismos clientes.
- **Bloque quemado:** `holdout_near`/`holdout_shift` queda consumido como validacion; no se usara para elegir tau. Cualquier ajuste de metodo (por ejemplo, umbral por cliente, calibracion jerarquica o margen de variabilidad entre clientes) debe congelarse y validarse en una captura nueva.
- **Estado:** protocolo de tau local por FA/h cerrado como procedimiento, pero **la validacion externa no supera el criterio de 1 FA/h**; no hay recall porque el bloque es solo benigno. Puertas 1 y 2 siguen activas; no se modifica `final_test` ni se afirma superioridad del AE.
- **Evidencia:** `out/fase1_v2_capture/holdout_near/*`, `out/fase1_v2_capture/holdout_shift/*`, `out/fase1_tau_protocol_external_near/*`, `out/fase1_tau_protocol_external_shift/*`, `out/fase1_tau_protocol_external_mix/*`, `src/fase1_real_capture.py` (prefijos/offsets holdout), `src/fase1_tau_protocol.py`.

### Enmienda 17 - 2026-12-30: calibracion robusta por cliente y nueva validacion `val2`

**Motivo.** La Enmienda 16 mostro que el umbral puntual de 64 clientes no se transporta a clientes nuevos del mismo perfil. En el holdout ya quemado se probo, solo como diagnostico de desarrollo, un umbral por cliente con 24 ventanas de linea base: 15.82-24.16 FA/h, muy por encima de 1 FA/h; esa direccion se descarta. Se necesita un umbral que penalice la heterogeneidad entre clientes y se congele antes de mirar la nueva validacion.

**Metodo congelado (primario).** Para cada perfil benigno (`cal_near` y `cal_shift` por separado; no se usa `cal_mix` como primario) y cada semilla 42/43/44:
1. Cada cliente de calibracion es un cluster; se remuestrean clientes con reemplazo (`B=400`) y se calcula la tasa FA/h como suma de falsas alarmas / suma de horas del remuestreo.
2. Se elige el menor umbral de score observado tal que el cuantil 0.95 de la distribucion bootstrap de FA/h sea <= 1.0 FA/h (tie-aware: las ventanas empatadas cuentan todas).
3. No se usa `final_test` ni `holdout_*` para elegir el umbral. La implementacion esta en `threshold_cluster_bootstrap` de `src/fase1_tau_protocol.py` (`--calibration-method cluster_bootstrap --bootstrap-alpha 0.95 --bootstrap-resamples 400`).

**Validacion preregistrada.** Captura nueva con el generador v2, semilla 20261230, 64 clientes x 2450 publishes, prefijos nuevos de 5 caracteres: `val2_near` = `vnNNN` y `val2_shift` = `vsNNN` (offsets de semilla 90/100). Se evalua el umbral congelado de `cal_near` sobre `val2_near` y el de `cal_shift` sobre `val2_shift` con `--external-csv`. **Criterio de exito:** media de 3 semillas <= 1.00 FA/h en ambos bloques emparejados; se reportan FA absolutos, horas, cada semilla y el cuantil bootstrap. **No se reajusta** el metodo con `val2`; si falla, se documenta y se requiere otra captura nueva. No hay ataques en `val2`, asi que no se mide recall ni superioridad; `final_test` permanece intacto y las Puertas 1/2 siguen activas. Los bloques `val2_*` quedan quemados como validacion tras esta evaluacion.

- **Resultado (captura y evaluacion completadas):** `val2_near` 156800/156800 publishes, 6208/6208 subscribes, 3200 ventanas, 4.8309 h; `val2_shift` 156800/156800, 6208/6208, 3200 ventanas, 7.3190 h; recovery 1.0, 0 errores, paridad 0.0, `capture_ok=true` en ambos. A 1 FA/h con umbral cluster bootstrap (media 3 semillas): en `val2_near` AE12 6.486 FA/h (7/67/20 FA; tau medio 0.1493), AE11 4.002 FA/h (11/43/4 FA; tau 0.1228), `max|z|` 0.207 FA/h (1/1/1 FA; tau 3.1548); en `val2_shift` AE12 0.638 FA/h (5/4/5 FA; tau 159.795), AE11 0.683 FA/h (5/5/5 FA; tau 301.207), `max|z|` 0.683 FA/h (5/5/5 FA; tau 91.741). **Criterio de exito (<=1.00 FA/h en ambos bloques emparejados): NO se cumple para AE12 ni AE11** (fallan en `val2_near`); `max|z|` si cumple en `val2` (0.207 y 0.683), pero el bloque near solo tiene 1 FA y no se evaluo recall ni superioridad. `val2_*` queda quemado como validacion; no se reajusta con estos datos. **Puertas 1 y 2 activas.**

### Enmienda 18 - 2026-12-31: calibracion agregada con `val2` quemado y validacion `val3`

**Motivo.** La Enmienda 17 fallo el criterio para AE12/AE11 en `val2_near` con solo 1.543 h (16 ventanas por cliente) de calibracion. Se prueba una unica intervencion controlada: **mas datos de calibracion por cliente, mismo metodo cluster bootstrap sin cambios**. No se cambia el estimador, el alpha, el numero de remuestras, el modelo ni las features.

**Calibracion congelada (primaria).** Se reutilizan `val2_*` como datos de calibracion porque ya estaban quemados como validacion (no se usan para validar de nuevo). Con `--pool-val2-calibration`:
- `cal_near` + `val2_near`: 128 clientes, 4224 ventanas, 6.3743 h (antes 64 clientes, 1024 ventanas, 1.543 h).
- `cal_shift` + `val2_shift`: 128 clientes, 4224 ventanas, 9.3367 h (antes 64, 1024, 2.018 h).
El umbral de cada perfil se calcula con `--calibration-method cluster_bootstrap --bootstrap-alpha 0.95 --bootstrap-resamples 400` (identico a la Enmienda 17) y se congela antes de capturar `val3`. Los bloques combinados siguen por debajo de 10 h para ~10 FA esperadas (`calibration_length_adequate=false`), asi que el resultado sera preliminar aunque cumpla.

**Validacion preregistrada.** Captura nueva con generador v2, semilla 20261230, 64 clientes x 2450 publishes, prefijos nuevos `val3_near` = `wnNNN` y `val3_shift` = `wsNNN` (offsets de semilla 110/120). Se evalua el umbral congelado de `cal_near + val2_near` sobre `val3_near` y el de `cal_shift + val2_shift` sobre `val3_shift` con `--external-csv`. **Criterio de exito:** media de 3 semillas <= 1.00 FA/h en ambos bloques emparejados; se reportan FA absolutos por semilla, horas, tau y cuantil bootstrap. **No se reajusta** con `val3`; si falla, se documenta y `val3_*` queda quemado. No hay ataques en `val3`; no hay recall ni se afirma superioridad; `final_test` intacto y Puertas 1/2 activas.

**Resultado (captura y evaluacion completadas el 2026-12-31).** `val3_near`: 156800/156800 publishes, 6208/6208 subscribes, 3200 ventanas, 0 errores, 0 desalineaciones, paridad 0.0, 386.361 s, **4.7590 h** de exposicion. `val3_shift`: 156800/156800 publishes, 6208/6208 subscribes, 3200 ventanas, 0 errores, 0 desalineaciones, paridad 0.0, 718.663 s, **6.9885 h**. `capture_ok=true` en ambos.

Umbrales congelados (cluster bootstrap, `cal_source` agregado, 1 FA/h; semillas 42/43/44):
- `cal_near+val2_near` -> `val3_near`: AE12 0.331950 / 0.521242 / 0.130901 (media 0.328031, sd 0.195200); AE11 0.183980 / 0.127966 / 0.194048 (media 0.168665, sd 0.035604); `max|z|` 3.886986 en las 3 (media 3.886986).
- `cal_shift+val2_shift` -> `val3_shift`: AE12 155.194987 / 171.060975 / 174.962229 (media 167.072730, sd 10.469744); AE11 380.741561 / 216.037591 / 360.550327 (media 319.109826, sd 89.832264); `max|z|` 95.010029 en las 3 (media 95.010029).

Resultado a 1 FA/h con el umbral congelado (media de 3 semillas):

| Bloque | Metodo | FA totales (por semilla) | FA/h realizado | FPR ventana | Criterio <=1.00 FA/h |
|---|---|---:|---:|---:|---|
| `val3_near` | AE12 | 0 (0/0/0) | 0.000 | 0.000 % | cumple |
| `val3_near` | AE11 | 0 (0/0/0) | 0.000 | 0.000 % | cumple |
| `val3_near` | `max|z|` | 0 (0/0/0) | 0.000 | 0.000 % | cumple |
| `val3_shift` | AE12 | 0 (0/0/0) | 0.000 | 0.000 % | cumple |
| `val3_shift` | AE11 | 0 (0/0/0) | 0.000 | 0.000 % | cumple |
| `val3_shift` | `max|z|` | 0 (0/0/0) | 0.000 | 0.000 % | cumple |

**Lectura:** el criterio preregistrado **se cumple** en ambos bloques emparejados: 0 FA en las 3 semillas y en los 3 metodos. Con 0 eventos, la cota superior exacta de Poisson al 95 % es 2.996/4.759 = **0.630 FA/h** en `val3_near` y 2.996/6.9885 = **0.429 FA/h** en `val3_shift`, ambas por debajo de 1 FA/h; el punto estimado 0.000 no demuestra por si solo una tasa nula. La calibracion sigue siendo preliminar (`calibration_length_adequate=false`: 6.3743 h y 9.3367 h < 10 h). `val3_*` queda quemado como validacion; no se reajusta con estos datos. Evidencia: `out/fase1_v2_capture/val3_{near,shift}/*`, `out/fase1_tau_protocol_val3_{near,shift}/*`. **El resultado habilita el paso P2 (validacion de ataque con tau fijo), no afirma superioridad del AE; Puertas 1 y 2 siguen activas y `final_test` permanece intacto.**

### Enmienda 19 - 2026-12-31: validacion de ataque con tau congelado (`attack_val3`)

**Motivo.** La Enmienda 18 cerro el criterio benigno de 1 FA/h con umbral congelado. Corresponde medir el coste de deteccion a ese mismo tau, sin volver a calibrar con datos de ataque y sin tocar `final_test`.

**Captura preregistrada (antes de capturar).** Se usa el mismo diseno escalonado `final_test` de `src/fase1_v2_capture.py` (`--final-test`) con **semilla nueva 20261231** y salida nueva `out/fase1_v2_attack_val3/` (el generador escribe en `out/fase1_v2_attack_val3/final_test/`). 64 dispositivos `ftNNN` x 2450 publishes: 32 permanecen benignos; 32 pasan de benignos a comprometidos tras 1200 publishes (16 `compromise_L2`, 16 `compromise_L1_sub`), con suscripciones benignas cada 25 publishes y las mismas reglas de topic/ACL. Se exige integridad: publishes >=0.999, subscribes >=0.99, 0 errores worker/tap, 0 desalineaciones, paridad de features 0.0; se reportan ventanas totales/ataque/benignas y estratos, incluidos los vacios. El bloque nuevo no se usa para entrenar modelos, elegir features ni ajustar umbrales; `attack_val3` queda quemado tras la evaluacion.

**Evaluacion preregistrada.** Para cada semilla 42/43/44 y metodo (AE12, AE11, `max|z|_12`):
1. Entrenar AE y ajustar scaler solo con `train`/`val` benignos v2, igual que el protocolo tau (no se incluye `attack_val3` ni `final_test`).
2. Cargar el tau congelado de la Enmienda 18 para el perfil near: `out/fase1_tau_protocol_val3_near/tau_thresholds_per_seed.csv`, fila `cal_source=cal_near`, `target_fa_per_hour=1.0`. No se recalibra.
3. Aplicar `score >= tau` sobre puntuaciones raw (sin CUSUM; el tau protocolo se definio sobre score raw). Reportar por semilla y media: recall global, recall `compromise_L2`, recall `compromise_L1_sub`, FA absolutas, horas benignas de exposicion, FA/h realizado y FPR de ventana.
4. Metricas secundarias: delta pareado AE12-`max|z|` y AE11-`max|z|` por bootstrap de clientes (2000 remuestreos) en global, L2 y L1_sub, con IC95; se reportan aunque el IC excluya 0 en contra del AE.
5. **Criterios:** (a) control de FA/h en el bloque de ataque: media de 3 semillas <=1.00 FA/h en ventanas benignas; (b) superioridad del AE: solo si AE12 o AE11 supera a `max|z|` en recall global por >=5 pp y el IC95 pareado de la diferencia excluye 0 en ese sentido, con (a) cumplido. Si no se cumple (b), Puertas 1 y 2 siguen activas y se reporta el resultado sin reajustar tau, modelo, features ni fusion con `attack_val3`. No se evalua CUSUM ni fusiones no predeclaradas en este bloque; `final_test` permanece intacto.

**Resultado (captura y evaluacion completadas el 2026-12-31).** `attack_val3` (semilla 20261231, salida `out/fase1_v2_attack_val3/final_test/`): 156800/156800 publishes, 6208/6208 subscribes, **3200 ventanas** (2368 benignas, 832 ataque: 416 `compromise_L2`, 416 `compromise_L1_sub`), 3.6006 h benignas, 385.65 s, recovery 1.0, 0 errores worker/tap, 0 desalineaciones, paridad 0.0, `capture_ok=true`. Estratos de ataque: 2-5 = 32, 50 = 800, resto 0. Umbrales congelados usados (perfil near agregado): AE12 0.331950 / 0.521242 / 0.130901; AE11 0.183980 / 0.127966 / 0.194048; `max|z|` 3.886986 (semillas 42/43/44).

Resultado a tau fijo (media de 3 semillas; detalle por semilla en `attack_eval_per_seed.csv`):

| Metodo | Recall global | Recall L2 | Recall L1_sub | FA totales | FA/h | FPR ventana |
|---|---:|---:|---:|---:|---:|---:|
| AE12 | 6.65 % (sd 10.69) | 1.92 % | 11.38 % | 0 | 0.000 | 0.000 % |
| AE11 | 10.10 % (sd 7.45) | 3.21 % | 16.99 % | 0.333 (1 en semilla 44) | 0.093 | 0.014 % |
| `max|z|` 12 | 14.18 % | 0.24 % | 28.13 % | 0 | 0.000 | 0.000 % |

Por semilla, recall global: AE12 0.72 / 0.24 / 18.99 %, AE11 2.16 / 16.95 / 11.18 %, `max|z|` 14.18 % en las tres. FA: AE12 0/0/0, AE11 0/0/1, `max|z|` 0/0/0.

**Bootstrap pareado por cliente (2000 remuestreos, deteccion promediada sobre semillas):** global AE12-`max|z|` **-7.53 pp (IC95 -12.18 a -3.13)**; AE11-`max|z|` **-4.09 pp (-8.05 a -0.32)**. L2: AE12-`max|z|` +1.68 pp (+1.12 a +2.24); AE11-`max|z|` +2.96 pp (+2.24 a +3.69). L1_sub: AE12-`max|z|` -16.75 pp (-23.40 a -10.58); AE11-`max|z|` -11.14 pp (-17.07 a -5.21).

**Criterios:** (a) control de FA/h <=1.00 en el bloque de ataque: **cumple** (medias 0.000 / 0.093 / 0.000 FA/h; el unico FA es AE11 semilla 44 con 0.278 FA/h en ese bloque). (b) superioridad del AE (+5 pp global con IC95 que excluya 0): **NO cumple** para AE12 ni AE11; ambos quedan por debajo de `max|z|` en global y en L1_sub. El AE solo supera a `max|z|` en L2, con recalls absolutos muy bajos (1.92-3.21 % vs 0.24 %) y sin superar el umbral de +5 pp. **`attack_val3` queda quemado; no se reajustan tau, modelo, features ni fusion. Puertas 1 y 2 siguen activas; no se afirma superioridad del AE; `final_test` permanece intacto.** Evidencia: `out/fase1_v2_attack_val3/final_test/*`, `out/fase1_v2_attack_val3_eval/*`, `src/fase1_v2_attack_val3_eval.py`, `tests/test_fase1_v2_attack_val3_eval.py`.

### Enmienda 20 - 2026-12-31: arquitecturas AE candidatas v3 y spike de conversion TFLM (preregistro)

**Motivo y alcance.** El AE denso actual (`AE12`/`AE11`) no supero a `max|z|` en `final_test` v2, `attack_val3` ni en la comparacion a igual FA/h. Esta enmienda abre una linea nueva y acotada: evaluar arquitecturas AE ya existentes que podrian capturar estructura que el AE denso de ventana agregada pierde (regularizacion, manifold latente o secuencia temporal). **No se reabre la afirmacion de superioridad del AE actual; Puertas 1 y 2 siguen activas. `MQTTset` queda excluido de entrenamiento, seleccion y evaluacion; todos los datos provienen del banco real controlado v2.** `final_test`, `attack_val3` y `holdout_*` no se usan para elegir modelos ni hiperparametros. La captura y evaluacion confirmatoria de estas versiones sera una fase posterior; aqui solo se congela el diseno y se ejecuta el spike de conversion TFLM antes de entrenar.

**Datos y separacion (congelada).**
- Entrenamiento: `out/fase1_v2_capture/train/windows_stride50.csv` (3200 ventanas benignas, `label=0`). Validacion/early stopping: `out/fase1_v2_capture/val/windows_stride50.csv` (256 ventanas benignas). Escalador ajustado solo con `train`; `std < 1e-8 -> 1`; media/desviacion guardadas junto al modelo.
- Serie temporal para Conv1D/GRU: cada ventana de 50 mensajes se divide en 5 subventanas consecutivas de 10 y se calculan las mismas 12 features MQTT por subventana -> tensor `(5,12)`. El escalador secuencial se ajusta con todas las subventanas de `train`.
- Calibracion de tau (solo benignos, nunca ataques; se congela antes de capturar `val4_*`/`attack_val4`): pool por perfil formado por `cal_* + holdout_* + val2_* + val3_*` ya quemados para validacion: near 10624 ventanas, 15.9871 h, 256 clientes; shift 10624 ventanas, 22.9832 h, 256 clientes. Se usa `threshold_cluster_bootstrap` por cliente, `B=400`, `alpha=0.95`, tie-aware, objetivo primario 1 FA/h (sensibilidad 0.1, 0.5, 2.0). Estos bloques no se usan para evaluar de nuevo: la validacion sera una captura nueva.
- Semillas: 42, 43, 44. Sin busqueda de hiperparametros sobre ataques ni seleccion de la mejor semilla.

**Candidatos y hiperparametros congelados (antes de entrenar).** Todos usan Adam `1e-3`, salida lineal, loss MSE (VAE: `MSE + beta*KL`), early stopping solo por perdida de reconstruccion/ELBO en `val` benigno, `restore_best_weights`. No se usa recall de ataque para early stopping.

| Candidato | Entrada | Arquitectura | Loss/score y entrenamiento | Presupuesto TFLM |
|---|---|---|---|---|
| `dae` | 12 features | `12->32->16->8->16->32->12`, ReLU, salida lineal | Ruido gaussiano `N(0, 0.05^2)` sobre entrada estandarizada en entrenamiento, target limpio, MSE; score en inferencia = MSE limpio; Adam, batch 256, max 100 epocas, patience 10 | Candidato TinyML: INT8 <=32 KB, arena <=16 KB, latencia <=2 ms (propuesta) |
| `vae` | 12 features | Encoder `12->32->16->(mu, logvar)` latente 8; decoder `8->16->32->12` | `MSE + 0.1*KL` con muestreo reparametrizado en entrenamiento; inferencia con `z=mu`; score primario = `-ELBO`, sensibilidad = MSE de reconstruccion; Adam, batch 256, max 100 epocas, patience 10 | Candidato TinyML condicional; verificar 3 salidas y semantica en TFLite/TFLM |
| `conv1d` | secuencia `(5,12)` | Encoder `Conv1D(32,k=3,same,ReLU) -> Conv1D(16,k=3,same,ReLU) -> Dense(8,ReLU)`; decoder `Dense(16,ReLU) -> Conv1D(32,k=3,same,ReLU) -> Conv1D(12,k=3,same,lineal)` | MSE medio sobre `5x12`; Adam, batch 128, max 150 epocas, patience 15; conversion TFLM con lote fijo 1 | Candidato TinyML: <=32 KB, arena <=16 KB, latencia <=2 ms (propuesta) |
| `gru` | secuencia `(5,12)` | Encoder `GRU(32)` -> `RepeatVector(5)` -> decoder `GRU(32, return_sequences=True)` -> `Dense(12,lineal)` | MSE sobre `5x12`; Adam, batch 128, max 150 epocas, patience 15 | Referencia PC; solo desplegable si conversion INT8 y ops TFLM lo permiten |

**Controles obligatorios (cuando se entrene).** `AE12` actual congelado, `AE11` congelado, `max|z|` sobre 12 features; para los secuenciales, control de AE denso sobre las 60 celdas aplanadas y `max|z|` sobre las 60 celdas. Si Conv1D/GRU no supera al AE denso aplanado, la mejora no se atribuye al modelado temporal.

**Criterios de evaluacion futura (aplicables antes de capturar).** Sobre `val4_near`, `val4_shift` y `attack_val4` nuevos, a 1 FA/h con tau congelado: (a) control de FA/h: media de 3 semillas <=1.00 FA/h en bloques benignos y en ventanas benignas del bloque de ataque; (b) superioridad: >= +5 pp de recall global frente a `max|z|`, con IC95 pareado por cliente (2000 remuestreos) que excluya 0 en sentido favorable y resultado consistente en la media de semillas (no solo la mejor); (c) reportar recall global, `L2`, `L1_sub` y multiplicidad de contrastes primarios. Si ningun candidato cumple, se cierra la linea como resultado negativo sin abrir mas arquitecturas. No se afirma superioridad con el spike ni con el entrenamiento por si solo.

**Spike de conversion TFLM (ejecutado antes de entrenar).** Script `src/fase1_v3_tflm_spike.py`, constructores `src/fase1_v3_models.py`, pruebas `tests/test_fase1_v3_tflm_spike.py`. Entorno TensorFlow 2.22.1 / Keras 3.16.0; modelos **sin entrenar**; 512 vectores representativos benignos de `train` (lote fijo 1 solo para Conv1D en la conversion). El resultado mide conversion, ops disponibles en `firmware/managed_components/espressif__esp-tflite-micro/tensorflow/lite/micro/kernels/micro_ops.h` y tamano estructural; **no mide accuracy, recall, FA/h, arena ni latencia**.

| Modelo | FP32 OK / bytes | INT8 OK / bytes | Ops TFLite (sin delegado) | Ops faltantes en TFLM | Deployable TFLM (spike) |
|---|---:|---:|---|---|---|
| `ae12_control` (control de conversion del AE actual) | si / 10552 | si / 6192 | `FULLY_CONNECTED` | ninguno | si |
| `dae` | si / 10556 | si / 6192 | `FULLY_CONNECTED` | ninguno | si |
| `vae` | si / 11520 | si / 6904 | `FULLY_CONNECTED` (3 salidas: 12, 8, 8) | ninguno | si (condicional a verificar orden/semantica de salidas) |
| `conv1d` | si / 26844 | si / 13128 | `CONV_2D`, `FULLY_CONNECTED`, `RESHAPE` | ninguno | si (con lote fijo 1 en conversion) |
| `gru` | no | no | no convertido | no aplica | **no; queda PC-only** |

- **Hallazgo principal:** `dae`, `vae` y `conv1d` convierten a TFLite INT8 con entradas/salidas `int8` y todas sus ops estan presentes en el TFLM del firmware; `gru` falla la conversion (TensorFlow 2.22.1: error `TensorListReserve`/`TensorArray` en Keras GRU) y no cumple el requisito para TinyML. `conv1d` solo converge a ops soportadas si se convierte con lote fijo 1; el modelo de entrenamiento conserva lote dinamico y la inferencia debera copiar pesos a la variante estatica y verificar paridad numerica.
- **Riesgos/acciones antes de entrenar:** (1) `vae` tiene tres salidas TFLite en orden `[8,12,8]` con nombres no semanticos; antes de desplegar hay que fijar el orden `mu/recon/logvar` con un vector dorado y decidir si se despliega el score ELBO o solo reconstruccion; (2) los tamanos del spike son estructurales de modelos sin entrenar (el AE actual entrenado pesa 9056 B en firmware), no sustituyen la medicion final; (3) falta construir el modelo de control denso sobre 60 celdas y verificar el resto de controles; (4) arena/latencia en ESP32-S3 no se han medido para los candidatos.
- **Evidencia:** `out/fase1_v3_tflm_spike/spike_summary.json`, `out/fase1_v3_tflm_spike/models/*_int8.tflite`, `out/fase1_v3_tflm_spike_run.log`, `src/fase1_v3_models.py`, `src/fase1_v3_tflm_spike.py`, `tests/test_fase1_v3_tflm_spike.py`. **Estado: solo preregistro y spike; no se ha entrenado ningun candidato; no hay resultado de deteccion; Puertas 1 y 2 activas; `final_test` intacto.**


### Enmienda 21 - 2026-12-31: entrenamiento v3 congelado y captura/evaluacion confirmatoria val4 (preregistro)

**Motivo y alcance.** La Enmienda 20 dejo el diseno y el spike TFLM; aqui se ejecuta el entrenamiento de los cuatro candidatos (`dae`, `vae`, `conv1d`, `gru`) y sus controles con los datos benignos v2 exactamente como se congelaron, se calibra tau en el pool benigno fijo y se prepara una captura nueva para la evaluacion confirmatoria. No se reabre ninguna afirmacion del AE actual; Puertas 1 y 2 siguen activas; `MQTTset`, `final_test` y `attack_val3` quedan excluidos de entrenamiento, seleccion y evaluacion.

**Entrenamiento y calibracion (congelados antes de esta enmienda).** Script `src/fase1_v3_train.py`; datos `train` (3200 ventanas benignas, escalador ajustado solo con train) y `val` (256 ventanas benignas solo para early stopping); secuencia 5x12 por subventanas de 10 mensajes con paridad agregada 0.0 verificada contra `windows_stride50.csv`; semillas 42/43/44; Adam 1e-3; salida lineal; `ae12`/`ae11_nopayload` con el entrenamiento de Fase 1; `dae` con ruido gaussiano sigma=0.05 y MSE; `vae` con loss `MSE + 0.1*KL`, muestreo reparametrizado y score primario `-ELBO` (inferencia con `z=mu`) mas `vae_mse` de sensibilidad; `conv1d` y `gru` con MSE medio sobre 5x12; controles `ae_flat60` (AE denso sobre 60 celdas aplanadas), `max_abs_z_60`, `max_abs_z_12`. Salidas congeladas en `out/fase1_v3_train/`: `models/*.keras` (21), `scalers.json`, `training_summary.csv`, `training_history.csv`, `tau_thresholds_per_seed.csv`, `tau_thresholds_summary.csv`, `tau_primary_1fa_h.csv`, `v3_train_summary.json`. Tau calibrado por perfil (near/shift) sobre `cal_*+holdout_*+val2_*+val3_*` (near 10624 ventanas, 15.9871 h, 256 clientes; shift 10624, 22.9832 h, 256) con `threshold_cluster_bootstrap` (B=400, alpha=0.95, tie-aware), objetivo primario 1 FA/h y sensibilidad 0.1/0.5/2.0; el pool tiene >=10 h de exposicion por perfil (calibration_length_adequate=true).

**Captura nueva (preregistrada antes de ejecutar).** No se reutilizan bloques quemados. Con `src/fase1_v2_capture.py` (broker dedicado 1884, mismos clientes benignos v2 con suscripciones benignas cada 25 publishes, 64 clientes x 2450 publishes, semilla 20261230, 3200 ventanas stride50 por bloque, `capture_ok=true` exigido con recovery >=0.999 y recovery de SUBSCRIBE >=0.99, 0 errores de tap y paridad 0.0):
- `val4_near`: prefijo `xnNNN`, offsets de semilla +130, `--partition val4_near --seed 20261230 --out out/fase1_v2_capture`.
- `val4_shift`: prefijo `xsNNN`, offsets de semilla +140, `--partition val4_shift --seed 20261230 --out out/fase1_v2_capture`.
- `attack_val4`: bloque escalonado nuevo `--final-test --out out/fase1_v3_attack_val4 --seed 20270101` (64 x 2450: 32 benignos, 32 comprometidos tras 1200 publishes: 16 L2 + 16 L1_sub; suscripciones benignas cada 25). El seed 20270101 es nuevo y distinto de attack_val3 (20261231).

**Evaluacion (congelada; script `src/fase1_v3_eval.py`).** Lee modelos, escaladores y tau congelados de `out/fase1_v3_train/`; evalua `val4_near` con tau de perfil near, `val4_shift` con tau de perfil shift y ventanas benignas de `attack_val4` con tau near; `attack_val4` con tau near, sin recalibrar. Reporta por semilla y agregado: FA/h realizadas en val4 y en benignos de attack_val4, recall global/L2/L1_sub, contrastes pareados por cliente contra `max_abs_z_12` (candidatos y controles) y contra `max_abs_z_60` (controles secuenciales), bootstrap 2000. Criterios: (a) media de 3 semillas <=1.00 FA/h en val4_near, val4_shift y benignos de attack_val4 para cada metodo; (b) superioridad de candidato = +5 pp o mas de recall global frente a `max_abs_z_12` con IC95 pareado por cliente que excluya 0 y consistente en la media de semillas; (c) reportar multiplicidad de los 5 contrastes primarios; si ningun candidato cumple, cerrar la linea como resultado negativo sin abrir mas arquitecturas.

**Estado:** captura y evaluacion val4/attack_val4 pendientes de ejecutar; sin afirmacion de superioridad; `final_test` intacto.

### Enmienda 22 - 2026-12-31: resultados confirmatorios val4/attack_val4 con tau congelado

**Capturas completadas (todas `capture_ok=true`, 0 errores de tap, paridad 0.0):**
- `val4_near` (prefijo xn; 64x2450, seed 20261230): 156800/156800 publishes, 6208/6208 subscribes, 3200 ventanas benignas, 393.0 s, 4.9820 h; `out/fase1_v2_capture/val4_near/*`.
- `val4_shift` (prefijo xs; 64x2450, seed 20261230): 156800/156800 publishes, 6208/6208 subscribes, 3200 ventanas benignas, 637.2 s, 6.8601 h; `out/fase1_v2_capture/val4_shift/*`.
- `attack_val4` (`--final-test`, seed 20270101): 156800/156800 publishes, 6208/6208 subscribes, 3200 ventanas = 2368 benignas (3.5663 h) + 416 L2 + 416 L1_sub (832 ataque), 391.4 s; 64 clientes `ftNNN` sin solapamiento con `train`; `out/fase1_v3_attack_val4/final_test/*`.

**Evaluacion (1 FA/h, tau congelado de `out/fase1_v3_train/`, sin recalibrar; `out/fase1_v3_eval/*`):**

| Metodo | FA/h val4_near | FA/h val4_shift | FA/h benigno ataque | Recall global | L2 | L1_sub | Delta global vs `max_abs_z_12` (IC95 pareado cliente, 2000) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ae12` | 1.271 | 0.000 | 0.935 | 13.54 % | 3.29 % | 23.80 % | - |
| `ae11_nopayload` | 0.134 | 0.000 | 2.430 | 18.31 % | 5.13 % | 31.49 % | - |
| `max_abs_z_12` | 0.401 | 0.000 | 0.841 | 37.14 % | 1.68 % | 72.60 % | - |
| `ae_flat60` | 0.335 | 0.000 | 1.028 | 4.21 % | 1.68 % | 6.73 % | - |
| `max_abs_z_60` | 0.401 | 0.097 | 0.280 | 7.93 % | 0.72 % | 15.14 % | - |
| `dae` | 0.535 | 0.000 | 0.093 | 12.70 % | 2.96 % | 22.44 % | -24.44 pp (-34.06 a -15.14) |
| `vae_elbo` | 0.067 | 0.000 | 0.654 | 45.51 % | 3.21 % | 87.82 % | **+8.37 pp (+4.33 a +12.70)** |
| `vae_mse` | 0.201 | 0.000 | 0.748 | 38.38 % | 1.68 % | 75.08 % | +1.24 pp (-1.44 a +4.09) |
| `conv1d` | 0.134 | 0.000 | 0.280 | 20.51 % | 4.33 % | 36.70 % | -16.63 pp (-23.72 a -9.69) |
| `gru` | 0.602 | 0.000 | 5.142 | 30.37 % | 8.33 % | 52.40 % | -6.77 pp (-13.26 a -1.04) |

**Criterios de la Enmienda 20/21:**
- **Control de FA/h por metodo:** `vae_elbo` cumple en los tres bloques (0.067 / 0.000 / 0.654 FA/h <= 1.00). No cumplen `ae12` (val4_near 1.271), `ae11_nopayload` (attack 2.430), `ae_flat60` (attack 1.028) ni `gru` (attack 5.142); `dae`, `vae_mse`, `conv1d` y los dos `max|z|` cumplen FA.
- **Superioridad global vs `max_abs_z_12`:** solo `vae_elbo` cumple: +8.37 pp (IC95 +4.33 a +12.70), consistente en las 3 semillas (+4.81, +10.70, +9.62 pp; IC95 por semilla no cruza 0). Analisis secundario de multiplicidad (Bonferroni 0.05/5, IC99): +8.37 pp (IC99 +3.45 a +14.42), sigue excluyendo 0. `dae`, `conv1d` y `gru` quedan por debajo de `max|z|`; `vae_mse` empata (+1.24 pp, IC95 cruza 0).
- **Desglose honesto de `vae_elbo`:** la ganancia se concentra en `L1_sub` (87.82 % vs 72.60 % de `max|z|`, +15.22 pp, IC95 +8.81 a +21.80); en `L2` la diferencia es +1.52 pp (IC95 -0.96 a +4.57), no significativa y con recall absoluto bajo (3.21 %). No hay evidencia de mejora en `compromise_L2`.
- **Lectura:** en el banco controlado nuevo, con tau congelado y capturas no usadas en entrenamiento/calibracion, `vae_elbo` supera a `max_abs_z_12` en recall global (+8.37 pp, IC95 y IC99 positivos) y cumple el presupuesto de FA/h. Esto es un resultado confirmatorio favorable para el candidato VAE en este banco; **no** se extiende a MQTT real (sin validacion externa), **no** afirma superioridad de todos los AE (AE12/AE11 actuales no cumplen), y **no** esta desplegado en TinyML: falta conversion INT8 con orden/semantica de salidas verificado, vector dorado, paridad FP32/INT8/TFLM, arena y latencia en ESP32-S3. `val4_*` y `attack_val4` quedan quemados; no se reajustan. Evidencia: `out/fase1_v3_eval/*`, `out/fase1_v3_attack_val4/final_test/summary.json`, `out/fase1_v2_capture/val4_{near,shift}/*`, `src/fase1_v3_eval.py`.

### Enmienda 23 - 2026-12-31: diagnostico de vae_elbo y atajo de soporte en L2 (desarrollo)

**Alcance.** Diagnostico exploratorio sobre `attack_val4` (ya quemado como confirmatorio) y los pools benignos; no entrena ni recalibra. Script `src/fase1_v3_diagnose.py`; salidas `out/fase1_v3_diagnose/*`.

**Descomposicion del score (AUC media 3 semillas, ELBO vs benigno).** `vae_elbo` tiene AUC 0.986 en `L1_sub` y 0.872 en `L2`; MSE aporta 0.986/0.827 y KL 0.939/0.776. En `L2` los mayores errores de reconstruccion estan en `distinct_topics` (MSE medio 2.35), `payload_len_mean` (1.22), `qos_mean` (1.20) y `topic_entropy` (0.70). Algunas dimensiones latentes quedan casi inactivas (KL medio <0.03 en varias semillas), sin colapso total.

**Sonda de scores derivados sin reentrenar (`src/fase1_v3_score_probe.py`, `out/fase1_v3_score_probe/*`, calibrada en pools benignos fijos, 1 FA/h).** En `attack_val4` quemado: `vae_elbo` beta 0.1 = 45.51 % global (L2 3.21 %, L1_sub 87.82 %, FA/h ataque 0.654); beta 0.3 = **48.84 % global (L2 5.29 %, L1_sub 92.39 %, FA/h ataque 0.935)**, `val4_near` 0.067 FA/h y `val4_shift` 0.0; beta 0.4 = 46.15 %; beta >=0.5 cae; `elbo_b01`/`mse` 38-39 %; `kl` sola 28.93 %; scores `max_feat`/`top3`/`feat_norm` no superan al ELBO con beta 0.3 (L2 1.5-2.7 %). El mejor score es `MSE + 0.3*KL`, solo como desarrollo.

**Atajo de soporte en L2 (hallazgo que invalida L2 como ataque sutil en near).** En el perfil benigno `near`, `distinct_topics` maximo es 3 (todos los bloques near: 0 ventanas con >=4 topics); en `shift` el maximo es 5 (64.1-73.4 % con >=4). En `attack_val4` (perfil near), las ventanas ataque de `compromise_L2` tienen `distinct_topics` >=4 en 98.80 % y las de `L1_sub` en 97.84 %. Una regla trivial `distinct_topics >= 4` da **0 falsas alarmas en 2368 ventanas benignas de attack_val4** y recall L2 98.80 % / L1_sub 97.84 %; en `shift` esa misma regla no es valida (hasta 5 topics benignos). Por tanto, el bajo recall L2 de `vae_elbo` (3.21-5.29 %) no es una comparacion limpia contra un ataque mimetizado: L2 tal como se genero sale del soporte benigno near. No se reajustan `val4_*`/`attack_val4`; cualquier captura futura debe definir L2 dentro del soporte (p. ej. 3 topics) o validar en shift, sin cambiar ataques para favorecer al AE. **Puertas 1 y 2 activas.**

### Enmienda 24 - 2026-12-31: variantes VAE v3.1 entrenadas y candidato congelado (desarrollo)

**Hipotesis y diseno.** Derivadas de Enmienda 23 se entrenaron 5 variantes VAE con el mismo train/val benigno y escalador: `vae_b03_l8`, `vae_b05_l8`, `vae_b03_l4`, `vae_b03_l16`, `vae_b01_l16` (3 semillas; 15 modelos; `src/fase1_v31_train.py`; `out/fase1_v31_train/*`). El loss es `MSE + beta*KL`, early stopping en val benigno, y tau calibrado con el pool benigno fijo.

**Resultado de desarrollo en `attack_val4` quemado (media 3 semillas).** `vae_b03_l4` 47.92 % global (L2 4.25 %, L1_sub 91.59 %, FA/h ataque 1.028 >1), `vae_b01_l16` 42.19 % (1.309 FA/h), `vae_b03_l8` 38.06 % (0.841), `vae_b05_l8` 33.61 % (0.467), `vae_b03_l16` 33.21 % (0.467). Ninguna variante reentrenada supera en global al VAE v3 original con score beta 0.3 (48.84 %, 0.935 FA/h), que fue el mejor candidato de la sonda. Se congela como candidato **`vae_elbo_b03`**: modelo `out/fase1_v3_train/models/vae_seed{42,43,44}.keras` (beta entrenado 0.1, latente 8), score `MSE + 0.3*KL` con z=mu; umbrales `out/fase1_v31_freeze/tau_selected_per_seed.csv` (near 1.8584/2.1257/1.8605; shift 1286.24/688.12/733.00). **Este candidato no es confirmatorio:** se eligio mirando `attack_val4` quemado; exige captura nueva y preregistro antes de cualquier afirmacion. Puertas 1 y 2 activas.

### Enmienda 25 - 2026-12-31: auditoria de factibilidad externa MQTTEEB-D

**Descarga y licencia.** MQTTEEB-D del International University of Rabat (Mendeley Data `10.17632/jfttfjn6tr.1`, CC BY 4.0): `data/raw/mqtteeb_d/MQTTEEB-D_cleaned_data.csv`, 222,813 filas y 13 columnas; etiquetas: malformed 105,528; DoS 41,802; bruteforce 27,377; slowite 20,090; legitimate 17,557; flood 10,213. `tcp_time_delta` iguala al timestamp absoluto (fraccion ~1.0), artefacto ya conocido de este dataset.

**Contrato de features.** De las 12 features de MQTT-STF solo `qos_mean` esta presente; `inter_arrival_mean_ms` y `inter_arrival_std_ms` son derivables de timestamps; faltan 9: `publish_rate` (sin client_id ni tipo PUBLISH fiable), `subscribe_rate` (sin SUBSCRIBE/topics), `topic_len_mean`, `topic_depth_mean`, `distinct_topics`, `topic_entropy` (no hay columna topic), `retain_ratio`, `payload_len_mean` y `payload_len_std` (`tcp_len` incluye cabeceras; `mqtt_msg` es entero sin longitud de payload). **Zero-shot y recalibracion de tau no son validos** con features imputadas; se documenta como limite de validez externa. Evidencia: `src/fase1_v3_external_audit.py`, `out/fase1_v3_external_audit/mqtteeb_d_audit.json`, `feature_map.csv`. Se requiere captura externa con tap MQTT y contrato de 12 features, o un adaptador nuevo con reentrenamiento y preregistro (no equivaldria al mismo modelo).

### Enmienda 26 - 2026-12-31: captura confirmatoria v3.1 con L2 dentro de soporte (preregistro)

**Motivo.** El candidato `vae_elbo_b03` (Enmienda 24) fue elegido mirando `attack_val4` quemado y L2 tenia un atajo de soporte (`distinct_topics >= 4` en near, Enmienda 23). Esta enmienda preregistra una captura nueva para evaluarlo sin reutilizar bloques quemados. **No se afirma superioridad hasta ejecutar y evaluar; Puertas 1 y 2 activas; `final_test` intacto.**

**Candidato congelado (sin reentrenar).** Modelo `out/fase1_v3_train/models/vae_seed{42,43,44}.keras` (VAE v3, beta entrenado 0.1, latente 8); score `MSE + 0.3*KL` con `z=mu`; tau congelado en `out/fase1_v31_freeze/tau_selected_per_seed.csv` (near 1.8584/2.1257/1.8605; shift 1286.24/688.12/733.00; 1 FA/h). Controles: `vae_elbo_b01` (mismo modelo, score `MSE + 0.1*KL`, tau congelado de `out/fase1_v3_train/tau_thresholds_per_seed.csv`) y `max_abs_z_12` (tau congelado del mismo archivo); sin recalibrar con los bloques nuevos.

**Capturas nuevas (con `src/fase1_v2_capture.py`/`src/fase1_real_capture.py`, broker dedicado 1884, 64 clientes x 2450 publishes, semilla 20261230, 3200 ventanas stride50; integridad: publishes >=0.999, subscribes >=0.99, 0 errores de tap, 0 desalineaciones, paridad 0.0).**
- `val5_near`: prefijo `gnNNN`, offsets de semilla +150, `--partition val5_near`.
- `val5_shift`: prefijo `gsNNN`, offsets de semilla +160, `--partition val5_shift`.
- `attack_val5`: `--final-test --out out/fase1_v3_attack_val5 --seed 20270102 --final-prefix ga --l2-topics 3` (64x2450: 32 benignos `ga000..ga031`; 16 `compromise_L2` `ga032..ga047` que tras 1200 publishes rotan a **3 topics** `lab/gaNNN/c0..c2` para permanecer dentro del soporte benigno near max 3; 16 `compromise_L1_sub` `ga048..ga063` con suscripcion no autorizada a `lab/ga000/t0`; suscripciones benignas cada 25). El L2 de 4 topics de `attack_val4` queda como antecedente de desarrollo, no se repite.

**Evaluacion congelada (`src/fase1_v31_eval.py`).** Lee `val5_near` con tau near, `val5_shift` con tau shift y `attack_val5` con tau near; reporta por semilla y agregado FA/h realizadas, recall global/L2/L1_sub, bootstrap pareado por cliente 2000 contra `max_abs_z_12`. Criterios: (a) FA/h <=1.00 en los tres bloques para `vae_elbo_b03`; (b) superioridad >= +5 pp de recall global frente a `max_abs_z_12` con IC95 pareado >0 y consistente en la media de 3 semillas; (c) reportar L2 y L1_sub. Si no cumple, cerrar la linea como resultado negativo sin abrir mas arquitecturas. `val5_*`/`attack_val5` quedan quemados; sin reajuste posterior. Evidencia esperada: `out/fase1_v2_capture/val5_*/*`, `out/fase1_v3_attack_val5/final_test/*`, `out/fase1_v31_eval/*`.

### Enmienda 27 - 2026-12-31: resultados confirmatorios v3.1 en val5/attack_val5

**Capturas completadas (todas `capture_ok=true`, 0 errores, paridad 0.0).** `val5_near` (gn, seed 20261230): 156800/156800 publishes, 6208/6208 subscribes, 3200 ventanas, 390.2 s; `val5_shift` (gs, seed 20261230): 156800/156800, 6208/6208, 3200 ventanas; `attack_val5` (ga, seed 20270102, `--l2-topics 3`): 156800/156800, 6208/6208, 3200 ventanas = 2368 benignas + 416 L2 + 416 L1_sub. El L2 nuevo usa 3 topics (dentro del soporte benigno near, max 3); el atajo `distinct_topics>=4` de `attack_val4` no aplica.

**Resultado a tau congelado (1 FA/h, medias 3 semillas; `src/fase1_v31_eval.py`, `out/fase1_v31_eval/*`).**

| Metodo | FA/h val5_near | FA/h val5_shift | FA/h benigno ataque | Recall global | L2 | L1_sub |
|---|---:|---:|---:|---:|---:|---:|
| `vae_elbo_b03` | 0.402 | 0.000 | 0.088 | **47.60 %** | 1.12 % | 94.07 % |
| `vae_elbo_b01` (control) | 1.072 | 0.000 | 0.088 | 45.51 % | 0.96 % | 90.06 % |
| `max_abs_z_12` | 0.402 | 0.000 | 0.000 | 33.77 % | 2.16 % | 65.38 % |

**Criterios de Enmienda 26:** `vae_elbo_b03` cumple FA/h <=1.00 en los tres bloques. Superioridad global vs `max_abs_z_12`: **+13.82 pp (IC95 pareado por cliente +7.57 a +20.35)**, consistente en las 3 semillas (+14.90, +13.22, +13.34 pp; IC95 por semilla >0). `vae_elbo_b01` no cumple FA/h (val5_near 1.072). En `L1_sub` hay mejora +28.69 pp (IC95 +21.15 a +36.22); **en L2 no hay mejora**: -1.04 pp (IC95 -1.84 a -0.32) con recall absoluto ~1 %, es decir, el VAE con 3 topics no detecta el L2 dentro de soporte. Lectura: resultado confirmatorio favorable para `vae_elbo_b03` en el banco controlado, concentrado en `L1_sub`; **no** hay evidencia de mejora en L2, no se generaliza a MQTT real y no hay validacion externa. `val5_*`/`attack_val5` quemados; sin reajuste; Puertas 1 y 2 activas; `final_test` intacto.

### Enmienda 28 - 2026-12-31: conversion INT8 del VAE v3.1 y paridad FP32/INT8

`src/fase1_v31_int8.py`: convertido `out/fase1_v3_train/models/vae_seed42.keras` (score `MSE + 0.3*KL` con z=mu) a INT8 con 512 vectores representativos benignos de `train` v2. Modelo `models/VAE_v3_int8.tflite`: **9,944 B**, 3 salidas INT8 (mu 8, recon 12, logvar 8), ops `FULLY_CONNECTED`; orden/semantica verificado contra Keras (mu index 18, recon index 21, logvar index 17). Paridad de un vector dorado: score FP32 1.166124 vs INT8 1.169139 (diff 0.003015); vector y cuantizaciones en `out/fase1_v31_int8/v31_int8_parity.json`. **En placa ESP32-S3 (COM3, flashed 2026-12-31):** `TFLM VAE listo: arena_usada=2484 B de 8192 B (salidas mu=0 recon=1 logvar=2)` y `M4 golden rc=0 score=1.16913939 (TFLite host~1.16913938)`, es decir paridad numerica de placa con host; evidencia `out/fase1_v31_board_boot.log`, imagen `firmware/build/esp32s3_node.bin` 0xfbbe0 B. **Pendiente:** medir latencia `infer_us` con trafico real y calibrar `tau` en placa (por ahora se uso tau near seed42 1.85836988 de host); no es aun calibracion de despliegue cerrada.

### Enmienda 29 - 2026-12-31: cierre de L2 como resultado negativo y auditoria de novedad de topics

**Pregunta y alcance.** Tras Enmienda 27, `vae_elbo_b03` obtiene 47.60 % global pero L2 1.12 % (-1.04 pp vs `max_abs_z_12`, IC95 -1.84 a -0.32). Se ejecuta la opcion A (medir `pi3`, localizar detecciones L2 y medir `lambda` benigno) y, con el resultado, la opcion B (cerrar L2 negativo y pasar a placa/validez externa). Script `src/fase1_v3_l2_audit.py`; salidas `out/fase1_v3_l2_audit/*`. Exploratorio: no reentrena, no recalibra; `val5_*`/`attack_val5` siguen quemados.

**`pi3` en pools benignos (ventanas con `distinct_topics >= 3`).** `cal_near`: 26.56 % (1024 ventanas; max 3; `pi3` con entropia>=1.5 24.90 %). `val5_near`: 32.81 % (3200; max 3; 30.59 %). `cal_shift`: 100 % (max 5; 71.88 % con >=4). `val5_shift`: 100 % (max 5; 70.31 % con >=4). Benignos de `attack_val5`: 21.88 % (1600 ventanas; max 3). Con FPR por ventana `alpha ~ 0.15 %` a 1 FA/h y ~630-660 ventanas/h, el techo teorico `alpha/pi3` es ~0.46-0.56 % en near y ~0.15 % en shift. El L2 observado (~1.12 %, ~4.7 de 416 ventanas) esta en ese orden y no puede explicarse por una arquitectura mejor.

**Localizacion de detecciones L2 (`attack_val5`, 416 ventanas L2).** `vae_elbo_b03`: 7/3/4 ventanas detectadas en semillas 42/43/44 (1.68/0.72/0.96 %); 13 de 14 detecciones tienen `distinct_topics >= 4` (transicion, fuera del soporte benigno near max 3) y solo 1 tiene `distinct_topics == 3`; las 14 caen en los primeros 10 publishes de ataque de su cliente. `max_abs_z_12`: 9/9/9 detecciones, todas con `distinct_topics >= 4` (2.16 %). Es decir, las detecciones L2 son casi exclusivamente la transicion a 4+ topics, no el ataque sostenido con 3 topics.

**`lambda` benigno (publishes sobre topics nuevos tras las primeras 50 publicaciones por cliente).** 0.000 % en `cal_near` (0/1024 ventanas con topic nuevo), `cal_shift` (0/1024), `val5_near` (0/3136), `val5_shift` (0/3136) y benignos de `attack_val5` (0/1568); ningun cliente benigno cambia de conjunto de topics. En `attack_val5`, L2 tiene 52.08 % de publishes post-warmup sobre topics nuevos (16/784 ventanas con topic nuevo) y L1_sub 17.19 % (12/784). **Interpretacion:** `lambda=0` es una propiedad del generador benigno (conjunto fijo de topics por cliente), no una ley de MQTT real; un detector de novedad de topics separaria trivialmente el L2 de `attack_val5`, pero no seria defendible como detector general. Por eso **no se preregistra H-L2**: construir una hipotesis de novedad sobre este generador seria medir el generador, no el ataque.

**Veredicto.** L2 se cierra como **resultado negativo** para el contrato de 12 features por ventana: con 3 topics dentro del soporte benigno near, el VAE no lo detecta (1.12 %, inferior a `max_abs_z_12` 2.16 %), y el techo lo fija la fraccion benigna con 3 topics. Cualquier extension con estado por cliente/CUSUM o novedad de topics exige un modelo de trafico benigno con churn real, captura nueva y preregistro; no rescata al VAE actual. La afirmacion final queda: **VAE v3.1 INT8 en ESP32-S3, banco controlado, mejora recall global (+13.82 pp) y L1_sub (+28.69 pp) frente a `max|z|` a igual FA/h; L2 es inferior (-1.04 pp, IC95 -1.84 a -0.32) y no hay validacion externa.** Evidencia: `src/fase1_v3_l2_audit.py`, `tests/test_fase1_v3_l2_audit.py`, `out/fase1_v3_l2_audit/l2_audit_summary.json`, `l2_detections_by_seed.csv`, `l2_client_detections.csv`, `l2_detections_by_window.csv`; 143 tests OK.

**Cierre en placa (mismo dia).** `src/fase1_v31_board_calib.py` transmitio por UART0 las ventanas de los pools fijos de Enmienda 20 (`cal_near+holdout_near+val2_near+val3_near`, 10 624 ventanas, 15.987 h; `cal_shift+holdout_shift+val2_shift+val3_shift`, 10 624, 22.983 h) y capturo `infer_score_scaled` del modelo INT8 seed42 ya desplegado, con bootstrap por cluster B=400 y alpha=0.95. Umbrales de placa a 1 FA/h: `tau_near=1.88351548`, `tau_shift=723.717896` (host INT8: 1.88351532 y 723.717929). Se fijo `thr=1.88351548f` en `firmware/main/main.c` y se recompilo con `CONFIG_COMPILER_OPTIMIZATION_SIZE=y` (build de produccion; imagen 0xfbbe0 B, 2 % libre) y se flasheo por COM3. Holdout de despliegue nuevo `val6_near`/`val6_shift` (64 clientes x 2450 publishes, 3200 ventanas cada uno, recovery 1.0, paridad 0.0, 4.870 h y 6.223 h): a 1 FA/h, `val6_near` 3 FA = 0.616 FA/h y `val6_shift` 0 FA = 0.000 FA/h; el host INT8 con el mismo tau da los mismos conteos. Paridad placa-vs-host INT8 en 4 bloques: Pearson 0.99999, max abs diff 0.0149 (near) y 0.309 (shift); en una ventana real de `val6_near` (cliente `qn000`, replay de 50 eventos con sus timestamps) la placa dio `score=1.126710 anomaly=0` frente a host `1.1267100`. `infer_us` con trafico MQTT real (replay de 100 eventos benignos de `qn000` de `val6_near`): mediana 461 us (min 456, max 1084; 100 inferencias; todas `anomaly=0`, scores 0.716-1.113); la ventana de paridad dio 474 us. `val6_*` queda quemado como holdout de despliegue; tau no se reajusta. Evidencia: `out/fase1_v2_capture/val6_{near,shift}/summary.json`, `out/fase1_v31_board_calib/board_calib_summary.json`, `out/fase1_v31_board_traffic.log`, `out/fase1_v31_board_replay.log`, `out/fase1_v31_firmware_build.log`, `out/fase1_v31_flash.log`.

### Enmienda 30 - 2026-12-31: evaluacion de cierre de Puertas 1 y 2 con comparadores simples y no supervisados (preregistro)

**Motivo.** La Enmienda 27 comparo `vae_elbo_b03` solo contra `max_abs_z_12`. Las Puertas 1 y 2 exigen comparar contra reglas simples/features y contra no supervisados (PCA/Mahalanobis). Esta enmienda fija el conjunto de comparadores, los umbrales y la regla de decision **antes de mirar** `final_test`; no reentrena ni recalibra con `final_test`.

**Bloque de cierre.** `out/fase1_v2_final_test/final_test/windows_stride50.csv` (64 clientes, 3200 ventanas: 2368 benignas, 416 `compromise_L2`, 416 `compromise_L1_sub`), nunca usado para entrenar, elegir ni calibrar `vae_elbo_b03` ni sus umbrales. Se evalua una sola vez. El bloque es del generador v2: el L2 puede estar fuera del soporte benigno near (hasta 4 topics); el resultado L2 se reporta como descriptivo y no reabre la Enmienda 29. El alcance de cierre es global/L1_sub en banco controlado, sin validez externa.

**Candidato congelado.** `vae_elbo_b03` (modelos `out/fase1_v3_train/models/vae_seed{42,43,44}.keras`, score `MSE + 0.3*KL` con `z=mu`) y tau congelado `out/fase1_v31_freeze/tau_selected_per_seed.csv` (perfil near). No se reajusta.

**Comparadores (todos a igual FA/h <= 1.00 en benignos de `final_test`).**
1. `max_abs_z_12`: tau congelado de `out/fase1_v3_train/tau_thresholds_per_seed.csv` (control ya usado en Enmienda 26/27).
2. `pca_recon`: PCA ajustado solo con `train` benigno v2 estandarizado con el escalador `raw12`; `n_components=0.95`; score = error cuadratico medio de reconstruccion.
3. `mahalanobis_12`: distancia de Mahalanobis cuadrada con covarianza de `train` benigno estandarizado `raw12` y regularizacion `1e-3*I`.
4. Reglas simples sobre features crudas (score mayor = mas anomalo): `subscribe_rate`; `subscribe_presence` (`subscribe_rate>0`); `distinct_topics`; `topic_entropy`; `abs_z_payload_len_mean`; `abs_z_payload_len_std`.
   Los `abs_z` usan media/desvio de `train` benigno `raw12` y son de dos colas. `max_abs_z_12` cubre la regla de maximo sobre las 12 features.

**Calibracion de comparadores nuevos.** Solo pools benignos fijos de Enmienda 20 (`cal+holdout+val2+val3`, near/shift), `threshold_cluster_bootstrap` B=400, `alpha=0.95`, objetivo 1.00 FA/h. PCA/Mahalanobis/reglas se ajustan con `train` y se calibran una vez por perfil (semilla de bootstrap 0); su umbral se replica en las 3 semillas de evaluacion. `max_abs_z_12` y `vae_elbo_b03` conservan sus tau congelados por semilla.

**Metricas y decision (bootstrap pareado por cliente 2000, deteccion promediada en 3 semillas).**
- Control: `vae_elbo_b03` debe cumplir FA/h <= 1.00 en ventanas benignas de `final_test`.
- Puerta 1: se dispara si alguna regla simple/feature **iguala o supera** al AE: `recall_AE - recall_regla <= 0` o IC95 del delta incluye 0; en ese caso **no se afirma superioridad**.
- Puerta 2 (positiva): `vae_elbo_b03` debe superar a **todos** los comparadores (`max_abs_z_12`, `pca_recon`, `mahalanobis_12` y reglas simples) por >= +5 pp de recall global con IC95 pareado >0, y cumplir FA/h.
- Si no se cumple Puerta 2 positiva, se aplica la Puerta 2 tal como esta definida: AE funcional sin superioridad demostrada y el benchmark/estudio de validez queda como aporte principal. En ambos casos las puertas quedan cerradas y no se reajusta nada con `final_test`.
- Multiplicidad: se reporta IC95 por contraste y, como secundario, Bonferroni (IC99.4 para 8 comparadores). El L2 y L1_sub se reportan por separado; no se afirma detector general de anomalias MQTT.

**Salidas esperadas.** `out/fase1_v31_doors_eval/{thresholds.csv,attack_per_seed.csv,summary.csv,paired_delta.csv,doors_eval_summary.json}` y `src/fase1_v31_doors_eval.py`.

### Enmienda 31 - 2026-12-31: resultado de cierre de Puertas 1 y 2 en `final_test`

**Ejecucion.** `src/fase1_v31_doors_eval.py` sobre `out/fase1_v2_final_test/final_test/windows_stride50.csv` (3200 ventanas: 2368 benignas, 416 `compromise_L2`, 416 `compromise_L1_sub`; 3.7471 h benignas), una sola vez, con los umbrales de `out/fase1_v31_doors_eval/thresholds.csv`. El bloque `final_test` queda usado para cierre; no se reajusta nada.

| Metodo | FA/h benigno | Recall global | L2 | L1_sub |
|---|---:|---:|---:|---:|
| `vae_elbo_b03` (candidato) | 0.979 (semillas 1.067/0.534/1.334) | 47.40 % | 4.01 % | 90.79 % |
| `max_abs_z_12` | 0.267 | 34.38 % | 1.92 % | 66.83 % |
| `pca_recon` | 0.267 | 1.08 % | 0.96 % | 1.20 % |
| `mahalanobis_12` | 0.267 | **51.20 %** | 3.37 % | **99.04 %** |
| `distinct_topics` | 0.000 | **99.04 %** | 99.04 % | 99.04 % |
| `topic_entropy` | 0.000 | **97.12 %** | 97.12 % | 97.12 % |
| `subscribe_rate` | 2.669 | 21.88 % | 0.00 % | 43.75 % |
| `subscribe_presence` | 0.000 | 0.00 % | 0.00 % | 0.00 % |
| `abs_z_payload_len_mean` | 0.000 | 0.12 % | 0.24 % | 0.00 % |
| `abs_z_payload_len_std` | 0.267 | 0.00 % | 0.00 % | 0.00 % |

**Contrastes pareados por cliente (global, 3 semillas).** `vae_elbo_b03 - max_abs_z_12`: +13.02 pp (IC95 +6.85 a +19.95). `vae_elbo_b03 - mahalanobis_12`: **-3.81 pp (IC95 -7.05 a -0.44)**; Mahalanobis supera al VAE. `vae_elbo_b03 - distinct_topics`: **-51.64 pp (IC95 -67.43 a -36.30)**. `vae_elbo_b03 - topic_entropy`: **-49.72 pp (IC95 -65.51 a -34.45)**. `vae_elbo_b03 - pca_recon`: +46.31 pp (IC95 +30.65 a +61.82).

**Decision (Enmienda 30).** `door1_triggered=true`: la regla simple `distinct_topics` (y `topic_entropy`) iguala y supera al AE a 0 FA/h; `door2_positive_superiority=false`; `fa_control_ok=false` en el criterio estricto por semilla (media 0.979, pero semilla 44 = 1.334 FA/h). Veredicto: **`puertas_cerradas_negativo_sin_superioridad`**. Aun aceptando solo la media de FA/h, el resultado no cambia: Mahalanobis y las reglas simples superan al AE. La Puerta 1 queda disparada y la Puerta 2 se aplica como AE funcional sin superioridad demostrada; el benchmark y el estudio de validez pasan a ser el aporte principal.

**Alcance.** En `final_test` el 99.04 % de las ventanas L2 y L1_sub tiene `distinct_topics>=4` (L2 max 6), fuera del soporte benigno near (max 3). El L2 de `final_test` es por tanto descriptivo y no reabre la Enmienda 29; el cierre de puertas se apoya en el contraste global/L1_sub y en Mahalanobis/reglas simples. No hay validacion externa; `MQTTset` y `MQTTEEB-D` no son validos para extender la afirmacion.

**Afirmacion final revisada.** VAE v3.1 INT8 en ESP32-S3, banco controlado: supera a `max_abs_z_12` en recall global (+13.82 pp en `attack_val5`) y L1_sub, pero **no supera a `mahalanobis_12` ni a reglas simples de `distinct_topics`/`topic_entropy`** a igual FA/h; L2 es inferior (-1.04 pp en `attack_val5`) y no hay validacion externa. Puertas 1 y 2 cerradas en negativo: detector funcional sin superioridad demostrada.

**Evidencia.** `out/fase1_v31_doors_eval/{doors_eval_summary.json,summary.csv,attack_per_seed.csv,paired_delta.csv,thresholds.csv}`, `out/fase1_v31_doors_eval_run.log`, `src/fase1_v31_doors_eval.py`, `tests/test_fase1_v31_doors_eval.py`; 146 tests OK (`out/fase1_v31_doors_final_tests.log`).

### Enmienda 32 - 2026-12-31: cribado exploratorio de familias de modelos y features v2 (desarrollo)

**Motivo y alcance.** Tras el cierre negativo de Puertas 1 y 2 (Enmienda 31) se explora si el limite es el modelo o la representacion de 12 features. Todo es **exploratorio y no confirmatorio**: se usan bloques ya quemados (`attack_val4` como desarrollo supervisado, `attack_val5` como evaluacion, `train` benigno v2 para ajuste no supervisado). No se reentrena el VAE, no se recalibra ningun tau confirmatorio y no se reabre la afirmacion de superioridad. Script `src/fase1_v32_model_screen.py`; salidas `out/fase1_v32_model_screen/*`.

**Cribado de modelos (3 semillas 42/43/44, 12 features actuales, `attack_val5`).** Se comparan reglas, one-class (Mahalanobis, GMM3/GMM8, PCA3/PCA5, kNN20, OneClassSVM, IsolationForest, LOF), supervisados entrenados con `attack_val4` (LogReg, MLP32-16, RF, ExtraTrees, HGB) y CUSUM por cliente sobre el score Mahalanobis con `k=1.0`. Los umbrales `oracle_test_fpr` se eligen con los benignos de `attack_val5` (cota optimista de cribado, no desplegable); `mahalanobis_cusum_k1_trainmax` usa el maximo CUSUM del `train` benigno (`thr=62.2232`), que si es fuera de la muestra de evaluacion.

| Metodo (FPR objetivo) | FA en benignos | FA/h aprox. | Recall global | L2 | L1_sub |
|---|---:|---:|---:|---:|---:|
| `mahalanobis_cusum_k1` (0 FA, oraculo) | 0 | 0.00 | 62.98 % | 31.97 % | 93.99 % |
| `mahalanobis_cusum_k1` (0.5 %, 12 FA) | 12 | 3.18 | 66.83 % | 38.22 % | 95.43 % |
| `mahalanobis_cusum_k1_trainmax` (thr train) | 0 | 0.00 | 58.65 % | 24.76 % | 92.55 % |
| `hist_gradient_boosting` (0 FA) | 0 | 0.00 | 51.68 % | 3.61 % | 99.76 % |
| `extra_trees` (0 FA) | 0 | 0.00 | 51.64 % | 3.61 % | 99.68 % |
| `gmm8` (0 FA) | 0 | 0.00 | 51.56 % | 3.53 % | 99.60 % |
| `mahalanobis_12` (0 FA) | 0 | 0.00 | 51.44 % | 3.61 % | 99.28 % |
| `rule_distinct_topics` (0 FA) | 0 | 0.00 | 50.84 % | 3.12 % | 98.56 % |
| `max_abs_z_12` (0 FA) | 0 | 0.00 | 34.50 % | 2.16 % | 66.83 % |

`mahalanobis_cusum_k1_trainmax` da **0 FA en las 3200 ventanas de `val5_near`** y 0 FA en benignos de `attack_val5`; es el unico metodo que se separa claramente del grupo ~51-52 % y el unico que sube L2 de forma sustancial (24.8-32.0 %). Los supervisados y GMM8/Mahalanobis no superan a la regla simple en L2 (~3.5-4.6 %); `max_abs_z_12` queda por debajo. **Ningun resultado es confirmatorio:** el umbral `trainmax` no esta calibrado a 1 FA/h, el bloque de ataque esta quemado y CUSUM usa estado por cliente que hay que preregistrar con umbral calibrado en pools benignos fijos y captura nueva. El VAE queda como comparador historico; la linea candidata pasa a Mahalanobis/CUSUM + reglas, sin afirmar superioridad.

**Sonda de features v2 desde el tap (`src/fase1_v32_features_v2.py`, `out/fase1_v32_features_v2/*`).** Se derivan 9 features por ventana: `dominant_topic_share`, `topic_switch_rate`, `topic_run_mean`, `payload_std_within_topics`, `qos_std_within_topics`, `per_topic_rate_max`, `per_topic_rate_std`, `novel_topic_share` y `subscribe_novel_share`; la referencia de topics por cliente es la primera ventana (warmup). Paridad de las 12 features base 0.0. Resultados en `attack_val5` (0 FA / 0.5 %): `base12+static7` Mahalanobis 52.0/52.4 % global (L2 4.1/4.8 %), casi igual que `base12` 51.4/52.0 %; GMM8 empeora a 36.5/44.6 %; al anadir las 2 features de novedad (`base12+all9`) Mahalanobis y GMM8 suben a **100 %** global/L2/L1_sub; la regla `novel_topic_share` da 87.1 % global y 100 % L2, y `subscribe_novel_share` da 100 % con 0 FA. En `val5_near` `novel_topic_share` maximo es 0.0 (0/3200 ventanas). **Interpretacion:** la novedad de topics separa trivialmente porque el generador benigno tiene `lambda=0` (conjunto fijo de topics) y los ataques usan topics nuevos; no es una capacidad defendible. Las features por topico estaticas apenas mueven el resultado. Se necesita captura v4 con churn benigno real y ataques dentro de soporte antes de preregistrar H-L2 o cualquier feature v2; no se afirma nada con estos datos.

**Veredicto.** Cribado completado sin cambiar la afirmacion: el contrato de 12 features sigue siendo el cuello de botella para L2; CUSUM por cliente es la unica senal prometedora y requiere preregistro y captura nueva; el VAE no se resucita. `attack_val4`/`attack_val5`/`val5_*` siguen quemados. Evidencia: `src/fase1_v32_model_screen.py`, `src/fase1_v32_features_v2.py`, `tests/test_fase1_v32_model_screen.py`, `tests/test_fase1_v32_features_v2.py`, `out/fase1_v32_model_screen/*`, `out/fase1_v32_features_v2/*`; 154 tests OK (`out/fase1_v32_final_tests.log`).

### Enmienda 33 - 2026-12-31: hibrido CUSUM Mahalanobis por cliente + regla ACL (preregistro Fase 2)

**Preregistro.** Se congela el primer candidato hibrido antes de capturar datos nuevos: (1) las 12 features actuales, sin features v2; (2) Mahalanobis regularizado ajustado solo con `train` benigno v2, estandarizacion ajustada solo en train; (3) CUSUM unilateral por cliente `S_t = max(0, S_{t-1} + z_t - k)` con `k=1.0`, `z` estandarizado con mediana/IQR robustos del score Mahalanobis de train y reinicio por cliente; (4) umbral calibrado solo en pools benignos fijos `cal+holdout+val2+val3` por perfil near/shift, cluster bootstrap de clientes B=400 alpha=0.95, objetivo primario 1 FA/h y sensibilidades 0.1/0.5/2 FA/h; (5) regla determinista observable en tap: SUBSCRIBE a topic fuera del prefijo ACL `lab/<client_id>/#`; (6) salida hibrida OR(regla, CUSUM), reportando regla, CUSUM e hibrido por separado; (7) evaluacion sobre `attack_val5` solo como exploratoria porque ya esta quemado; la captura nueva se pospone hasta congelar el umbral.

**Implementacion.** `src/fase1_v33_hybrid_cusum.py`; `tests/test_fase1_v33_hybrid_cusum.py`; salidas `out/fase1_v33_hybrid_cusum/{thresholds.csv,hybrid_cusum_summary.json}`, `out/fase1_v33_hybrid_cusum_run.log`. Umbral primario seed 42: near `206.8743`, shift `190111.7815` (near 15.987 h, shift 22.983 h; cal_fa 5 y 10 respectivamente, coherente con el bootstrap). El umbral near calibrado es muy superior al maximo benigno de `attack_val5` (~52.35), porque los pools fijos incluyen clientes/colas mas pesadas; el umbral oraculo de la Enmienda 32 no sobrevive a la calibracion preregistrada.

**Resultado exploratorio en `attack_val5` (perfil near, 2368 benignas / 416 L2 / 416 L1_sub; 3.773 h benignas).**

| Componente (umbral near 206.8743) | FA | Recall global | L2 | L1_sub |
|---|---:|---:|---:|---:|
| CUSUM Mahalanobis k=1 | 0 | 32.69 % | 0.00 % | 65.38 % |
| Regla ACL (SUBSCRIBE no autorizado) | 0 | 50.00 % | 0.00 % | 100.00 % |
| Hibrido OR | 0 | 50.00 % | 0.00 % | 100.00 % |

Con umbral shift el CUSUM da 0 % en los tres recalls y el hibrido queda igual a la regla (50.00 % global / 0 % L2 / 100 % L1_sub). **Lectura:** la regla ACL resuelve L1_sub sin falsas alarmas; el CUSUM calibrado con pools fijos no recupera L2 (0 %) y su senal a umbral oraculo era un artefacto de umbral optimista. El hibrido no supera el cuello de botella de L2 con el contrato actual. No se afirma superioridad; no se reajusta el umbral con `attack_val5`; la siguiente accion valida es captura nueva con benignos dificiles/churn y L2 dentro de soporte, o documentar limite de observabilidad si L2 sigue indistinguible.

**Veredicto.** Enmienda 33 implementada y calibrada; resultado exploratorio negativo para L2 y positivo solo para la regla ACL en L1_sub. `attack_val5`/`val5_*` siguen quemados. 160 tests OK (`out/fase1_v33_final_tests.log`). Evidencia: `src/fase1_v33_hybrid_cusum.py`, `tests/test_fase1_v33_hybrid_cusum.py`, `out/fase1_v33_hybrid_cusum/*`, `out/fase1_v33_hybrid_cusum_run.log`, `out/fase1_v33_final_tests.log`.

### Enmienda 34 - 2026-12-31: captura nueva con benignos dificiles/churn y L2 in-support

**Preregistro.** Se define antes de capturar y sin mirar resultados: (1) bloques `val7_near` (64 clientes benignos, 2450 publishes), `val7_shift` (64 benignos, 2450) y `attack_val6` (32 benignos, 16 L2, 16 L1_sub, 2450); (2) los benignos usan 3-4 topics (near) o 3-5 (shift), se suscriben a sus topics y rotan de conjunto de topics entre los publishes 900-1600 sin cambiar cardinalidad ni estadisticas; (3) el L2 rota a `c0..c{k-1}` con la MISMA cardinalidad y mismas `base_ms`, `jitter`, `pl_mean`, `pl_std`, `qos_p`, `retain_p`, `pause_every`, `pause_ms` del perfil pre, de modo que las 12 features agregadas queden dentro del soporte; (4) el L1_sub conserva rate alto, QoS/retain altos y SUBSCRIBE no autorizado `lab/av000/t0`; (5) `attack_val6` usa prefijo `av`, `val7_near` `yn`, `val7_shift` `ys`, semilla 20270103; (6) no se usa `attack_val4`, `attack_val5` ni `val5_*`; (7) los umbrales de cualquier comparador deben provenir de pools benignos fijos ya existentes o congelarse antes de evaluar; `attack_val6` es bloque nuevo y se congela antes de evaluar.

**Criterio de lectura.** El bloque nuevo sirve para separar tres cosas: (a) si la regla ACL sigue resolviendo L1_sub con 0 FA; (b) si CUSUM/Mahalanobis con umbral congelado de Enmienda 33 recupera L2 dentro de soporte; (c) si las reglas de topics (`distinct_topics`) caen al nivel del azar porque el churn benigno las neutraliza. Si L2 sigue en ~0 % a igual FA/h, se documenta limite de observabilidad del contrato de 12 features; no se reajusta el umbral con el bloque nuevo.

**Implementacion y ejecucion.** `src/fase1_v34_capture.py`, `tests/test_fase1_v34_capture.py`; salida `out/fase1_v34_capture/{val7_near,val7_shift,attack_val6}/`. Las tres capturas se ejecutaron completas: `val7_near` y `val7_shift` 156800/156800 publishes, 6208/6208 subscribes, 3200 ventanas benignas cada una (4.9935 h y 6.4352 h); `attack_val6` 156800/156800 publishes, 6208/6208 subscribes, 3200 ventanas = 2368 benignas (3.4626 h) + 416 `compromise_L2` + 416 `compromise_L1_sub`; recovery 1.0, 0 errores, 0 desalineaciones, paridad 0.0 en los tres bloques. Evaluacion congelada con `src/fase1_v34_eval.py` en `out/fase1_v34_eval/summary.json` usando umbrales de Enmienda 33 (near 206.8743, shift 190111.7815), sin recalibrar ni reajustar.

| Bloque / umbral | Metodo | FA/h | Recall global | L2 | L1_sub |
|---|---|---:|---:|---:|---:|
| `val7_near` (near) | CUSUM | 153.60 (767 FA) | - | - | - |
| `val7_near` (near) | Regla ACL | 0.00 | - | - | - |
| `val7_near` (near) | Hibrido OR | 153.60 | - | - | - |
| `val7_near` (near) | `distinct_topics >= 4` | 356.06 (1778 FA) | - | - | - |
| `val7_shift` (shift) | CUSUM / regla / hibrido | 0.00 | - | - | - |
| `val7_shift` (shift) | `distinct_topics >= 4` | 306.90 (1975 FA) | - | - | - |
| `attack_val6` (near) | CUSUM | 119.56 (414 FA) | 55.89 % | 37.50 % | 74.28 % |
| `attack_val6` (near) | Regla ACL | 0.00 | 50.00 % | 0.00 % | 100.00 % |
| `attack_val6` (near) | Hibrido OR | 119.56 | 68.75 % | 37.50 % | 100.00 % |
| `attack_val6` (near) | `distinct_topics >= 4` | 389.02 (1347 FA) | 81.97 % | 63.94 % | 100.00 % |
| `attack_val6` (shift) | CUSUM | 0.00 | 0.00 % | 0.00 % | 0.00 % |
| `attack_val6` (shift) | Regla ACL / hibrido | 0.00 | 50.00 % | 0.00 % | 100.00 % |

**Lectura.** Los benignos dificiles con 3-4 topics y churn rompen el umbral near congelado: CUSUM da 153.60 FA/h en `val7_near` (y 119.56 FA/h en `attack_val6` con umbral near), por lo que el criterio de 1 FA/h no se cumple y el L2 recuperado al 37.50 % no es admisible. Con umbral shift el CUSUM queda en 0 FA pero tambien 0 % recall. La regla ACL mantiene 0 FA y 100 % en L1_sub en `attack_val6`, pero 0 % en L2; el hibrido a igual FA/h no es viable. `distinct_topics >= 4` alcanza 63.94 % en L2 a costa de 389.02 FA/h (1347 FA benignas) y 356.06/306.90 FA/h en los bloques benignos: el churn neutraliza esa regla. Veredicto: **limite de observabilidad del contrato de 12 features para L2**; CUSUM/Mahalanobis con umbral congelado no sobrevive a benignos dificiles, la regla ACL solo cubre L1_sub, y no se reajusta el umbral ni se afirma superioridad. `val7_near`, `val7_shift` y `attack_val6` quedan quemados. Evidencia: `out/fase1_v34_capture/*/summary.json`, `out/fase1_v34_eval/summary.json`, `out/fase1_v34_*_run.log`; 168 tests OK (`out/fase1_v34_final_tests.log`).

### Enmienda 35 - 2026-12-31: E0 auditoria full-tap de L2 y E1 escalera de variantes con benignos emparejados (desarrollo)

**Motivo y alcance.** Tras el limite de observabilidad de Enmienda 34 se rechaza cerrar la linea L2 sin antes auditar el tap crudo. Todo es **exploratorio y no confirmatorio** sobre `attack_val6` (ya quemado). No se ajustan umbrales, no se reabre la afirmacion de superioridad y no se lanza captura nueva. Scripts `src/fase1_v35_tap_audit.py` y `src/fase1_v35_ladder.py`; tests `tests/test_fase1_v35_tap_audit.py` y `tests/test_fase1_v35_ladder.py`; salidas `out/fase1_v35_tap_audit/*` y `out/fase1_v35_ladder_catalog.json`.

**E0 - auditoria full-tap.** Se reconstruyen las ventanas no solapadas desde `out/fase1_v34_capture/attack_val6/tap_events.jsonl` y se verifica paridad de las 12 features base (max_diff 0.0; 3200 ventanas). Se calculan 31 features extendidas sobre topics canonizados por ventana (`T0, T1, ...` en orden de primera aparicion), de modo que cualquier nombre de topic (incluido el sufijo t/c/d) queda eliminado y la transformacion conserva cardinalidad, frecuencias, transiciones y acoplamientos. Las features extendidas cubren estructura de temas (shares, gini, entropia normalizada, transiciones, rachas, entropia de transiciones, cambio por mitades, JS, max split L1), acoplamiento topic-payload/QoS/retain (eta^2, span de medias por topic, std intra-topic) y tiempo/carga (CV, p95/p50, MAD/mediana, autocorrelacion lag-1, ratio de tasa por mitades, corr(payload, intervalo), tasas de transicion QoS/retain). Se anaden 3 features de artefacto (`artifact_topic_suffix_c_share`, `artifact_topic_suffix_d_share`, `artifact_window_index`) solo como control metodologico. AUC con bootstrap por cliente B=200 (remuestrea clientes, no ventanas), 5-fold GroupKFold por cliente para HGB.

**Resultado E0 (L2 vs benigno puro; n=416 L2, n=1600 benignas).**
- Artefacto: `artifact_topic_suffix_c_share` AUC 1.000; `artifact_window_index` AUC 0.740; `artifact_topic_suffix_d_share` 0.253. HGB con las 3 features de artefacto AUC out-of-fold 1.000: **L2-0 es trivialmente separable solo por nombre de sufijo e indice temporal**, lo que invalida cualquier claim basado en ello.
- Features extendidas: max AUC L2 univariada `qos_transition_rate` 0.571 (IC95 0.416-0.739), `qos_topic_mean_span` 0.550, `inter_arrival_autocorr1` 0.538 (IC95 0.513-0.569; **unico IC95 que excluye 0.5**), `topic_gini` 0.537, `rate_half_ratio_log` 0.536. El resto cae en 0.51-0.54; `payload_topic_eta2` 0.512. En foco post-cambio (1158 ventanas: 400 L2, 758 benignas) el orden es similar: `qos_transition_rate` 0.567, `qos_topic_mean_span` 0.550, `inter_arrival_autocorr1` 0.542.
- Base 12 y baselines: `qos_mean` 0.578, `mahalanobis_12` 0.533 (IC95 0.402-0.669), `distinct_topics` 0.523, `topic_entropy` 0.508, `cusum_12` 0.618 (IC95 0.493-0.731). L1_sub sigue muy separable (subscribe_rate 0.872, retain_ratio 0.989, mahalanobis_12 0.980, qos_transition_rate 0.923).
- Multivariado HGB GroupKFold: base12 AUC OOF 0.575 (media folds 0.495, rango 0.110-0.751); extended31 OOF 0.497 (media folds 0.549); base+extended OOF 0.556 (media folds 0.546). La variabilidad entre folds es grande, consistente con 16 clientes L2 y 32 benignos.
- **Lectura:** sin atajos de nombre/indice, L2-0 contra benigno puro no tiene separabilidad univariada apreciable (AUC ~0.5-0.57) y el modelo multivariado no supera ~0.58 OOF. La unica senal extendida cuyo IC95 excluye 0.5 es `inter_arrival_autocorr1` (efecto pequeno, ~0.038 sobre azar). Esto no demuestra que L2 sea indetectable en general: demuestra que la variante L2-0 de Enmienda 34 es mimica exacta por diseno y que el banco actual no contiene senal explotable con esas 31 features.

**E1 - escalera de variantes L2 con benignos emparejados (generador listo, sin captura).** `src/fase1_v35_ladder.py` define el bloque `attack_val7` (64 clientes, prefijo `ax`, semilla 20270104): 5 variantes x 8 clientes de ataque + 5 x 4 benignos emparejados + 4 benignos base. Variantes: `L2-0` (mimica exacta, mismo instante que el benigno emparejado), `L2-seq` (mismos marginales pero secuencia posterior en bloques de 8, racha media ~8 vs i.i.d.), `L2-cond` (mismos marginales globales pero offsets de payload por topic con media 0 y std intra-topic reducida a 0.866 del total; probs de QoS/retain por topic centradas en la media global), `L2-drift` (desvio gradual de tasa +30 % y payload +6 B tras el cambio), `L2-takeover` (publicacion en namespace `lab/ax000/...` de otro cliente). Los benignos emparejados usan el mismo instante de cambio (1200 publishes) y la misma cardinalidad de topics que su variante, de modo que nombre e instante no separan. Pruebas unitarias: 13/13 OK (incluye invarianza a nombres, cardinalidades, rachas, offsets condicionales con media global preservada, drift y takeover). **No se ejecuta captura hasta preregistrar E2 y congelar el analisis.**

**Veredicto.** E0 ejecutado sobre datos quemados: L2-0 solo es separable por artefacto de nombre/indice (AUC 1.0), la senal real es pequena (max AUC extendida 0.571; solo `inter_arrival_autocorr1` con IC95 > 0.5) y HGB OOF ~0.50-0.58. E1 listo para capturar en E2 las variantes con senal observable (`L2-seq`, `L2-cond`, `L2-drift`, `L2-takeover`) con benignos emparejados. `attack_val6`/`val7_*` siguen quemados; sin nueva captura todavia. Evidencia: `out/fase1_v35_tap_audit/{summary.json,auc_features_all.csv,auc_features_post.csv,auc_baselines.csv,multivariate_auc.json,features_extended.csv}`, `out/fase1_v35_tap_audit_run.log`, `out/fase1_v35_ladder_catalog.json`, `out/fase1_v35_final_tests.log`; 181 tests OK.

### Enmienda 36 - 2026-12-31: E2 captura y evaluacion exploratoria de la escalera L2 con benignos emparejados

**Preregistro (antes de capturar y sin mirar resultados).** Se congela la ejecucion de E2 con el generador de Enmienda 35 (`src/fase1_v35_ladder.py`, bloque `attack_val7`, prefijo `ax`, semilla 20270104, 64 clientes x 2450 publishes): 5 variantes (`L2-0`, `L2-seq`, `L2-cond`, `L2-drift`, `L2-takeover`) x 8 clientes de ataque + 5 x 4 benignos emparejados (mismo instante de cambio 1200 publishes y misma cardinalidad de topics) + 4 benignos base. `L2-takeover` publica en `lab/ax000/t...`; si el cliente atacante es `ax000` se usa `ax001`. La captura se ejecuta con `python -m src.fase1_v35_ladder --capture` y se verifica recovery 1.0, 0 errores, 0 desalineaciones y paridad 0.0.

**Analisis congelado para E2 (exploratorio).**
1. Se reconstruyen las ventanas desde el tap con las 12 features base y las 31 features extendidas canonizadas de Enmienda 35 (`src/fase1_v35_tap_audit.py`), mas las 3 de artefacto solo como control.
2. Unidad de comparacion: por variante, ventanas post-cambio del cliente atacante (`window_start_ms >= instante de cambio`) contra (a) su benigno emparejado post-cambio y (b) los benignos base; se reporta tambien el global de todas las variantes.
3. Metricas: AUC y PR-AUC con bootstrap por cliente B=200 (IC95), ROC-AUC univariada de cada feature, y HGB GroupKFold por cliente (5 folds, mismas hiperparametros que Enmienda 35) como score multivariado out-of-fold. Se repiten las mismas metricas con las features de artefacto para cuantificar el atajo.
4. FA/h: se calibra un umbral por metodo sobre las ventanas benignas de `attack_val7` (24 clientes: 20 emparejados + 4 base) con cluster bootstrap de clientes B=400, alpha=0.95, objetivo 1 FA/h; se reporta recall por variante a ese umbral y FA/h en benignos. Como el bloque tiene ~24 clientes benignos, el resultado a 1 FA/h es preliminar y orientativo.
5. Criterio de lectura: una variante es **observable** si (i) el IC95 del AUC out-of-fold no incluye 0.5, o (ii) tiene recall >0 en post-cambio con FA/h <= 1. Si es observable y no es explicada por artefactos (sufijo/indice), se identifica la familia de features responsable y se pasa a E3 confirmatoria con captura nueva y semilla distinta. Si ninguna variante es observable, se documenta que la escalera de L2 probada no tiene senal con las features actuales y se replantea la representacion.

**Alcance.** `attack_val7` es bloque nuevo y exploratorio; no se compara con `val7_*`/`attack_val6` para confirmar, no se reabre la afirmacion de superioridad y no se usan los datos para elegir hiperparametros sin reportarlo. El resultado E2 es exploratorio hasta una captura E3 preregistrada.

**Resultado E2 (2026-12-31, `attack_val7`).** Captura `python -m src.fase1_v35_ladder --capture --block attack_val7` completada: 156800/156800 publishes, 6208/6208 subscribes, recovery 1.0, 0 errores, 0 desalineaciones, paridad 0.0, 388.916 s. 3200 ventanas: 1040 con `label=1` (400 por variante) y 2160 `label=0`; por rol 2000 filas de ataque (40 clientes), 1000 de benigno emparejado (20) y 200 de benigno base (4). Evaluacion congelada con `src/fase1_v36_ladder_eval.py` en `out/fase1_v36_ladder_eval/summary.json`; consistencia: 1000/1040 ventanas de ataque con `label=1` son post-cambio (las 40 restantes son la ventana que contiene el cambio).

| Variante | HGB OOF base12 | HGB OOF ext31 | HGB OOF base+ext | HGB OOF artefacto | Mejor feature extendida AUC (IC95) | Mejor base12 AUC |
|---|---:|---:|---:|---:|---|---:|
| `L2-0` | 0.478 | 0.490 | 0.407 | 1.000 | `topic_transition_unique_frac` 0.582 (0.371-0.782) | `publish_rate` 0.568 |
| `L2-seq` | 0.576 | **1.000** | **1.000** | 1.000 | `topic_repeat_run_mean_frac` **1.000** | `qos_mean` 0.728 |
| `L2-cond` | 0.540 | **0.942** | **0.927** | 1.000 | `payload_topic_eta2` **0.978** (0.967-0.988); `payload_topic_mean_span_norm` 0.975 | `topic_entropy` 0.683 |
| `L2-drift` | **0.931** | 0.698 | **0.921** | 1.000 | `topic_transition_unique_frac` 0.789 (0.591-0.930) | `qos_mean` 0.732; `publish_rate` 0.714 |
| `L2-takeover` | 0.685 | 0.262* | 0.699 | 0.987 | `topic_half_split_js` 0.568 | `publish_rate` 0.737 |

*HGB de 31 features en `L2-takeover` da AUC OOF invertida (0.262) con 8 clientes de ataque y 8 benignos: estimador inestable, no senal. En sensibilidad con benignos base restringidos a post-cambio: `L2-0` 0.584/0.586/0.515; `L2-seq` 0.558/1.000/1.000; `L2-cond` 0.555/0.957/0.948; `L2-drift` 0.918/0.621/0.903; `L2-takeover` 0.752/0.382/0.715 (base12/ext31/base+ext). Global todas las variantes: base12 0.730, ext31 0.661, base+ext 0.808, artefacto 0.999; top extendida `topic_max_change_split_l1` 0.608.

**Umbral a 1 FA/h.** Calibrado sobre 1200 ventanas benignas (24 clientes, 1.928 h) con cluster bootstrap B=400: el bootstrap exige 0 FA con esa exposicion, de modo que el umbral queda por encima del maximo benigno y el recall a 1 FA/h es 0 % para las 5 variantes y los 6 scores congelados. Es un limite de exposicion (1.93 h < 10 h), no un hallazgo. Punto operativo exploratorio a FPR 1 % (12 FA de 1200 benignas): mejor recall por variante `L2-0` <= 2.5 % con las features congeladas (publish_rate 12.5 % como artefacto de perfil de cliente, no robusto), `L2-seq` **100 %** (`topic_repeat_run_mean_frac`), `L2-cond` **83.5 %** (`payload_topic_eta2`), `L2-drift` 13.5 % (`publish_rate`, univariada) y `L2-takeover` 12.5 %. Regla de namespace (PUBLISH fuera de `lab/<client_id>/`): 0 FA en 1200 ventanas benignas y **100 % de recall en ventanas post-cambio de `L2-takeover`** (8/8 clientes). Sensibilidad intra-cliente (delta post - pre por cliente, AUC entre 8 vs 8 clientes): `L2-seq` 1.000 (`topic_repeat_run_mean_frac` +0.172), `L2-cond` 1.000 (`payload_topic_mean_span_norm` +0.702; `payload_topic_eta2` +0.213), `L2-drift` 1.000 (`publish_rate` +1.198; `payload_len_mean` +2.903), `L2-takeover` max 0.812, `L2-0` max 0.844 sobre diferencias de ruido (no robusto).

**Lectura E2.** La escalera encontra respuesta: tres variantes con desviacion observable (`L2-seq`, `L2-cond`, `L2-drift`) son detectables sin usar nombres de topic ni instante de cambio; `L2-takeover` la detecta una regla de namespace (PUBLISH fuera del prefijo del cliente, hermana de la regla ACL de SUBSCRIBE) con 0 FA; `L2-0` (mimica exacta) sigue invisible sin artefactos. El bloque tiene poca exposicion benigna (1.93 h) y 8 clientes de ataque por variante, por lo que los IC son anchos y los resultados a FA/h son preliminares. Siguiente paso valido: **E3 confirmatoria** con captura nueva (semilla distinta, benignos emparejados con >=10 h por perfil para calibrar 1 FA/h) y candidatos congelados por variante: `topic_repeat_run_mean_frac` (seq), `payload_topic_eta2`/`payload_topic_mean_span_norm` (cond), delta de `publish_rate` y `payload_len_mean` (drift), regla de namespace (takeover). Evidencia: `out/fase1_v35_capture/attack_val7/*`, `out/fase1_v36_ladder_eval/{summary.json,features_extended.csv,univariate_*.csv}`, `out/fase1_v36_attack_val7_run.log`, `out/fase1_v36_ladder_eval_run.log`, `out/fase1_v36_final_tests.log`; 183 tests OK.

### Enmienda 37 - 2026-12-31: E3 confirmatoria de la escalera L2 con 20 h de calibracion (preregistro)

**Motivo.** E2 (Enmienda 36) mostro senal observable en `L2-seq`, `L2-cond`, `L2-drift` y `L2-takeover`, pero con solo 1.93 h benignas y 8 clientes de ataque por variante. E3 confirma o refuta con bloques nuevos, exposicion >= 10 h para calibrar 1 FA/h y candidatos congelados.

**Bloques nuevos (prefijo y semilla propios; ningun dato existente se reutiliza).** Script `src/fase1_v37_capture.py`, 64 clientes x 4800 publishes por bloque, 3-4 topics benignos, churn 900-1600:
- `cal10a` prefijo `zc`, semilla 20270105, 64 benignos dificiles (~10 h).
- `cal10b` prefijo `zd`, semilla 20270106, 64 benignos dificiles (~10 h).
- `attack_val8` prefijo `ay`, semilla 20270107: 40 ataque (8 por variante: `L2-0`, `L2-seq`, `L2-cond`, `L2-drift`, `L2-takeover`) + 20 benignos emparejados (mismo instante de cambio 1200 y cardinalidad) + 4 benignos base. Ataque desde el publish 1200 (~72 ventanas post-cambio por cliente, ~576 por variante).

**Analisis congelado.**
1. Reconstruccion de ventanas no solapadas (stride 50) desde el tap con paridad base 0.0, 12 features base, 31 extendidas canonizadas y 3 de artefacto solo como control (no se usan para detectar).
2. Umbral de 1 FA/h calibrado **solo** en `cal10a+cal10b` (~20 h, 128 clientes) con cluster bootstrap por cliente B=400, alpha=0.95; no se toca `attack_val8` para calibrar.
3. Detectores congelados (mayor = mas anomalo), seleccionados en E2:
   - `hgb_ladder`: HGB (max_iter=80, max_depth=3, lr=0.05, l2=1.0, seed 42) entrenado en `attack_val7` (12+31 features; positivos = ventanas post-cambio de las 40 clientes de ataque, negativos = post-cambio de los 24 benignos), aplicado sin reentrenar a `attack_val8`.
   - Por variante: `topic_repeat_run_mean_frac` para `L2-seq`; `payload_topic_eta2` y `payload_topic_mean_span_norm` para `L2-cond`; `publish_rate` y `drift_delta_score` (delta intra-cliente post-pre de `publish_rate` y `payload_len_mean` estandarizado por ventana) para `L2-drift`; regla `foreign_namespace_share > 0` (PUBLISH en `lab/<otro_cliente>/`, hermana de la regla ACL de SUBSCRIBE) para `L2-takeover`; `L2-0` es control nulo. Comparadores secundarios: `mahalanobis_12`, `cusum_12`.
4. Umbral del score supervisado y de cada score univariado: 1 FA/h sobre `cal10a+cal10b` (ventanas benignas). Umbral de `drift_delta_score`: maximo de los 128 clientes de calibracion (delta post-pre con pseudo-cambio en el publish 1200; su exposicion post es ~14 h). La regla de namespace se aplica sin umbral (toda publicacion ajena es alarma).
5. Metricas primarias en `attack_val8`: recall por variante en ventanas post-cambio al umbral congelado; FA/h realizada en ventanas benignas de `attack_val8`; AUC por variante y global de `hgb_ladder`. Secundarias: AUC univariadas y PR-AUC con bootstrap por cliente B=200.
6. Criterio de lectura: una variante se confirma observable si su detector congelado da recall >= 50 % a 1 FA/h y el IC95 del AUC no incluye 0.5; `hgb_ladder` confirma la escalera si el recall global >= 50 % con FA/h <= 1. Si no se cumple, se reporta como resultado negativo sin reajustar.
7. Restricciones: `attack_val7` es solo entrenamiento del detector supervisado (exploratorio); `attack_val8` no se usa para elegir features, hiperparametros ni umbrales; no se reabre superioridad del VAE ni puertas. `val7_*`/`attack_val6`/`attack_val7/cal*` previos siguen quemados.

**Resultado E3 (2026-12-31, `cal10a`+`cal10b`+`attack_val8`).** Script `src/fase1_v37_eval.py` (`out/fase1_v37_eval/summary.json`). Capturas: `cal10a` 307200/307200 publishes, 12224/12224 subscribes, 6336 ventanas, 770.9 s; `cal10b` igual, 768.6 s; `attack_val8` 307200/307200 publishes, 12224/12224 subscribes, 6336 ventanas (3000 `label=1`: 3960 filas de ataque, 1980 benigno emparejado, 396 benigno base), 770.6 s; recovery 1.0, 0 errores, paridad 0.0 en los tres. Exposicion de calibracion `cal10a+cal10b`: 12672 ventanas benignas, 128 clientes, **19.009 h**. Umbrales de 1 FA/h (cluster bootstrap B=400): `hgb_ladder` 0.9558 (10 FA cal, 0.53 FA/h), `topic_repeat_run_mean_frac` 0.0455 (8 FA, 0.42 FA/h), `payload_topic_eta2` 0.3181 (13 FA, 0.68 FA/h), `publish_rate` 15.0896 (8 FA, 0.42 FA/h), `mahalanobis_12` 818.38 (0.68 FA/h), `cusum_12` 700.09 (0.47 FA/h), `foreign_namespace_share` 0 (0 FA), `drift_delta` max de 128 clientes = 0.0554. En `attack_val8` (3.6426 h benignas, 24 clientes benignos):

| Variante | Detector congelado | Recall post-cambio | FA/h realizada en attack_val8 | AUC (IC95) | Lectura |
|---|---|---:|---:|---|---|
| `L2-seq` | `topic_repeat_run_mean_frac` | **100.0 %** | 0.00 | **1.000** (1.000-1.000) | confirmada |
| `L2-cond` | `payload_topic_eta2` | 38.7 % | 0.55 (2 FA) | **0.982** (0.978-0.985) | evidente por AUC, pero < 50 % a 1 FA/h: no alcanza el criterio |
| `L2-drift` | `drift_delta_score` (cliente) | **100.0 %** (8/8) | 0/24 clientes benignos | - | confirmada (nivel cliente) |
| `L2-takeover` | `foreign_namespace_share > 0` | **100.0 %** | 0.00 | - | confirmada (regla) |
| `L2-0` (control) | `hgb_ladder` | 0.2 % | 0.27 (1 FA) | 0.544 (0.281-0.769) | nulo confirmado |

`hgb_ladder` (entrenado en `attack_val7`, sin reentrenar) global en `attack_val8`: recall 11.45 % a 1 FA/h (FA 0.27/h), AUC 0.657 (IC95 0.551-0.771); por variante: `L2-seq` 51.4 %, `L2-cond` 5.7 %, `L2-drift` 0 %, `L2-takeover` 0 %, `L2-0` 0.2 %. El score supervisado congelado no transfiere como detector unico de la escalera. Comparadores: `publish_rate` solo detecta `L2-drift` 5.4 %; `mahalanobis_12`, `cusum_12` y `payload_topic_mean_span_norm` ~0-0.5 % en todas las variantes.

**Lectura E3.** Con 20 h de calibracion y umbrales congelados, la senal predicha por E2 se confirma para `L2-seq`, `L2-drift` y `L2-takeover` al 100 % con FA/h <= 0.55, y `L2-cond` muestra AUC 0.98 pero cae a 38.7 % al umbral estricto de 1 FA/h. `L2-0` sigue siendo nulo. El unico modelo supervisado (HGB) no confirma la escalera como detector unico; el rendimiento viene de detectores especificos de cada desviacion (racha por topic, acoplamiento payload-topic, delta de tasa/payload, regla de namespace). `attack_val8` y `cal10a`/`cal10b` quedan quemados. 189 tests OK (`out/fase1_v37_final_tests.log`).

### Enmienda 38 - 2026-12-31: E4 detector sostenido de L2-cond y hibrido OR (preregistro)

**Motivo.** En E3 (Enmienda 37) `L2-cond` mostro AUC 0.982 con `payload_topic_eta2` pero solo 38.7 % de recall al umbral de 1 FA/h porque la cola benigna de ventanas aisladas se solapa con el ataque. Analisis exploratorio posterior sobre `attack_val8` (datos quemados) indico que la media movil de las ultimas 4 ventanas no solapadas (`roll_mean_4(payload_topic_eta2)`, ~200 publishes) eleva el recall de `L2-cond` a ~96 % a 1 FA/h con FA ~0-0.55/h y no cambia las demas variantes. E4 confirma esos dos candidatos con captura nueva.

**Bloques nuevos (prefijo y semilla propios).** Script `src/fase1_v38_capture.py`, 64 clientes x 4800 publishes:
- `cal10c` prefijo `zf`, semilla 20270108, 64 benignos dificiles (~10 h).
- `cal10d` prefijo `zg`, semilla 20270109, 64 benignos dificiles (~10 h).
- `attack_val9` prefijo `az`, semilla 20270110: 48 ataque (`L2-cond` 16; 8 por cada una de `L2-0`, `L2-seq`, `L2-drift`, `L2-takeover`) + 12 benignos emparejados (4 para `L2-cond`, 2 por cada otra variante) + 4 benignos base. Ataque desde el publish 1200 (~74 ventanas post-cambio por cliente).

**Analisis congelado.**
1. Reconstruccion de ventanas y features como Enmienda 37 (12 base + 31 extendidas canonizadas + `foreign_namespace_share`; artefactos solo como control).
2. Score sostenido `roll_mean_4`: media de `payload_topic_eta2` sobre las 4 ventanas consecutivas mas recientes del mismo cliente (incluida la actual; requiere 4 ventanas). Se aplica a `cal10c+cal10d` y a `attack_val9`. Umbral a 1 FA/h calibrado SOLO en `cal10c+cal10d` con cluster bootstrap por cliente B=400, alpha=0.95.
3. Detectores congelados transportados de Enmienda 37 para las demas variantes, con umbrales recalibrados en `cal10c+cal10d` (misma exposicion): `topic_repeat_run_mean_frac` (`L2-seq`), `drift_delta_score` cliente (`L2-drift`), `foreign_namespace_share > 0` (`L2-takeover`), y se reporta tambien `publish_rate`. `hgb_ladder` no se reentrena.
4. Hibrido OR: alarma si cualquiera de los 4 detectores dispara (roll_mean_4, secuencia, drift cliente, namespace). Se reporta recall global y por variante y FA/h realizada en benignos de `attack_val9`.
5. Criterio de lectura: `roll_mean_4` confirma para `L2-cond` si recall >= 50 % a 1 FA/h con FA/h realizada <= 1 en `attack_val9`; el hibrido OR confirma si recall global >= 80 % con FA/h <= 1. Si no se cumple, resultado negativo sin reajustar.
6. Restricciones: `roll_mean_4` y k=4 se fijaron en exploratorio sobre `attack_val8` (quemado); `attack_val8` no se reutiliza; `attack_val9`/`cal10c`/`cal10d` quedan quemados. No se reabre la afirmacion del VAE ni puertas.

**Resultado Enmienda 38 (2026-12-31).** `cal10c`/`cal10d`/`attack_val9` completadas (307200/307200 publishes, 12224/12224 subscribes, recovery 1.0, paridad 0.0; 6336 ventanas cada bloque). Calibracion fresca 19.05 h, 128 clientes; umbral `roll_mean_4(payload_topic_eta2)` = 0.1693 (10 FA en cal), `payload_topic_eta2` = 0.3113, `topic_repeat_run_mean_frac` = 0.0455, `drift_delta_score` = 0.045 (max cliente cal), namespace FA cal = 0. Evaluacion en `attack_val9` (3600 ventanas ataque, 2736 benignas, 2.43 h benignas): `L2-cond` recall 97.3 % (N=1184 ventanas post-cambio, 16 clientes), AUC 0.997 (0.995-0.999), FA sostenida 2 FA = 0.822 FA/h (cumple criterio). `L2-seq` 100 %, `L2-drift` 100 % (8/8 clientes), `L2-takeover` 100 %, `L2-0` 0.0 % (control nulo). Hibrido OR: recall global 82.43 % (`L2-seq` 100 %, `L2-cond` 97.3 %, `L2-drift` 100 %, `L2-takeover` 100 %, `L2-0` 0 %), cumple >=80 %, pero 4 FA en 2.43 h = 1.645 FA/h, NO cumple <=1 FA/h: es la union de cuatro detectores calibrados cada uno a 1 FA/h. Pendiente E5: calibrar el OR (o un score combinado) a 1 FA/h en bloque nuevo y confirmarlo; `attack_val9`/`cal10c`/`cal10d` quedan quemados. `L2-0` (mimica exacta) sigue invisible.

### Enmienda 39 - 2026-12-31: E5 alarma combinada unica calibrada a 1 FA/h (preregistro)

**Motivo.** En Enmienda 38 cada detector individual cumple 1 FA/h, pero el OR de los cuatro suma alarmas (1.645 FA/h en `attack_val9`). E5 fija una sola alarma combinada calibrada a 1 FA/h por bootstrap de clientes.

**Alarma combinada (definicion congelada antes de capturar).**
1. Scores por ventana/cliente: `s_cond = roll_mean_4(payload_topic_eta2)`, `s_seq = topic_repeat_run_mean_frac`, `s_drift = drift_delta_score` (constante por cliente), `s_rule = foreign_namespace_share`.
2. Normalizacion por rango de cola calculado SOLO en `cal10e+cal10f`: para cada `s_j` y cada ventana de cal, `u_j = (1 + #{cal: s_j <= x}) / (1 + n_cal) (CDF empirica congelada; correccion de implementacion 2026-12-31: la primera version uso >= por error y se corrigio antes de leer el resultado confirmatorio)`. La regla de namespace queda fuera de la normalizacion (su FA esperada es 0).
3. Score combinado `S = max(u_cond, u_seq, u_drift)`. Umbral `tau_S` calibrado SOLO en `cal10e+cal10f` con cluster bootstrap por cliente (B=400, alpha=0.95, target 1 FA/h).
4. Alarma total = (`S >= tau_S`) OR (`foreign_namespace_share > 0`). Se reportan por separado las dos capas.

**Bloques nuevos** (`src/fase1_v39_capture.py`, 64 clientes x 4800 publishes): `cal10e` (`zk`, 20270111), `cal10f` (`zl`, 20270112), `val9` (`zm`, 20270113, 64 benignos, ~9.5 h para medir FA/h realizada) y `attack_val10` (`ca`, 20270114, 16 `L2-cond` + 8 de cada otra variante + 12 benignos emparejados + 4 base).

**Criterio de lectura.** Se confirma si: (a) FA/h total realizada en `val9` <= 1.0; (b) recall post-cambio en `attack_val10` >= 70 % en cada variante detectable (`L2-cond`, `L2-seq`, `L2-drift`, `L2-takeover`) y >= 80 % global; (c) `L2-0` queda como control nulo (no se exige). Si (a) o (b) fallan, resultado negativo sin reajustar. `attack_val9`/`cal10c,d` no se reutilizan para calibrar; los cuatro bloques nuevos quedan quemados. No se reabre la afirmacion del VAE ni puertas.

**Resultado Enmienda 39 (2026-12-31).** `cal10e`/`cal10f`/`val9`/`attack_val10` completados (307200/307200 pubs, 12224/12224 subs, recovery 1.0, paridad 0.0; 6336 ventanas cada uno; `attack_val10` 3600 ataque/2736 benignas, 4752 ventanas de ataque, 3552 post-cambio). Calibracion `cal10e+cal10f`: 19.41 h, 128 clientes. Implementacion literal `S=max(u_cond,u_seq,u_drift)`: `u_drift` es constante por cliente (mismo score en 74 ventanas) y el cliente benigno maximo de calibracion tiene 74 ventanas empatadas en `u=1`; el bootstrap no encuentra umbral con <=1 FA/h salvo `1.0000000000000002`, con 0 FA en cal. En `val9` (9.26 h, 64 benignos): 0 FA y en `attack_val10`: 0 % cond, 0 % seq, 0 % drift; solo la regla de namespace acierta (100 %, 0 FA), global 16.67 %. **Criterio literal NO confirmado** (0 % en variantes detectables). Diagnostico secundario exploratorio con los mismos datos congelados: (a) score de ventana `max(u_cond,u_seq)` calibrado a 1 FA/h: tau 0.9998 (11 FA en cal); en `val9` 3 FA = **0.324 FA/h** (Poisson 95 % cota superior ~0.512 FA/h, cumple <=1); recall post-cambio en `attack_val10`: `L2-cond` **97.5 %** (1184 ventanas, 16 clientes), `L2-seq` **100 %** (592, 8), `L2-0` 0 %, `L2-drift` 0 %, y benignos del bloque 4 FA/2.35 h = 1.71 FA/h (exposicion corta; `pre_change` 2/1152 = 0.17 %); (b) regla de deriva por cliente con umbral = max cal (0.0375): en `val9` **2/64 clientes benignos nuevos** lo superan (198 ventanas = 21.37 FA/h) y en benignos de `attack_val10` 1/16; detecta `L2-drift` 8/8 y 1/8 `L2-0`. Conclusion: el score de ventana cond+seq calibrado a 1 FA/h es estable en 9.26 h nuevas; la regla de deriva por cliente NO es portable a 1 FA/h (2/64 clientes nuevos) y debe redisenarse como score de ventana (E6). `cal10e/f`, `val9`, `attack_val10` quemados. 199 tests OK.

### Enmienda 40 - 2026-12-31: E6 alarma unica con deriva por ventana (preregistro)

**Motivo.** En E5 el score de ventana `max(u_cond,u_seq)` calibrado a 1 FA/h es estable en `val9` (0.324 FA/h, 9.26 h) y detecta `L2-cond` 97.5 % y `L2-seq` 100 %, pero la regla de deriva por cliente no es portable (2/64 clientes benignos nuevos de `val9` superan el max de calibracion). Exploratorio sobre datos quemados: una deriva por ventana basada en la desviacion local respecto a las primeras 12 ventanas del cliente y suavizada 4 ventanas detecta `L2-drift` al 74 % a 1 FA/h con 0 FA en benignos nuevos. E6 confirma con datos nuevos una alarma unica que integra cond, seq y deriva por ventana.

**Definicion congelada.**
1. Scores por ventana/cliente:
   - `s_cond = roll_mean_4(payload_topic_eta2)` (como Enmiendas 38-39).
   - `s_seq = topic_repeat_run_mean_frac`.
   - `s_drift_win`: para cada cliente y feature f en (`publish_rate`, `payload_len_mean`), baseline = media y desviacion de las primeras 12 ventanas consecutivas del cliente; `z_f(t) = |x_f(t) - mu_f| / max(sd_f, floor_f)` donde `floor_f` es la mediana de los `sd_f` de los clientes de calibracion (calculada SOLO en `cal10g+cal10h`). `z(t) = mean(z_rate, z_payload)`, y `s_drift_win = media movil de 4 ventanas consecutivas de z` (incluida la actual); primeras 15 ventanas sin score.
2. Transformacion a rango de cola (CDF empirica congelada en `cal10g+cal10h`): `u_j = (1 + #{cal: s_j <= x})/(1+n_cal)`; NaN -> `u_j = 0`.
3. Score combinado `S = max(u_cond, u_seq, u_drift_win)`; umbral `tau_S` calibrado SOLO en `cal10g+cal10h` con cluster bootstrap por cliente (B=400, alpha=0.95, target 1 FA/h).
4. Alarma total = (`S >= tau_S`) OR (`foreign_namespace_share > 0`).

**Bloques nuevos** (`src/fase1_v40_capture.py`, 64 clientes x 4800 publishes): `cal10g` (`zn`, 20270115), `cal10h` (`zo`, 20270116), `val10` (`zp`, 20270117, 64 benignos) y `attack_val11` (`cb`, 20270118, 16 `L2-cond` + 8 de cada otra variante + 12 benignos emparejados + 4 base).

**Criterio de lectura.** Confirma si: (a) FA/h total realizada en `val10` (sobre todas las horas del bloque) <= 1.0; (b) recall post-cambio en `attack_val11`: `L2-seq` >= 90 %, `L2-cond` >= 90 %, `L2-takeover` >= 90 %, `L2-drift` >= 60 % y global >= 75 %. `L2-0` es control nulo (se reporta). Si falla (a) o (b), resultado negativo sin reajustar. Los cuatro bloques nuevos quedan quemados; `attack_val10`/`val9`/`cal10ef` solo exploratorios. No se reabre la afirmacion del VAE ni puertas.

**Resultado Enmienda 40 (2026-01-01).** `cal10g`/`cal10h`/`val10`/`attack_val11` completados (307200/307200 pubs, 12224/12224 subs, recovery 1.0, paridad 0.0; 6336 ventanas cada uno; `attack_val11` 3600 ataque/2736 benignas, 4752 ventanas de ataque, 3552 post-cambio). Calibracion `cal10g+cal10h`: 19.32 h, 128 clientes; `floors` 0.146 (publish_rate) y 0.473 (payload_len_mean); `tau_S` = 0.99972 (12 FA en cal = 0.62 FA/h). Evaluacion `val10` (9.97 h, 64 benignos, 5376 ventanas con `drift_win`): FA total 35 = **3.51 FA/h**, NO cumple <=1 (desglose: cond 1 FA = 0.10/h, seq 2 FA = 0.20/h, drift_win **32 FA = 3.21/h en 8 clientes nuevos**; regla namespace 0). El score de ventana cond+seq solo habria dado 3 FA (0.29 FA/h). Recall `attack_val11`: `L2-seq` 100 %, `L2-cond` 97.0 %, `L2-takeover` 100 %, `L2-drift` **82.4 %** (8 clientes), `L2-0` 0 %; global 79.4 % (clientes 83.3 %); benignos del bloque 1 FA/2.37 h; `pre_change` 1/1152. Criterio (a) FA/h <=1 **NO cumple** (b) recall **si cumple** en todas las variantes; veredicto: **E6 NO confirmado** por presupuesto de falsas alarmas. Causa: la cola del score `drift_win` no es portable entre pools de clientes (max por cliente en cal 2.12 vs 8 clientes nuevos de `val10` por encima de 2.05, max 2.99, 32 ventanas); el umbral combinado a 1 FA/h queda dominado por esa cola. `cond` y `seq` siguen estables a 1 FA/h (3 FA = 0.29 FA/h en 9.97 h). `cal10g/h`, `val10`, `attack_val11` quemados; 204 tests OK.

### Enmienda 41 - 2026-01-01: E7 alarma unica con deriva robusta multipool (preregistro)

**Motivo y evidencia externa.** E6 fallo el presupuesto de FA/h en `val10` (3.51 FA/h) porque la cola del score de deriva por ventana depende del pool de clientes: al comparar pools quemados (`cal10ef` 128 clientes, max por cliente 3.87; `cal10gh` 128, max 2.12; `val9` 64, max 1.92; `val10` 64, max 2.99) un umbral calibrado en 128 clientes no cubre la cola de un pool nuevo. Exploratorio sobre datos quemados muestra que dos cambios estabilizan la transferencia: (i) normalizar la desviacion de deriva con una escala global por feature (std combinada de residuos dentro de cliente, estimada en calibracion) en lugar de la sd de las primeras 12 ventanas del cliente; (ii) calibrar con clientes de varios pools (multipool, 256+ clientes) y con margen (objetivo 0.8 FA/h). La literatura de evaluacion (draft IETF NMOP 2026; AAAI 2022; NeurIPS 2024) respalda: umbral fijado solo en calibracion antes de mirar el examen, reportar AUC-ROC/PR-AUC ademas del umbral, no usar point-adjust, y reportar FA/h operacional y eventos/episodios.

**Definicion congelada.**
1. Scores por ventana/cliente:
   - `s_cond = roll_mean_4(payload_topic_eta2)`.
   - `s_seq = topic_repeat_run_mean_frac`.
   - `s_drift`: baseline = mediana de las primeras 20 ventanas del cliente para cada feature (`publish_rate`, `payload_len_mean`); `z_f(t) = min(|x_f(t) - base_f| / scale_f, 4)` donde `scale_f` es la desviacion estandar combinada (ddof=1) de los residuos `x_f - mediana_cliente(x_f)` de todas las ventanas de los bloques de calibracion (constante congelada); `z = mean(z_rate, z_payload)`; `s_drift = media movil de 4 ventanas consecutivas de z` (primera ventana con score: indice 23).
2. Transformacion a rango de cola con CDF empirica congelada en `cal10i+cal10j+cal10k+cal10l`: `u_j = (1 + #{cal: s_j <= x})/(1+n_cal)`; NaN -> 0.
3. Score combinado `S = max(u_cond, u_seq, u_drift)`. Umbral `tau_S` calibrado SOLO en las 4 calibraciones con cluster bootstrap por cliente (B=400, alpha=0.95, objetivo **0.8 FA/h** para dar margen al presupuesto operativo de 1 FA/h).
4. Alarma total = (`S >= tau_S`) OR (`foreign_namespace_share > 0`).

**Bloques nuevos** (`src/fase1_v41_capture.py`, 64 clientes x 4800 publishes): `cal10i` (`zq`, 20270119), `cal10j` (`zr`, 20270120), `cal10k` (`zs`, 20270121), `cal10l` (`zt`, 20270122); `val11` (`zu`, 20270123, 64 benignos); `attack_val12` (`cc`, 20270124, 16 `L2-cond` + 8 de cada otra variante + 12 benignos emparejados + 4 base).

**Criterio de lectura (confirmatorio).** Confirma si: (a) FA/h total en ventanas en `val11` <= 1.0; (b) recall post-cambio en `attack_val12`: `L2-seq` >= 90 %, `L2-cond` >= 85 %, `L2-takeover` >= 90 %, `L2-drift` >= 60 % y global >= 75 %; `L2-0` control nulo. Se reportan ademas: FA/h por detector, FA/h en benignos de `attack_val12`, episodios de alarma/h en `val11`, AUC-ROC y PR-AUC por variante, y IC bootstrap. Si falla (a) o (b), negativo sin reajustar. Los seis bloques nuevos quedan quemados; `cal10e-l`, `val9-10`, `attack_val10-11` solo exploratorios. No se reabre la afirmacion del VAE ni puertas.

### Criterios de evaluacion adoptados (revision 2026-01-01)

Antes de E7 se reviso la literatura y se fijaron estos criterios para el banco controlado:
1. **Umbral congelado antes del examen.** El umbral se calibra solo con bloques benignos de calibracion; nunca se ajusta con el bloque de validacion/ataque (draft IETF NMOP "Evaluation Methodology for Network Anomaly Detection", 2026; Springer "Addressing Methodological Challenges in Time Series Anomaly Detection", 2026, que documenta fuga por tunear el umbral en test).
2. **Metricas independientes del umbral ademas del operativo.** Reportar AUC-ROC y PR-AUC por variante (IETF draft 2026; "Navigating the metric maze", Springer 2023), porque AUC-ROC es insensible a prevalencia y PR-AUC es informativa con prevalencia baja.
3. **Sin point-adjust.** No se usa el ajuste por segmento que considera detectado todo el episodio tras un acierto; infla resultados y favorece predicciones aleatorias (AAAI 2022 "Towards a Rigorous Evaluation of Time-Series Anomaly Detection"; NeurIPS 2024 "The Elephant in the Room"; VLDB 2025 TAB). Se reportan metricas por punto/ventana sin ajuste.
4. **Evaluacion por episodios como secundaria.** Ademas de FA/h por ventana se reportan episodios de alarma/h (una racha contigua de ventanas = un episodio) y recall por cliente, porque las alarmas por cliente estan correlacionadas y las ventanas no son independientes (NeurIPS 2024; "Benchmarking IoT Time-Series AD with Event-Level Augmentations", 2026).
5. **FA/h operacional y exposicion.** Todo umbral va acompanado de horas de trafico benigno, FA realizadas y FA/h; el presupuesto operativo es <=1 FA/h; con 10 h solo se esperan ~10 FA (IETF draft 2026; EngProc 2026 "AI-Based IDS: A Critical Assessment of Usability and Evaluation Methodology", que pide traducir FPR a volumen de alertas diario).
6. **Prevalencia y base trivial.** Accuracy/F1 no se reportan como criterio; se reporta el recall y FA/h, y el control nulo L2-0 (copia exacta) como linea base de "detector trivial" (EngProc 2026; IETF draft 2026).
7. **Incertidumbre y anti-fuga.** IC bootstrap por cliente (clusters) para umbral y AUC; bloques de captura nuevos con prefijo/semilla propios y quemado tras uso; sin reutilizar el bloque de ataque para calibrar.

**Resultado Enmienda 41 (2026-01-01) + auditoria (2026-01-01).** Los 6 bloques se capturaron completos (307200/307200 publishes, 12224/12224 subscribes, recovery 1.0, paridad 0.0; 6336 ventanas cada uno, 3600 ataque/2736 benignas en `attack_val12`). Calibracion `cal10i+cal10j+cal10k+cal10l`: 256 clientes, 37.92 h, escalas globales 0.185 (publish_rate) y 0.537 (payload_len_mean); `tau_S` = 0.99974 (objetivo 0.8 FA/h; 20 FA en cal = 0.53 FA/h). **Correccion A1:** `L2-0` estaba contado como ataque en el recall global. Cifras corregidas: global **excluyendo L2-0 = 94.26 %** (2790/2960 ventanas post-cambio, **40/40 clientes**); incluyendo L2-0 = 78.58 % (2791/3552, 41/48 clientes); `L2-0` aparte como control nulo = **0.17 %** (1/592 ventanas, 1/8 clientes; unica alarma cc007 w88 por `seq`). **Correccion A2:** en `val11` hubo **8 episodios** (no "8 episodios/h"): 8 episodios en 9.67 h = 0.83 episodios/h; 8 ventanas, 7 clientes de 64; desglose cond 3 FA, seq 3, drift 2, rule 0. **Correccion A3:** FA/h observada 8/9.67 = **0.827 FA/h**; IC95 **Poisson 0.357-1.630**; IC95 bootstrap por cliente **0.304-1.469** (mediana 0.821, 71.65 % de remuestras <=1); **no se afirma que la tasa real sea <=1 FA/h** (la cota superior cruza 1). En calibracion 20 FA/37.92 h = 0.527 FA/h (IC95 Poisson 0.322-0.815; el bootstrap a tau da q95=0.785 <=0.8, por eso el objetivo 0.8 produjo tasa puntual 0.53). **A4 recall:** `L2-seq` 100 % (592 ventanas, 8/8 clientes, IC cliente Wilson 0.68-1.0), `L2-cond` 96.7 % (1184, 16/16, IC cliente 0.81-1.0; IC bootstrap ventanas 95.7-97.6), `L2-takeover` 100 % (592, 8/8, regla), `L2-drift` 77.9 % (592, 8/8, IC cliente 0.68-1.0; bootstrap ventanas 76.2-79.6), `L2-0` 0.17 % (1/592, 1/8). Retardo mediano (ventanas post-cambio hasta primera alarma): seq 0 (mediana 6.4 s), takeover 0 (5.2 s), cond 1.5 (13.5 s), drift 15.5 (94.3 s; rango 13.75-16.25 ventanas). **A6/B6:** capas cond (eta2 payload-topico, movil 4), seq (racha por topico), drift (desviacion de tasa y payload vs mediana de primeras 20 ventanas, escala global, clip 4, movil 4), regla (namespace ajeno). Ninguna usa autoencoder (verificado: `src/fase1_v41_eval.py` y `src/fase1_v41_capture.py` no importan keras/tensorflow/tflite ni cargan modelos). RAM por cliente estimada ~416 B (baseline 160 B, rolling 16 B, topico/racha 8 B, buffer 50 mensajes 200 B, contadores 32 B) -> ~26.6 KB para 64 clientes (estimacion teorica, no medida en placa); CDF completas ~176 KB float32 (12 KB si se cuantizan a 1024 puntos). Computo por ventana O(50)+O(k) sin matrices. **B7 comparador max|z|_12 + regla** (escalador ajustado en cal10i-l, umbral tau_mz 7.5049 a objetivo 0.8 FA/h; 0 FA en cal y 0 FA en val11): recall global excluyendo L2-0 = 20.03 % (solo regla: takeover), mientras MQTT-HSD = 94.26 %; diferencia pareada **+74.22 pp** (IC95 bootstrap por cliente 73.68-74.76); vs max|z| sin regla +94.22 pp (93.68-94.76). **B8 ablacion con tau congelado** (sin recalibrar): full recall excl L2-0 94.3 % / FA val 0.827; sin cond 55.6 % (cond cae a 0.1 %); sin seq 74.3 %; sin drift 78.7 %; sin regla 74.3 % (takeover 0 %); solo cond 38.7 % / 0.31 FA/h; solo seq 20.0 % / 0.31 FA/h; solo drift 15.6 % / 0.21 FA/h; solo regla 20.0 % / 0 FA/h. **Veredicto:** recall cumple; FA/h observada 0.827 con IC95 que cruza 1 -> no se afirma <=1 FA/h; el resultado se mantiene como confirmacion condicionada a mas horas de validacion, sin tocar detector/features/tau. Auditoria reproducible en `src/fase1_v41_audit.py` y `out/fase1_v41_audit/summary.json`. `cal10i-l`, `val11`, `attack_val12` quemados.

### Enmienda 42 (2027-01-01, revision 3): congelacion comparativa MQTT-HSD vs Alt-Z4 y captura confirmatoria propuesta (PENDIENTE DE APROBACION)

**Objeto.** Congelar dos detectores y un protocolo confirmatorio nuevo. `val11`, `attack_val12`, `cal10i-l` y todos los bloques previos estan quemados: se usan solo para auditoria, calibracion historica y diagnostico; no confirman ni autorizan a afirmar superioridad.

**1. Metodo A congelado: MQTT-HSD.** Exactamente el de Enmienda 41, sin cambios: score `S = max(u_cond, u_seq, u_drift)` con CDF globales compartidas congeladas de `cal10i-l`; regla `foreign_namespace_share > 0`; umbral `tau_S = 0.9997430230765277`; escalas globales 0.18537763129492643 (`publish_rate`) y 0.5368713615002151 (`payload_len_mean`); `seq` sin media movil; `cond` con media movil 4 de eta2; `drift` con media movil 4 de |z| de tasa y payload. No usa autoencoder.

**2. Metodo B congelado: Alt-Z4.** Detector simple de |z| por cliente con el mismo suavizado que HSD usa en cada senal:
- Senales brutas: `payload_topic_eta2`, `topic_repeat_run_mean_frac`, `publish_rate`, `payload_len_mean`.
- Baseline por cliente: mediana de las primeras 20 ventanas de la senal (ventanas 0-19); se descartan las ventanas 0-22 del score final.
- Escalas globales ajustadas solo en `cal10i-l`: `roll_mean_4` 0.022846075806486996; `topic_repeat_run_mean_frac` 0.002831386535969426; `publish_rate` 0.18537763129492643; `payload_len_mean` 0.5368713615002151.
- Transformacion por senal: `z = |x - baseline| / escala`; `cond` usa `roll_mean_4` (MA4 ya aplicada, sin otra media); `publish_rate` y `payload_len_mean` usan |z| y luego media movil de 4 ventanas (min_periods=4); `seq` usa |z| sin media movil, igual que HSD.
- Score: `Alt-Z4 = max(zc, z_rate_ma4, z_payload_ma4, z_seq)`; alarma si `Alt-Z4 >= tau_AltZ4` o `foreign_namespace_share > 0`.
- Umbral congelado: `tau_AltZ4 = 5.264852434933531`, calibrado SOLO en `cal10i-l` con `threshold_at_fa_per_hour` igualando la FA/h realizada de MQTT-HSD en el subconjunto comun (ventanas >=23): ambos 16 FA / 29.114391 h = 0.549556 FA/h. No se reajusta con datos nuevos.
- Politica de estado: ante un reinicio de sesion MQTT (nueva sesion/clean start), ambos metodos reinician el estado por cliente y repiten el warm-up de 20 ventanas; los cambios legitimos de topico se reflejan en el mapa de topics permitidos antes de la ventana de cambio. Los ataques desde el inicio no tienen warm-up limpio y se evaluan como estrato de estres separado, sin cambiar el congelamiento.

**3. Metrica principal, metricas secundarias y criterio de exito.**
- **Metrica principal unica (cobertura):** fraccion de ventanas post-cambio detectadas por cliente (cada cliente de ataque pesa igual), excluyendo `L2-0` (control nulo reportado aparte); metrica pareada = `MQTT-HSD - Alt-Z4`, con IC95 bootstrap de clientes (B=10000). **Exito en cobertura:** diferencia pareada **>= +5 pp** Y limite inferior del IC95 **> 0** en el bloque confirmatorio nuevo. Si no se cumple cualquiera de las dos condiciones, no se declara superioridad.
- **Metrica secundaria predefinida (drift):** diferencia pareada HSD - Alt-Z4 en fraccion de ventanas post-cambio detectadas para la variante `L2-drift` (clientes `L2-drift` del bloque primario, IC95 bootstrap de clientes). Se reporta siempre; no decide el exito primario ni puede sustituirlo; no se usa para ajustar nada tras ver los datos.
- **Equilibrio por variante y ventaja esperada:** el diseno primario usa 24 clientes por variante (96 ataques detectables), frente a 16 `L2-cond` y 8 en cada una de las otras variantes en `attack_val12` (pesos 40 % / 20 % / 20 % / 20 %). Con pesos iguales por variante (25 % cada una; justificado porque la metrica global debe representar por igual las cuatro desviaciones L2 y no sobrerrepresentar cond), la ventaja esperada de HSD sobre Alt-Z4 pasa de +4.12 pp (media ponderada antigua) a ~+5.17 pp: `media de (cond -0.08 pp, drift +20.78 pp, seq 0, takeover 0)` = +5.17 pp. El cambio de 24/variante es el que produce esa ventaja esperada ~5.2 pp; no se reajusta ningun metodo.
- **Otras secundarias:** retardo por cliente hasta primera alarma (ventanas y segundos; clientes detectados por ambos + conteo de no detectados), FA/h en validacion benigna nueva con IC95 Poisson y bootstrap de clientes, recall por cliente con IC Wilson, y recall por variante.
- **FA/h y margen maximo aceptable:** se reporta FA/h de ambos metodos y su diferencia pareada `DeltaFA/h = FA/h(HSD) - FA/h(Alt-Z4)` con IC95 bootstrap de clientes. **Margen maximo aceptable predefinido: limite superior del IC95 de DeltaFA/h <= +0.25 FA/h** (absoluto; ~31 % del presupuesto de 0.8 FA/h). Ademas, la FA/h de cada metodo en la validacion benigna nueva debe tener limite superior IC95 Poisson <= 1 FA/h. Si se supera cualquiera de esos margenes, **no se declara superioridad** aunque se cumpla la cobertura. No se permite cambiar umbrales ni features tras ver datos nuevos.

**4. Diagnostico de auditoria (QUEMADO, no confirmatorio).** Subconjunto comun ventanas >=23: cal 29.114 h, val 7.428 h. Igual FA/h en cal: ambos 16 FA / 29.114 h = 0.5496. En `val11` (solo diagnostico): HSD 7 FA = 0.942 FA/h (IC95 bootstrap cliente 0.267-1.781); Alt-Z4 6 FA = 0.808 FA/h (0.130-1.875). En `attack_val12` (solo diagnostico): recall ventana sin L2-0 HSD 94.26 % vs Alt-Z4 90.14 %; diferencia pareada por cliente +4.12 pp (IC95 bootstrap cliente +1.59 a +7.16; 10 clientes HSD mejor, 26 empate, 4 Alt-Z4 mejor); por variante diff HSD-Alt: cond -0.08 pp, drift +20.78 pp (8 clientes), seq 0, takeover 0; retardo mediano 1.0 ventana en ambos (11.42 s); diferencia pareada media -3.08 ventanas (IC95 -5.30 a -1.23; 10 HSD mas rapido, 28 empate, 2 HSD mas lento); clientes detectados 40/40 ambos; L2-0 1/8 ambos. Estos numeros son diagnosticos sobre datos quemados y NO autorizan afirmar superioridad ni confirmacion.

**5. Validacion benigna y justificacion de potencia (>=250 h).** Se requieren **>=250 h de exposicion benigna nueva en total**; el diseno propuesto usa **300 h en 4 bloques independientes de 128 clientes nuevos cada uno (>=75 h por bloque; 512 clientes en total)** para cubrir la variacion entre clientes. Justificacion: en el piloto quemado `cal10i-l` la dispersion entre clientes de HSD es mucho mayor que Poisson (256 clientes: solo 12/256 produjeron los 16 FA; sd de tasas por cliente 3.62 vs 2.20 Poisson, razon de varianza ~2.7; en `val11`: 7 FA en 6/64 clientes, sd 3.80 vs 2.84); Alt-Z4 tiene sd 2.19 (~Poisson). Por eso la inferencia de FA/h usa bootstrap por cliente ademas de Poisson y no se asume independencia de ventanas. Con 300 h y tasa observada ~0.827 FA/h (≈248 FA), el limite superior Poisson es ≈0.95; bajo la sobre-dispersion piloto (~2.7) el bootstrap por cliente da un superior aproximado ≈1.00, mientras que con 250 h quedaria ≈1.01 (riesgo de cruzar 1). Ademas, 512 clientes (4 bloques x128) reducen el termino de varianza entre clientes frente a bloques de 64; si el IC95 bootstrap de FA/h cruza 1, se reporta y no se afirma <=1 FA/h. Si solo se ejecutan 250 h (minimo), se mantiene el mismo criterio y se reporta la precision real sin afirmar <=1 si cruza. Potencia de cobertura: con 96 clientes de ataque (24 por variante) y sd piloto de la diferencia pareada 8.7 pp (conservadora 12-15 pp), la potencia para cumplir `diff >= +5 pp` y `limite inferior IC95 > 0` con efecto verdadero de 8 pp es ≈99 % (≈97.5 % con sd 15 pp) y con efecto verdadero de 7 pp ≈90 % con sd 15 pp; con 40 clientes actuales la potencia cae a ~55-75 % si la sd es 12-15 pp. No se hara analisis intermedio que cambie el diseno.

**5b. Potencia con efectos reales de 4.12 y 5.2 pp y criterios conjuntos de FA/h.** Con 96 clientes de ataque (24 por variante) y la sd piloto de la diferencia pareada por cliente de 8.68 pp (B=10000; conservadora 12-15 pp), la potencia de cumplir la metrica principal (`diff >= +5 pp` Y `limite inferior IC95 > 0`) es solo ~16 % si el efecto verdadero es 4.12 pp (rango 16-28 % con sd 12-15 pp) y ~58 % si el efecto verdadero es 5.2 pp (rango 43-58 % con sd 12-15 pp); para efecto verdadero de 8 pp sube a ~99 % (97.5 % con sd 15 pp). Es decir, con el diseno de 96 clientes el criterio de +5 pp no tiene potencia alta cerca del umbral; se reporta honestamente. Potencia conjunta incluyendo FA/h: suponiendo tasas verdaderas de HSD/Alt-Z4 de 0.83/0.81 FA/h y 300 h, la probabilidad de que ambos IC95 Poisson queden <=1 FA/h es ~0.81 (0.866 x 0.938; si las tasas fueran las del piloto 0.55/0.55 seria ~1); tomando el margen DeltaFA/h <= +0.25 FA/h como casi seguro (~0.95) bajo una diferencia esperada <=0.05 y bootstrap por cliente, el factor conjunto de FA/h es ~0.77. Potencia conjunta aproximada (cobertura Y FA/h): ~12 % con efecto real 4.12 pp y ~44 % con efecto real 5.2 pp; estos valores son aproximaciones pre-captura basadas en la dispersion quemada, no resultados. Si los IC de FA/h no cumplen, no se declara superioridad aunque la cobertura si cumpla.

**6. Captura confirmatoria propuesta (NO EJECUTADA; requiere aprobacion).** Semillas, prefijos, clientes y sesiones nuevos; no reutilizar ningun bloque existente; umbrales congelados sin reentrenar.
- **Validacion benigna nueva:** bloques `conf42_ben_a..d`, 128 clientes nuevos cada uno, >=75 h de exposicion por bloque (total >=300 h, >=250 h minimo exigido), prefijos `b42a`-`b42d`, semillas 20270201-20270204; ~18.600 publishes/cliente/bloque al ritmo actual (ajustar hasta alcanzar >=75 h por bloque). Todos los clientes benignos nuevos; sin ataques en estos bloques.
- **Bloque de ataque confirmatorio primario:** `conf42_attack`, prefijo `b42e`, semilla 20270205, 160 clientes nuevos: 96 ataques detectables (24 `L2-seq`, 24 `L2-cond`, 24 `L2-drift`, 24 `L2-takeover`) + 16 `L2-0` control nulo + 48 benignos (32 emparejados + 16 base); warm-up limpio de 20 ventanas antes del cambio; cambio a ventana 25-40 variada; misma duracion/exposicion por cliente. Metrica principal solo en este bloque, sin L2-0; L2-0 aparte.
- **Bloque de estres (descriptivo, estratos separados):** `conf42_stress`, prefijo `b42f`, semilla 20270206, 192 clientes nuevos: 6 condiciones x (16 ataques + 16 benignos emparejados): (a) ataques desde el inicio (ventana 1, sin warm-up limpio; se reporta el limite de baseline contaminado), (b) ataques graduales (rampa de 20-30 ventanas), (c) sensores lentos (1 mensaje cada 30-60 s), (d) tasas irregulares/rafagas, (e) reinicios de sesion a mitad de trafico (reset de estado y nuevo warm-up de 20 ventanas), (f) cambios legitimos de topico con actualizacion previa del mapa de topics permitidos (y takeover emparejado sin actualizacion). **El bloque de estres es descriptivo: no se ajustan umbrales, features, metricas ni reglas despues de verlo; todos los estratos y fallos se reportan sin ocultar; ninguna comparacion de estres se usa como confirmacion primaria.**
- **Analisis:** bootstrap por cliente (B=10000), sin bootstrap de ventanas; sin point-adjust; FA/h de validacion benigna nueva; IC Wilson por cliente; reportar todos los estratos y el control L2-0 aparte. Sin analisis intermedios ni reentrenamiento.

**7. Exclusions, semillas y fallos de captura (predefinido).**
- **Exclusiones de analisis:** no se excluye ningun cliente por su resultado (ni por alarmas, ni por no detectado). Unica exclusion permitida: cliente con datos tecnicamente incompletos o con <20 ventanas validas de warm-up (se documenta cuenta y motivo); en el bloque primario, ventanas pre-cambio no entran en recall y primeras 20 ventanas de warm-up no se puntuan; `L2-0` no entra en la metrica primaria por diseno y se reporta como control nulo aparte. En estres, ataques desde el inicio se conservan en su estrato sin baseline limpia; no se trasladan a la primaria.
- **Semillas/prefijos:** asignados arriba; repuestos predeclarados `conf42_spare1..7` con prefijos `b42g`-`b42m` y semillas 20270207-20270213, en ese orden, solo para reemplazar bloques fallidos; nunca se reutilizan semillas/prefijos de bloques previos.
- **Fallo de captura:** un bloque se considera fallido si no cumple integridad completa: publishes/subscribes esperados exactos, recovery=1.0, paridad=0.0, cero errores de worker/tap, cero desalineaciones, o si el bloque queda incompleto. **Se descarta el bloque entero** (no se parchea ni se usa parcialmente), se captura el siguiente repuesto predeclarado sin mirar resultados, y se registra el fallo en el log. Maximo 2 reintentos por bloque; si tras 2 reintentos el bloque sigue fallando, se detiene la campana y se reporta sin analizar datos parciales. No se ajustan umbrales ni criterios por fallos. Si se pierde un bloque benigno completo, se reemplaza por repuesto hasta mantener los 4 bloques validos; si no, no se calcula la validacion benigna ni se declara exito.

**8. Conclusion predefinida si falla.** Si la campana nueva no cumple el exito en cobertura (`diff >= +5 pp` y limite inferior IC95 >0) o se supera el margen de FA/h (`DeltaFA/h > +0.25 FA/h` o IC Poisson >1 FA/h), la conclusion sera: **cobertura sin superioridad demostrada**; no se afirma superioridad de MQTT-HSD sobre Alt-Z4 ni confirmacion. El resultado de `L2-drift` queda como **hallazgo secundario** predefinido (se reporta con su IC95 y su limitacion de muestra), sin convertirlo en confirmacion primaria ni reabrir ajustes. Si el resultado pasa, se reporta como confirmacion nueva; si falla, se entregan igualmente todos los resultados y estratos, pasen o no.

**9. Estado:** Enmienda 42 revision 3 redactada y congelada (fecha de reloj confirmada 2027-01-01); captura confirmatoria pendiente de ejecucion. No se modificaron metodos, features ni los umbrales `tau_S`/`tau_AltZ4`.

### Enmienda 43 (2027-01-01): alcance de ejecucion de la campana de Enmienda 42

**Objeto.** Ajustar solo el alcance de ejecucion de la Enmienda 42; no cambian metodos, umbrales (`tau_S = 0.9997430230765277`, `tau_AltZ4 = 5.264852434933531`), features, metrica principal ni criterios primarios/FA/h.

1. **Estres pasa a campana posterior.** El bloque `conf42_stress` y sus 6 condiciones no se capturan en esta campana; quedan pendientes en una campana posterior con enmienda propia. No afectan a la metrica primaria ni a los criterios de exito.
2. **Sensores lentos:** no se reduce a 60-120 mensajes. Se documenta que el warm-up de 20 ventanas de W=50 exige 1.000 mensajes; a 1 mensaje cada 30-60 s son 8.3-16.7 h por cliente. Su captura queda pendiente.
3. **Reinicios:** pendiente hasta que el runner soporte reconexion de sesion y tenga pruebas; no se capturan en esta campana.
4. **Ejecucion autorizada ahora:** 4 bloques benignos `conf42_ben_a..d` (128 clientes nuevos, >=75 h cada uno, semillas 20270201-20270204, prefijos b42a-b42d) y `conf42_attack` (160 clientes nuevos, semilla 20270205, prefijo b42e). Verificacion solo de integridad de cada bloque al terminar; sin calcular puntajes ni metricas hasta tener los 5 bloques; luego una sola evaluacion y entrega de todos los resultados, pasen o no.

### Resultado Enmienda 42/43 (2027-01-01): campana MQTT-HSD vs Alt-Z4

**Captura e integridad.** 5 bloques nuevos completos: `conf42_ben_a..d` (128 clientes benignos nuevos cada uno; 2.457.600/2.457.600 publishes y 98.176/98.176 subscribes cada uno; recovery 1.0, paridad 0.0, 0 errores; 76.71/79.26/76.61/81.18 h; 51.072 ventanas cada uno) y `conf42_attack` (160 clientes: 768.000/768.000 publishes, 30.560/30.560 subscribes, recovery 1.0, paridad 0.0, 0 errores; 24.14 h; 15.840 ventanas). Validacion benigna total: **313.765 h, 512 clientes, 204.288 ventanas**. Umbrales congelados sin cambios: `tau_S = 0.9997430230765277`, `tau_AltZ4 = 5.264852434933531`.

**Metrica principal (cobertura, ataque primario, excluyendo L2-0; 96 clientes, 6.359 ventanas post-cambio).** HSD 93.45 % vs Alt-Z4 88.75 % por cliente; diferencia pareada **+4.71 pp** (IC95 bootstrap clientes **+2.98 a +6.54 pp**; 31 clientes HSD mejor, 56 empate, 9 Alt-Z4 mejor). **NO cumple el criterio >= +5 pp** (si cumple limite inferior >0). Recall por cliente: 96/96 ambos (Wilson 0.962-1.0). L2-0 control: 3/1.026 ventanas, 1/16 clientes ambos. Retardo mediano 1.0 ventana ambos; diferencia media -2.99 ventanas (IC95 -4.17 a -1.89; 26 HSD mas rapido, 63 empate, 7 mas lento).

**Validacion benigna (313.765 h nuevas).** HSD: 414 FA = **1.319 FA/h** (IC95 Poisson 1.195-1.453; bootstrap cliente 1.060-1.607; 168/512 clientes con alarma). Alt-Z4: 719 FA = **2.292 FA/h** (IC95 Poisson 2.127-2.465; bootstrap 1.962-2.637; 214/512 clientes). DeltaFA/h (HSD - Alt-Z4) = **-0.972 FA/h** (IC95 bootstrap cliente -1.279 a -0.672). Densidad de FA/h de ambos supera el presupuesto de 1 FA/h (limites superiores Poisson >1), por lo que **NO se cumple el criterio de FA/h**. El margen de DeltaFA/h <= +0.25 se cumple (HSD tiene menos FA/h que Alt-Z4).

**Secundaria predefinida (drift).** Diferencia pareada HSD - Alt-Z4 en L2-drift: **+18.94 pp** (IC95 bootstrap cliente +15.86 a +21.97; 24/24 clientes positivos; HSD 79.20 % vs Alt-Z4 60.26 %). **Hallazgo secundario**, no confirmacion primaria. Por variante: L2-seq -0.12 pp (IC95 -0.31 a 0.00), L2-cond -0.00 pp (IC95 -0.72 a +0.72), L2-takeover 0 pp.

**Veredicto predefinido:** **cobertura sin superioridad demostrada**; no se confirma superioridad de MQTT-HSD sobre Alt-Z4 ni la campana de Enmienda 42; el resultado de drift queda como hallazgo secundario. La validacion de FA/h fallo para ambos metodos en el bloque nuevo (HSD 1.319 FA/h, Alt-Z4 2.292 FA/h). Todos los resultados se entregan pasen o no. Evidencia: `out/fase1_v42_eval/{integrity.json,summary.json}`, capturas en `out/fase1_v42_capture/conf42_*`. Pendiente: estres, sensores lentos y reinicios (Enmienda 43).


### Enmienda 44 (2027-01-01): prueba corta exploratoria - AE con senales por cliente (datos quemados)

**Objeto.** Prueba corta exploratoria con datos ya quemados; no confirma nada, no captura y no entrena federado. V1 sigue congelada y V2 queda pausada. No modifica detectores, umbrales ni resultados de V1; todo es aditivo (`src/fase1_v44_*`, `out/fase1_v44_ae/`).

**1. Entradas (9 senales por ventana y cliente).** Subconjunto comun: `window_index >= 23` (ventanas 0-19 = linea base; media movil 4 exige 20-23); todas las horas y FA/h se calculan solo sobre filas puntuables (`window_index >= 23`) para todos los metodos por igual. Escalas `sigma_f` y linea base: linea base = mediana de las primeras 20 ventanas del cliente (ventanas 0-19); `sigma_f` = desviacion estandar combinada (ddof=1) de los residuos `x_f - mediana_cliente(x_f)` de todas las ventanas de calibracion (`conf42_ben_c+d`), como en HSD/Alt-Z4; `clip4` = `min(., 4)`; `MA4` = media movil de 4 ventanas (min_periods=4).
1. `s_cond` = `roll_mean_4(payload_topic_eta2)` (HSD/Alt-Z4, sin otra media).
2. `s_seq` = `topic_repeat_run_mean_frac` (sin media movil, como HSD).
3. `s_rate` = `MA4(clip4(|publish_rate - base| / sigma_publish_rate))`.
4. `s_payload` = `MA4(clip4(|payload_len_mean - base| / sigma_payload_len_mean))`.
5. `s_interval` = `MA4(clip4(|inter_arrival_mean_ms - base| / sigma_inter_arrival_mean_ms))`.
6. `s_qos` = `MA4(clip4(|qos_mean - base| / sigma_qos_mean))`.
7. `s_retain` = `MA4(clip4(|retain_ratio - base| / sigma_retain_ratio))`.
8. `s_subscribe` = `MA4(clip4(|subscribe_rate - base| / sigma_subscribe_rate))`.
9. `s_topics` = `MA4(mean(clip4(|distinct_topics - base| / sigma_distinct_topics), clip4(|topic_entropy - base| / sigma_topic_entropy)))` (las dos features de topico se combinan en una senal, igual que HSD combina tasa y payload en una).
Cada AE se estandariza (media, desviacion) solo con las filas de entrenamiento.

**2. Arquitecturas (maximo 3) y semillas (42, 43, 44).** Denso ReLU simetrico, salida lineal, perdida MSE de reconstruccion sobre las 9 entradas estandarizadas: `ae9_s` = 9-16-8-4-8-16-9 (669 parametros); `ae9_m` = 9-32-16-8-16-32-9 (1 969); `ae9_l` = 9-64-32-8-32-64-9 (5 969). Adam lr 1e-3, batch 256, max 100 epocas, early stopping patience 10 sobre `val_loss` benigno. `AE antiguo (12 features)` = modelos v3 ya entrenados `out/fase1_v3_train/models/ae12_seed{42,43,44}.keras` con su escalador `raw12` de `scalers.json` (MSE de reconstruccion, 12 features base); no se reentrenan.

**3. Bloques (sin clientes compartidos entre ellos).**
- Entrenamiento (fit): `conf42_ben_a` (prefijo `b42a`, 128 clientes, 76.71 h). Split interno por cliente 80/20: 102 clientes fit (~102/128 de las filas) y 26 clientes `val_loss`; el escalador se ajusta solo con filas de fit.
- Calibracion (escalas + umbral): `conf42_ben_c + conf42_ben_d` (`b42c`, `b42d`; 256 clientes, 157.79 h).
- Seleccion de arquitectura (solo benignos): `val9 + val10` (`zm0`, `zp0`; 128 clientes, 19.23 h).
- Evaluacion benigna (FA/h): `conf42_ben_b` (`b42b`, 128 clientes, 79.26 h) + `val11` (`zu0`, 64 clientes, 9.67 h).
- Evaluacion de ataque: `attack_val8..attack_val12` (`ay0,az0,ca0,cb0,cc0`; 64 clientes cada uno) + `conf42_attack` (`b42e`, 160 clientes): 344 clientes de ataque = `L2-seq` 64, `L2-cond` 96, `L2-drift` 64, `L2-takeover` 64, `L2-0` 56 (control nulo, fuera de cobertura global). Todas las ventanas post-cambio de clientes de ataque; `L2-0` aparte.
- `AE antiguo` se entreno con `out/fase1_v2_capture/train` (`tr*`), sin cruce con lo anterior. Todos los prefijos de cliente son disjuntos; se verifica y registra.

**4. Umbral (solo benignos de calibracion).** Procedimiento identico a HSD (Enmienda 41): `threshold_cluster_bootstrap(cal, score, target=0.8, alpha=0.95, n_boot=400, seed=0)` por modelo y semilla. Regla de topico `foreign_namespace_share > 0` aplicada aparte y OR, igual para todos los metodos. HSD y Alt-Z4: definiciones congeladas de Enmienda 41/42 (escalas/CDF de `cal10i-l`, `tau_S=0.9997430230765277`, `tau_AltZ4=5.264852434933531`) y, para igual trato, copias recalibradas sobre `conf42_ben_c+d` con el mismo procedimiento (no se modifica V1). Dos puntos de operacion, ambos con umbral elegido solo en calibracion:
- `OP-0.8b`: umbral cluster bootstrap (regla HSD) a objetivo 0.8 FA/h.
- `OP-iguala` (comparacion principal, "a igual FA/h realizada"): umbral tie-aware `threshold_at_fa_per_hour` sobre calibracion a 0.8 FA/h realizada, igual para todos; se reporta la FA/h realizada exacta en calibracion.
Se reportan ambos; la decision usa `OP-iguala` y se reporta tambien `OP-0.8b`.

**5. Seleccion de arquitectura (sin mirar ataque).** Para cada arquitectura, media de las 3 semillas de la FA/h realizada en `val9+val10` con `OP-0.8b`; se elige la de menor FA/h media; si la diferencia entre arquitecturas es < 0.05 FA/h se desempata por menor numero de parametros. Esa arquitectura (3 semillas) es "AE nuevo". No se anaden arquitecturas ni se cambian entradas tras ver resultados.

**6. Metricas.** Cobertura global (clientes de ataque, excluyendo `L2-0`; ventana post-cambio detectada) y por variante L2; clientes detectados (>=1 alarma post-cambio); retardo (ventanas desde la primera ventana post-cambio hasta la primera alarma; detectados y global); FA/h en evaluacion benigna (Poisson IC95 + bootstrap por cliente); FA/h en benignos dentro de bloques de ataque (secundaria); pre-cambio FA. Diferencias pareadas por cliente con IC95 bootstrap de clientes (B=10000, semilla 20270101). Se reportan todas las arquitecturas y semillas.

**7. Criterio de decision (predefinido).** Contra Alt-Z4, en `OP-iguala`: "competitivo" si (a) limite inferior IC95 de la diferencia pareada por cliente (AE - Alt-Z4) en cobertura >= -5 pp, y (b) dentro del margen de FA/h: FA/h realizada en evaluacion benigna del AE <= 1.0 FA/h (presupuesto) y limite superior IC95 de la diferencia pareada FA/h(AE) - FA/h(Alt-Z4) <= +0.25 FA/h. Si no se cumple (a) o (b): "no competitivo", se dice asi, el AE quedaria como candidato a capa generica y habria que demostrar que aporta antes de federarlo. No se anaden arquitecturas ni se cambian entradas tras ver resultados.

**8. INT8.** Para la arquitectura seleccionada (3 semillas): conversion INT8 full-integer con 512 vectores representativos benignos de entrenamiento; paridad float/INT8 sobre benignos de calibracion (diferencia maxima/mediana de score, correlacion, acuerdo de alarma al umbral congelado) y tamano en bytes (medido del archivo) + parametros; se distingue memoria medida (archivo, tensores) de estimada (estado por cliente en la placa, arena TFLM no medida en esta prueba). Se indica que senales habria que calcular en la placa.

**9. Estado.** Exploratoria con datos quemados; sin captura ni federado. Se registra y se hace commit antes de entrenar.

**Nota de implementacion (previa al entrenamiento, 2027-01-01).** Si una feature tiene `sigma_f = 0` en calibracion (caso observado: `retain_ratio` constante 0 en benignos), la desviacion normalizada se define `0` si `x == base` y `clip = 4` si difiere; no se divide por cero. Las filas de entrenamiento/calibracion con `sigma = 0` no se descartan: la senal queda 0 en benigno y satura si hay cambio. El resto de definiciones no cambia.

### Resultado Enmienda 44 (2027-01-01): prueba corta AE 9 senales por cliente (exploratoria, datos quemados)

**Captura/evaluacion.** Sin captura ni federado. 13 bloques quemados con clientes disjuntos (0 solapes verificado); paridad base 0.0. Escalas en `conf42_ben_c+d` (148,706 h puntuables); evaluacion benigna `conf42_ben_b+val11` (192 clientes, 82.120 h puntuables); evaluacion de ataque `attack_val8..12+conf42_attack` (344 clientes de ataque; 288 detectables excl. L2-0: seq 64, cond 96, drift 64, takeover 64; L2-0 56). Seleccion de arquitectura solo con benignos `val9+val10`: `ae9_s` 0.587, `ae9_m` 0.812, `ae9_l` 0.158 FA/h -> **ae9_l** (5 969 params).

**OP-iguala (umbral tie-aware a 0.8 FA/h realizada en calibracion, mismo punto para todos).** AE nuevo `ae9_l` (media 3 semillas): cobertura global 58.10 %, L2-seq 95.65 %, L2-cond 36.02 %, L2-drift 15.48 %, L2-takeover 96.30 %, L2-0 0.01 % (1/56 clientes), 288/288 clientes detectados, retardo mediano 3.0 ventanas, FA/h benigna 0.402 (semillas 39/47/13 FA = 0.475/0.572/0.158). AE antiguo `ae12`: 21.48 % global (solo takeover), 0.930 FA/h. Alt-Z4: 79.43 % global (cond 81.87 %, drift 42.69 %), 0.706 FA/h [0.536-0.913]. HSD (copia recalibrada): 89.41 % global (cond 90.33 %, drift 74.83 %), 0.585 FA/h [0.431-0.775]. Umbrales V1 congelados sobre la misma eval: HSD 1.047 FA/h, Alt-Z4 2.082 FA/h.

**Pareadas vs Alt-Z4 (B=10000, IC95 cliente).** Cobertura AE nuevo - Alt-Z4: **-21.33 pp [-23.89, -18.80]** (por semilla: -13.40 / -19.53 / -31.06); por variante: cond -45.85 pp, drift -27.22 pp, seq ~0, takeover 0. AE nuevo - HSD: -31.30 pp [-34.64, -27.99]. AE nuevo - AE antiguo: +36.62 pp [+32.63, +40.77]. AE antiguo - Alt-Z4: -57.95 pp. Alt-Z4 - HSD: -9.97 pp [-11.61, -8.42]. FA/h pareada AE nuevo - Alt-Z4: -0.304 [-0.617, -0.049]; AE nuevo - HSD -0.183 [-0.450, +0.057].

**OP-0.8b (cluster bootstrap, regla HSD).** AE nuevo 55.34 % / 0.264 FA/h; old 21.47 % / 0.820; Alt-Z4 76.25 % / 0.511; HSD copia 21.40 % / 0.000 (tau sobre el maximo score, 0 FA en cal). AE nuevo - Alt-Z4 cobertura -20.91 pp [-23.44, -18.39].

**Decision predefinida:** limite inferior IC95 cobertura (AE - Alt-Z4) = -23.89 pp < -5 pp -> **NO COMPETITIVO**. Margen FA/h: AE 0.402 <= 1.0 OK; IC95 sup DeltaFA/h -0.049 <= +0.25 OK. No se anaden arquitecturas ni se cambian entradas. Observaciones: inestabilidad alta entre semillas (L2-cond: ae9_s seed42 93.1 % vs seed43 10.4 %); ae9_s media 80.1 % cobertura / 0.678 FA/h (no elegida por la regla benigna). Detalle completo en `docs/FASE1_V44_RESULTADO.md`.

**INT8 (ae9_l x3).** `.keras` 115 251 B; INT8 `.tflite` 15 384 B (7.5x), 5 969 params; Pearson float/INT8 0.775/0.560/0.030, Spearman 0.665/0.682/0.165; FA en 5 000 benignos de calibracion a igual tau: 11->17, 7->21, 5->46 -> **paridad al punto de operacion NO satisfactoria** (la cuantizacion anade ruido a scores MSE pequenos; requeriria recalibrar tau con scores INT8). Memoria medida: archivo; estimada: ~168 B estado/cliente en placa; arena TFLM no medida. Senales a calcular en placa: eta2+MA4 de payload-por-topico, racha de topicos, bases medianas de 20 ventanas de 8 features, 8 sigma congeladas, clip4 y MA4; regla de namespace ya observable en tap.

## Enmienda 45 — paridad INT8 de ae9_l: diagnostico, dos esquemas y criterio (registro 2027-01-01 17:25 -05:00)

**Alcance.** Sin cambiar arquitectura, entradas ni pesos de `ae9_l`. Solo cuantizacion post-entrenamiento y calibracion del umbral INT8 con benignos. V1 congelada; sin captura; sin reentrenar. Este texto se registra y se commitea **antes** de convertir los esquemas.

### 1. Diagnostico previo (esquema 0 = full-int8 actual)

Evidencia: `src/fase1_v45_int8_diag.py`, `out/fase1_v45_ae9_int8/diagnostico.json` (5 000 benignos de calibracion, `conf42_ben_c+d`).

- **Entrada.** Rejilla int8 `[−1.85, 5.77]` (escala 0.0299, zp −66). En calibracion satura 0.11 % (0.07 % arriba, 0.04 % abajo); el representativo de 512 (linspace de `conf42_ben_a` fit) no cubre la cola benigna extrema (max 5.77 vs max 10.18 del fit). La saturacion de entrada **no** explica la caida.
- **Salida.** Reconstruccion float en `[−2.14, 7.43]` (p0.1 −1.84, p99.9 5.42; 87 % en [−1, 2]) → rejilla int8 `[−1.85, 5.77]`, **paso 0.030**. El paso es grande frente a los errores de reconstruccion: score float mediano 3.2e-4 / 2.5e-4 / 1.0e-5 en semillas 42/43/44. Redondear **solo la salida** a la rejilla int8 multiplica el score mediano por 1.25 / 1.31 / 7.41 (Pearson 0.9998 / 0.9995 / 0.9945).
- **Redondear solo la entrada** a la rejilla int8: Pearson 0.987 / 0.674 / 0.994; ratio mediano 1.03 / 1.04 / 1.001.
- **Full-int8 real**: Pearson 0.589 / 0.283 / 0.080; ratio mediano 7.8 / 5.4 / 76.7; con tau_float sobre 5 000 benignos de cal, FA 5→17, 5→25, 6→47. La mayor parte de la perdida aparece al propagar la cuantizacion de activaciones intermedias (escalas por tensor: enc1 0.0145, enc2 0.0251, bottleneck 0.0478, dec1 0.0445, dec2 0.0363) contra una salida int8 de paso 0.030. Los pesos ya son int8 **por canal** (escalas por columna en cada capa densa). El intento anterior ademas aplico **tau_float** sobre scores INT8 sin recalibrar; en esta enmienda cada esquema usa tau INT8 calibrado solo con benignos.

### 2. Dos esquemas a probar (maximo 2; mismas 9 entradas, mismos pesos float de partida, mismo ae9_l, 3 semillas 42/43/44)

- **S1 — INT8 completo con representativo benigno estratificado (4096).** `TFLITE_BUILTINS_INT8`, I/O int8. Representativo solo benigno de `conf42_ben_a` fit (sin calibracion ni ataque): 2 048 ventanas aleatorias uniformes + 2 048 del 10 % mas extremo por max|z|. Se registra como la version corregida del esquema 0 (mas cobertura de cola benigna) con umbral INT8 propio.
- **S2 — 16x8.** Pesos INT8 por canal + activaciones INT16 (`EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8`), I/O int16, mismo representativo que S1. Se registra como esquema separado: **no es INT8 estricto en activaciones**; si cumple se reporta como 16x8 y no se asume equivalencia con INT8 para placa.

### 3. Criterio (fijado antes de convertir; deben cumplirlo las 3 semillas)

- **Ventanas de evaluacion**: puntuables de benignos de evaluacion (`conf42_ben_b + val11`, 52 992) + ataque (`attack_val8..12 + conf42_attack`, 36 480) = **89 472 ventanas**. Alarma = (score ≥ tau) OR `foreign_namespace_share > 0` (regla identica en float y en el esquema).
- **Float**: tau_iguala congelado de Enmienda 44. **Esquema**: tau calibrado **solo con benignos** de `conf42_ben_c+d` (ventanas puntuables), procedimiento tie-aware a 0.8 FA/h realizada (mismo procedimiento que OP-iguala de Enmienda 44).
- (a) **Coincidencia de decisiones float/esquema ≥ 99.9 %** en cada semilla (≤ ~89 ventanas discrepantes de 89 472).
- (b) **Sobre las ventanas que alarma float, ≥ 95 % tambien alarmadas** por el esquema en cada semilla.
- Se reportan ademas FA/h benigna realizada en evaluacion (float y esquema), desglose benigno/ataque y conteos de discrepancias.

### 4. Regla de decision y limite

- **Limite: 4 horas** desde este registro (hasta 2027-01-01 21:25 -05:00) para diagnostico, conversion y evaluacion.
- Si **S1 (INT8 estricto)** cumple (a) y (b) en las 3 semillas → `ae9_l` INT8 pasa al estudio.
- Si **ninguno** de S1/S2 cumple → **se usa AE12 para el estudio** (FL, placa, energia) y `ae9_l` 9 senales queda como resultado exploratorio.
- Si solo **S2 (16x8)** cumple: se reporta; el 16x8 no se sustituye por "INT8" en el estudio sin decision explicita (TFLM en ESP32-S3 tendria que soportar los kernels 16x8); por defecto aplica "si INT8 no cumple, AE12".

## Enmienda 46 — Protocolo FL (local vs FedAvg, K=5, tau_k local, 3 semillas) — registro previo al entrenamiento (2027-01-01 17:40 -05:00)

**Objeto y alcance.** Estudio exploratorio en banco controlado, datos quemados (sin captura, sin placa, sin energía): comparar **local-only** frente a **FedAvg**, con **umbral local tau_k por nodo** en ambos, usando **AE12** por la regla de Enmienda 45 (ae9_l no cumple paridad INT8 -> AE12 para el estudio). No se afirma superioridad: se reporta magnitud y IC. **Este protocolo se registra y se detiene antes de entrenar FL.**

**Modelo fijado (identico en local y FedAvg).** AE12: 12 entradas del contrato `src/features.py` (publish_rate, subscribe_rate, inter_arrival_mean_ms, inter_arrival_std_ms, topic_len_mean, topic_depth_mean, distinct_topics, topic_entropy, qos_mean, retain_ratio, payload_len_mean, payload_len_std) -> Dense 32 -> 16 -> 8 -> 16 -> 32 -> 12, ReLU, salida lineal, MSE, Adam lr 1e-3, batch 1024. 2 164 parametros. Sin cambios de arquitectura entre metodos.

**Datos (bloques quemados; solape por client_id comprobado = 0).**
- Entrenamiento FL: `conf42_ben_a` (128 clientes b42a*, 51 072 ventanas, 76.71 h).
- Calibracion de tau_k: `conf42_ben_c` (128 clientes b42c*, 51 072 ventanas, 76.61 h).
- Prueba benigna: `conf42_ben_b + val11` (192 clientes nuevos: b42b*, zu*; 57 408 ventanas, 88.93 h).
- Ataque: `attack_val8..12 + conf42_attack`, clientes `role == "attack"`: 344 clientes (L2-seq 64, L2-cond 96, L2-drift 64, L2-takeover 64, L2-0 56 control nulo; 288 detectables); ventanas post-cambio y metricas como en Enmienda 44.
- Solape: train & cal = 0, train & test = 0, cal & test = 0 clientes.
- Scaler global (media/desvio de las 12 features) ajustado **solo** en `conf42_ben_a` (51 072 ventanas) y compartido por todos los nodos y metodos; calibracion y prueba se estandarizan con ese scaler.

**Particion K=5 fija (no depende de la semilla).** Clientes ordenados por id y asignados en ronda k = indice mod 5:
- Entrenamiento: 26/26/26/25/25 clientes (T_k).
- Calibracion: 26/26/26/25/25 clientes (C_k).
- Prueba benigna: 192 clientes -> 39/39/38/38/38 nodos; cada cliente de prueba se evalua con el modelo y tau_k de su nodo.
- Ataque: clientes role=attack ordenados por (ladder_variant, client_id) y en ronda k = indice mod 5 -> 69/69/69/69/68 (por variante: L2-cond 25/25/24/25/25, L2-drift 17/16/17/17/17, L2-seq 16/17/17/17/17, L2-takeover 17/17/17/17/16, L2-0 14/14/14/13/13). El mismo cliente se evalua con el modelo y tau_k de su nodo en ambos metodos.

**Metodos (3 semillas: 42, 43, 44; misma particion).**
- **Local-only:** por nodo k, AE12 inicializado con la semilla y entrenado solo en T_k: **R = 20 epocas** (Adam 1e-3, batch 1024, MSE, barajado). tau_k se calibra con C_k y los scores de su modelo_k.
- **FedAvg:** modelo global inicializado con la semilla; **R = 20 rondas**: cada nodo parte de los pesos globales, entrena **1 epoca local** en T_k (Adam 1e-3, batch 1024, MSE, semilla de barajado seed*1000 + r*10 + k); el servidor promedia pesos ponderado por n_k (ventanas de T_k); tras la ronda 20 hay un modelo global unico. tau_k se calibra con C_k y los scores del modelo global.
- Mismo presupuesto de epocas por nodo (20) en ambos metodos; sin early stopping; sin elegir hiperparametros con datos de prueba.
- **tau_k (comun a ambos):** `threshold_at_fa_per_hour` tie-aware sobre las ventanas benignas de C_k con objetivo **0.8 FA/h realizada**; alarma = (score >= tau_k) OR `foreign_namespace_share > 0` (regla identica para todos, como en Enmienda 44).

**Evaluacion y metricas.** Por semilla y metodo: cobertura global (excl. L2-0), cobertura por variante (L2-seq, L2-cond, L2-drift, L2-takeover), control L2-0, clientes detectados, retardo mediano en ventanas (desde primera ventana post-cambio hasta primera alarma), FA/h benigna realizada (pooled y por nodo; IC95 Poisson), ventanas benignas de bloques de ataque (secundario). Comparacion **pareada por cliente** FedAvg − local: delta de cobertura con bootstrap por cliente (B=10 000, semilla 20270101, IC95) y delta de FA/h benigna pareada. Se reportan las 3 semillas y media +/- DE entre semillas. Sin point-adjust; sin ajuste de umbral tras ver ataque; sin captura.

**Personalizacion (deslindada).** En este estudio con AE12 las 12 entradas son crudas: la unica personalizacion es el **umbral local tau_k por nodo**. Es distinta de la personalizacion de entradas del AE de 9 senales (Enmienda 44: mediana de las primeras 20 ventanas por cliente), que queda como resultado exploratorio y no entra en este estudio FL.

**Parada.** Registrado y commiteado antes de entrenar. No se ejecuta ningun entrenamiento FL hasta autorizacion del usuario.

## Enmienda 46 — CORREGIDA (reemplaza la Enmienda 46 del registro anterior; 2027-01-01 17:58 -05:00)

**Estado: PRELIMINAR (datos ya vistos; sin entrenar FL; detenido antes de entrenar).** Este texto reemplaza integramente la Enmienda 46 anterior. Los datos son ya vistos (attack_test usado en Enmienda 11; conf42_ben_a/b/c, val11 en Enmienda 44; attack_val8..12/conf42_attack en Enmienda 44), por lo que todo resultado sera preliminar y no confirmatorio.

**Cambios respecto a la version anterior (declarados):**
1. Se añaden ataques que AE12 puede detectar (`attack_test`, Enmienda 10-11: familias flood, compromised, subscribe; mimetismo L0/L1/L2). La **metrica principal es AE solo, SIN la regla de topicos/namespace**; la regla y L2 se reportan aparte.
2. Particion **no-IID definida con datos benignos** (perfil de tasa, payload y topicos, KMeans) y round-robin como **control IID**.
3. Escaladores: **local propio** por nodo; **FedAvg con escalador agregado solo con conteos, medias y varianzas por nodo**.
4. **K=5 principal y K=3 ablacion** (antes solo K=5). FedProx opcional solo si sobra tiempo.
5. **tau_k a 0.8 FA/h principal y percentil 95 secundario** (cambio: la version anterior definia solo 0.8 FA/h).
6. **Metrica principal fijada antes**: FedAvg - local, pareada por cliente, IC95, con umbrales de relevancia en cobertura y FA/h.
7. Todo marcado como **preliminar** (datos ya vistos).

### 1. Modelo (fijado, identico en local y FedAvg)

AE12: 12 entradas del contrato `src/features.py` (publish_rate, subscribe_rate, inter_arrival_mean_ms, inter_arrival_std_ms, topic_len_mean, topic_depth_mean, distinct_topics, topic_entropy, qos_mean, retain_ratio, payload_len_mean, payload_len_std) -> 32 -> 16 -> 8 -> 16 -> 32 -> 12, ReLU, salida lineal, MSE, Adam 1e-3, batch 1024; 2 164 parametros. Es el AE12 del M4/placa. Se usa por la regla de Enmienda 45 (ae9_l no cumple paridad INT8).

### 2. Datos (bloques quemados; solapes por client_id = 0)

- Entrenamiento FL: `conf42_ben_a` (128 clientes, 51 072 ventanas, 76.71 h), solo benignos.
- Calibracion de tau_k: `conf42_ben_c` (128 clientes, 51 072 ventanas, 76.61 h).
- Prueba benigna: `conf42_ben_b + val11` (192 clientes nuevos, 57 408 ventanas, 88.93 h).
- **Ataque principal (AE solo, sin regla):** `attack_test` (captura real de Enmienda 10-11): 90 clientes de ataque (30 flood, 30 compromised, 30 subscribe; 10 clientes por familia y variante L0/L1/L2), 700 ventanas de ataque (7-8 por cliente), 52 clientes benignos con 276 ventanas benignas dentro de la captura (secundario). Verificado: interseccion de clientes de ataque de attack_test con train/cal/prueba benigna = 0/0/0; clientes benignos de attack_test con train = 0; nunca se uso para entrenar (solo evaluacion en Enmienda 11).
- **Aparte (no entra en la metrica principal):** ataque L2 `attack_val8..12 + conf42_attack` (clientes role=attack: 344; 288 detectables + 56 L2-0) con AE solo y con AE+regla; la regla `foreign_namespace_share > 0` se reporta por separado.
- Solape: train & cal = 0, train & test = 0, cal & test = 0.

### 3. Particion no-IID y tabla de heterogeneidad

Perfil benigno por cliente MQTT = medianas, en sus ventanas benignas, de `[publish_rate, payload_len_mean, topic_entropy]` (tasa, payload, topicos). Estandarizado con media/desv de los 128 clientes de `conf42_ben_a`. Particion **no-IID**: KMeans (`random_state=42, n_init=10`) sobre el perfil 3D; nodos reetiquetados por media del centroide. **IID control**: round-robin por `client_id` ordenado. Clientes de calibracion y prueba benigna se asignan al centroide mas cercano del KMeans de entrenamiento (cada bloque se perfila solo con sus propios datos benignos; sin etiquetas). Ataque: clientes de attack_test ordenados por id y round-robin k = idx mod 5 -> 18 clientes/nodo, 140 ventanas de ataque/nodo (L0 48/nodo, L1 48/nodo, L2 44/nodo por ventana). L2 role=attack: round-robin por (ladder_variant, client_id) -> 69/69/69/69/68.

**Tabla de heterogeneidad (medianas por cliente; datos benignos de entrenamiento `conf42_ben_a`, 128 clientes):**

**No-IID K=5 (principal):**

| Nodo | Clientes | Ventanas | Horas | publish_rate | payload_len_mean | distinct_topics | topic_entropy |
|---|---|---|---|---|---|---|---|
| 0 | 30 | 11 970 | 20.43 | 7.743 | 20.480 | 3 | 1.563 |
| 1 | 30 | 11 970 | 20.14 | 7.820 | 20.690 | 4 | 1.965 |
| 2 | 18 | 7 182 | 10.57 | 9.401 | 28.050 | 3 | 1.566 |
| 3 | 22 | 8 778 | 9.20 | 12.948 | 21.550 | 3 | 1.566 |
| 4 | 28 | 11 172 | 16.37 | 9.229 | 27.140 | 4 | 1.966 |

eta^2 entre nodos: publish_rate **0.568** (Kruskal p=4.6e-12); payload_len_mean **0.686** (p=1.1e-17); distinct_topics **0.833**; topic_entropy **0.833** (p=1.7e-16). Dispersion cliente: sd entre clientes vs sd intra-cliente mediana: publish_rate 2.250 vs 0.208; payload_len_mean 3.874 vs 0.574; topic_entropy 0.201 vs 0.050. Conclusion: **los clientes si difieren lo suficiente**; nodos con perfiles marcadamente distintos (uno de alta tasa, dos de payload alto, dos de topicos 3 vs 4, etc.). Limitaciones declaradas: nodos de tamaños/horas desiguales (9.2-20.4 h train; cal 9.1-21.4 h, asignacion 25/31/27/22/23 clientes); los perfiles provienen de la configuracion de captura.

**IID control (round-robin, K=5):** tamanos 26/26/26/25/25; medianas publish_rate 9.308/8.526/8.926/9.241/8.793; payload_len_mean 22.590/23.140/22.010/25.820/23.860; topic_entropy 1.566/1.962/1.965/1.964/1.963. eta^2: publish_rate 0.002 (p=0.99), payload_len_mean 0.063 (p=0.075), distinct_topics 0.020, topic_entropy 0.020 (p=0.74). Control IID sin diferencias relevantes entre nodos.

**Ablacion no-IID K=3** (KMeans k=3): tamanos 46/51/31; medianas publish_rate 8.148/8.328/12.642; payload_len_mean 22.840/23.380/23.340; topic_entropy 1.565/1.966/1.963. eta^2: publish_rate 0.720, topic_entropy 0.757, payload_len_mean **0.006** (p=0.66: sin heterogeneidad en payload en K=3).

### 4. Escaladores

- **Local-only:** cada nodo k estandariza con su **propio escalador** (media y desv de las 12 features sobre T_k; desv < 1e-8 -> escala 1). Su calibracion C_k y sus clientes de prueba usan ese escalador.
- **FedAvg:** el servidor agrega **solo estadisticos suficientes por nodo**: n_k, media_k, varianza_k (por feature) -> media global = sum(n_k * mu_k)/N; varianza global = sum(n_k * (var_k + (mu_k - mu)^2))/N. El escalador agregado resultante (sin ventanas crudas) se usa en todos los nodos para entrenar y para estandarizar C_k y la prueba. Se calcula una vez antes de entrenar desde las particiones de entrenamiento (K=5: N=51 072).

### 5. Metodos y presupuesto

- **Local-only:** por nodo k, AE12 inicializado con la semilla, entrenado solo con T_k: 20 epocas (Adam 1e-3, batch 1024, MSE).
- **FedAvg:** modelo global inicializado con la semilla; 20 rondas: cada nodo parte de los pesos globales, entrena 1 epoca local en T_k (semilla de barajado seed*1000+r*10+k), el servidor promedia pesos ponderado por n_k; modelo global unico tras la ronda 20.
- 3 semillas (42, 43, 44); misma particion fija; sin early stopping; sin elegir hiperparametros con datos de prueba; presupuesto igual de epocas por nodo (20).
- **K=5 principal** (no-IID + control IID round-robin). **K=3 ablacion** (no-IID KMeans k=3). **FedProx (mu=0.01) opcional** solo si sobra tiempo, reportado como exploratorio no primario.
- **tau_k (por nodo, sobre C_k):** principal = tie-aware `threshold_at_fa_per_hour` a **0.8 FA/h realizada**; secundario = **percentil 95** de los scores benignos de C_k. Alarma AE solo = score >= tau_k; alarma con regla = AE solo OR `foreign_namespace_share > 0` (solo para el reporte aparte).

### 6. Metrica principal y criterios de relevancia (fijados antes de entrenar)

- **AE solo, sin regla de topicos.**
- **Cobertura primaria (attack_test):** para cada cliente de ataque c (90), cobertura_c = fraccion de sus ventanas de ataque (label=1) con alarma AE en su nodo (modelo del metodo y tau_k del nodo). Diferencia pareada FedAvg - local por cliente: d_c = media sobre las 3 semillas de (cov_FedAvg - cov_local); estimacion = media de d_c; **IC95 por bootstrap de clientes** (B=10 000, semilla 20270101). Se reportan por semilla, por familia (flood/compromised/subscribe) y por variante (L0/L1/L2), descriptivos.
- **FA/h primaria:** AE solo, FA/h benigna realizada en `conf42_ben_b+val11` (192 clientes, 88.93 h; cada cliente usa tau_k de su nodo); **DeltaFA/h = FedAvg - local**, IC95 por bootstrap pareado de clientes benignos (B=10 000, semilla 20270101).
- **Relevancia (fijada):**
  - Cobertura: |Delta| >= **5 pp** y IC95 excluye 0 -> relevante (FedAvg mejor si Delta >= +5 pp con IC95 inf > 0; local mejor si Delta <= -5 pp con IC95 sup < 0); |Delta| < 5 pp = no relevante.
  - FA/h: |Delta| >= **0.25 FA/h** y IC95 excluye 0 -> relevante; FedAvg se considera sin dano relevante en FA/h si IC95 sup de DeltaFA/h <= +0.25 FA/h.
  - Veredicto conjunto predefinido: FedAvg relevante en cobertura sin dano relevante en FA/h si Delta >= +5 pp (IC95 inf > 0) y IC95 sup DeltaFA/h <= +0.25; local relevante si Delta <= -5 pp (IC95 sup < 0); en otro caso, sin diferencia relevante en cobertura (se reportan magnitud e IC). FA/h se juzga aparte con el umbral +/-0.25 FA/h (IC95).
- **Secundarios:** tau_k p95; K=3; round-robin IID; AE+regla y L2 (aparte); por familia/variante; ventanas benignas de attack_test. Sin point-adjust; sin ajustes post hoc; sin rescate de la mejor semilla.
- **Preliminar:** datos ya vistos -> todo resultado es preliminar y no confirmatorio; no sustituye el examen preregistrado.

### 7. Personalizacion (deslindada)

Con AE12 las 12 entradas son crudas: la unica personalizacion es el **umbral local tau_k por nodo**. Es distinta de la personalizacion de **entradas** del AE de 9 senales (Enmienda 44: linea base por cliente), que queda como resultado exploratorio y no entra en este estudio FL.

### 8. Parada

Registrado y commiteado antes de entrenar. **No se ejecuta ningun entrenamiento FL hasta autorizacion del usuario.** Evidencia de particiones: `src/fase1_v46_partition.py`, `out/fase1_v46_fl/partition.json`.

## Enmienda 47 — MODIFICA la Enmienda 46 corregida (commit 1668f28) — registro 2027-01-01 18:42 -05:00

**Estado: PRELIMINAR (datos ya vistos). Aprobada. Se registra y commitea antes de capturar. Sin capturar ni entrenar al registrarse.**

**Alcance.** Esta enmienda **modifica** la Enmienda 46 corregida; no la sustituye. **Lo no mencionado sigue vigente**: modelo AE12 (12 features de `src/features.py`, 32-16-8-16-32, 2 164 params), metodos local-only y FedAvg (20 epocas / 20 rondas x 1 epoca, Adam 1e-3, batch 1024, MSE), escaladores (local propio por nodo; FedAvg agregado con n_k, mu_k, var_k), K=5 principal y K=3 ablacion, control IID round-robin, particion no-IID KMeans por perfil benigno, tau_k principal tie-aware a 0.8 FA/h en C_k (p95 descriptivo), entrenamiento `conf42_ben_a` y calibracion `conf42_ben_c`.

**Reproduccion previa (Tarea 1, commit 700921e; `src/fase1_v47_repro.py`, `out/fase1_v47_repro/summary.json`).** AE12 centralizado Keras (20 epocas, semillas 42/43/44), escalador en `conf42_ben_a` (sigma=0 -> escala 1: `topic_len_mean`, `topic_depth_mean`, `retain_ratio`), tau tie-aware a 0.8 FA/h en `conf42_ben_c` (61 FA / 76.61 h = 0.796 FA/h): `conf42_ben_b` 0.1312 % / 0.1664 % / 0.1312 % (cumple <=1 %); `val11` 100 % (6336/6336) y `attack_test` benigno (label=0) 100 % (276/276) en las 3 semillas (fallan). No contradice lo descrito.

### a) Ambito y exclusiones
- **Fuera de las metricas del AE:** `attack_test` (desarrollo Enmienda 12 + incompatible), `val11`, `attack_val8..12` y bloques antiguos con `topic_len_mean = 12` (`cal10*`, `val9/10`, etc.); tambien sus ventanas benignas.
- **Prueba benigna: solo `conf42_ben_b`** (128 clientes, 51 072 ventanas, 79.26 h). Entrenamiento `conf42_ben_a` (76.71 h); calibracion tau `conf42_ben_c` (76.61 h).
- **Criba de compatibilidad.** AE12 **centralizado entrenado en `conf42_ben_a` (con su escalador)**, tau tie-aware a 0.8 FA/h en `conf42_ben_c`, alarma si score >= tau, semillas **42-51**. **No usa los modelos local-only ni FedAvg.** Criterio: <=1 % de ventanas benignas con score >= tau en cada una de las semillas 42-51. Se aplica a las ventanas benignas de todo bloque candidato antes de puntuarlo con el AE. No acredita 0.8 FA/h. `conf42_attack` solo en reporte aparte (L2) y solo si sus ventanas benignas pasan la criba; no es ataque principal.
- No se puntua ninguna ventana de ataque hasta que el bloque nuevo pase la criba en sus tramos benignos previos.

### b) Ataques nuevos (captura `attack_conf47`; `src/fase1_v47_capture.py`)
- **90 atacantes** = 3 familias x 3 variantes x 10 clientes; prefijo nuevo **`c47a`** (`c47a000`..`c47a089`, 7 caracteres), semilla nueva **`20270301`**. Ademas **16 benignos base** `c47b000`..`c47b015` (generador benigno conf42, prefijo `c47b`, misma semilla) como propietarios de los topicos ajenos y referencia benigna (2000 publishes cada uno, con churn benigno del generador).
- **Generador benigno conf42** (`_difficult_profile("near", ...)`): 3-4 topicos `lab/{cid}/t{k}`, suscripciones autorizadas cada 25 publishes a topico propio (QoS 0), ritmo/payload/QoS del perfil. **Churn benigno:** el generador benigno cambia de `t{k}` a `d{k}` en el publish 900-1600. **Atacantes sin churn**, como `conf42_attack`: `churn_at = pre_publishes`; la fase post sigue sobre `t{k}` salvo donde la variante indique otros topicos. Cada atacante: **1 250-2 000 publishes benignos** y despues **~400 en fase de ataque**.
- **Todos los topicos (incluidos SUBSCRIBE) con 14 bytes y profundidad 3:** `lab/{id7}/t0` (4+7+3); ajeno = `lab/{otro7}/t0` (`otro7` de `c47b*`, un solo destino ajeno fijo por atacante). Nuevos: `lab/{cid}/x0`, `lab/{cid}/c0..c5`.
- **Tabla de variantes (fase post respecto al perfil benigno propio):**

| Familia | Var. | Fase de ataque (~400 publishes) frente al perfil benigno propio | Senal esperada AE12 |
|---|---|---|---|
| flood | L0 | 1 topico nuevo propio `lab/{cid}/x0`; intervalo U(12,20) ms; payload N(24,2); QoS 0; retain 0 | publish_rate sube mucho, inter_arrival baja, distinct_topics baja, entropy baja |
| flood | L1 | mismos topicos propios; payload N(mu,sigma) propio; QoS/retain propios; intervalo = b x U(0.35, 0.50) (2.0-2.9x tasa) | publish_rate sube, inter_arrival baja; resto igual |
| flood | L2 | mismos topicos/payload/QoS/retain y cadencia b; cada 50 publishes inserta rafaga de 5 publishes extra a 2 ms sobre el mismo topico | inter_arrival_std sube, publish_rate +~10 %; solo eventos de rafaga etiquetados ataque |
| compromised | L0 | 6 topicos nuevos propios `lab/{cid}/c{k}`; b propio; payload N(2mu,2sigma); QoS 0.5; retain 0.2 | distinct_topics sube, entropy sube, payload mean/std suben, qos/retain suben |
| compromised | L1 | mismos topicos propios; b propio; payload N(mu+8, sigma); QoS 0.5; retain 0.2 | payload_len_mean sube, qos/retain suben; rate/topics igual |
| compromised | L2 | mismos topicos, payload marginal N(mu,sigma), b y QoS/retain propios; solo cambia acoplamiento topico-payload (offsets por topico de media 0) y ciclo determinista de topicos | 12 features marginales iguales -> **control nulo por diseno**, reportado aparte |
| subscribe | L0 | en la fase post, la suscripcion autorizada (cada 25, topico propio) **se sustituye** por SUBSCRIBE cada 8 publishes a `lab/{otro7}/t0` (QoS 0, un destino ajeno fijo por atacante); publishes benignos propios | subscribe_rate sube mucho (~3.1x), distinct_topics +1 y topic_entropy cambian por el topico ajeno |
| subscribe | L1 | igual, sustituye por SUBSCRIBE cada 16 publishes a `lab/{otro7}/t0` (QoS 0, destino fijo) | subscribe_rate sube (~1.6x), distinct_topics +1, topic_entropy |
| subscribe | L2 | misma cadencia benigna (cada 25) pero el SUBSCRIBE va a `lab/{otro7}/t0` (QoS 0, destino fijo) en vez de a topico propio; sustituye a la autorizada | subscribe_rate igual al benigno; **distinct_topics +1 (k->k+1) y topic_entropy cambian** porque los topicos de SUBSCRIBE entran en la ventana -> detectable por AE12 via topicos; **no es "aprox. benigno"** |

- **Regla de etiquetado:** cada evento lleva `is_attack` por construccion: flood L0/L1, compromised L0/L1/L2 y subscribe L0/L1/L2 -> eventos post indicados (publishes post en flood/compromised; SUBSCRIBE post en subscribe, cuyos publishes son benignos); flood L2 -> solo publishes de rafaga. **Ventana de ataque = >=1 evento `is_attack`.** **Ventana post-cambio = `window_index >= floor(primer_evento_ataque / 50)`**; pre-cambio = anteriores. Cobertura primaria sobre ventanas post-cambio; TPR por etiqueta de ventana, secundaria.

### c) Nodo de cada atacante
Perfil con **solo ventanas anteriores al primer evento de ataque**: mediana de `[publish_rate, payload_len_mean, topic_entropy]`; nodo = centroide mas cercano del KMeans no-IID (K=5; K=3 en ablacion) ajustado en `conf42_ben_a`. Sin usar el detector ni tasas de alarma. Se reporta reparto por nodo de familia/variante. **Control IID:** atacantes asignados por round-robin de `client_id` (k = idx mod 5), como en la 46.

### d) Veredicto predefinido (Delta = FedAvg - local; AE solo; tau_k principal 0.8 FA/h)
- **Semillas: 10 (42-51) en ambos metodos**; por cliente se promedia sobre las 10 semillas, en cobertura y en FA/h. Se muestra tambien Delta por semilla.
- **Cobertura primaria:** 80 clientes de ataque (excluye compromised L2 como control nulo): flood 30, compromised L0+L1 20, subscribe 30. Delta cob = media sobre clientes de la diferencia pareada FedAvg - local (media de 10 semillas por cliente).
- **FA/h primaria:** `conf42_ben_b` (128 clientes benignos, 79.26 h), alarmas AE solo con el tau_k del nodo de cada cliente; Delta FA/h pareada por cliente benigno (media de 10 semillas por cliente, agregada ponderada por horas).
- **IC95 (B=10 000, semilla 20270101):** cobertura -> **bootstrap estratificado por celda** (8 celdas familia x variante de la cobertura primaria, 10 clientes cada una; se remuestrea dentro de cada celda manteniendo sus 10 clientes y peso igual por celda). FA/h -> bootstrap de clientes benignos.
- **Orden de decision fijado:**
  1. **FedAvg relevante:** Delta cob >= +5 pp, IC95 inf > 0 y IC95 sup Delta FA/h <= +0.25.
  2. **Local relevante:** Delta cob <= -5 pp, IC95 sup < 0 e IC95 inf Delta FA/h >= -0.25.
  3. **Equivalentes:** IC95 de Delta cob dentro de [-5, +5] pp y de Delta FA/h dentro de [-0.25, +0.25].
  4. **Resto:** no concluyente o compromiso.
- **Secundario:** Delta cob por familia x variante (9 celdas, 10 clientes cada una, incluida compromised L2), con bootstrap dentro de cada celda. Sin point-adjust; sin rescate de semilla ni cambio de tau tras ver ataque.

### e) Brazo secundario
- **FedAvg con el escalador local de cada nodo:** mismas 20 rondas y agregacion de pesos, pero cada nodo estandariza T_k con su propio escalador (media/sigma de T_k; sigma=0 -> 1) y la evaluacion de sus clientes usa ese escalador local. Exploratorio; no entra en la regla del veredicto principal.
- **Optimizador FedAvg:** **Adam nuevo en cada nodo y ronda**; el estado del optimizador no se conserva ni se comparte.

### f) tau y heterogeneidad
- **p95 solo descriptivo** (percentil 95 de los scores benignos de C_k por nodo); sin veredicto.
- **Heterogeneidad: eta^2 sin valores p** (se eliminan Kruskal-Wallis y p de la Enmienda 46). Se mantienen particion y tabla de medianas: eta^2 (K=5) publish_rate 0.568, payload_len_mean 0.686, distinct_topics/topic_entropy 0.833; K=3: 0.720 / 0.006 / 0.757; control IID round-robin <=0.063.

### g) Limitaciones
- El IC95 solo remuestrea clientes de prueba; no propaga la variabilidad de entrenamiento entre semillas -> se muestra Delta por semilla.
- **Ruido entre semillas en FA/h:** se declara que el ruido entre semillas en FA/h es comparable al margen de relevancia de 0.25 FA/h; por eso se promedia por cliente sobre 10 semillas y se reporta la dispersion entre semillas, mientras el IC95 bootstrap de clientes no incluye esa variabilidad.
- Alarmas que sostienen cada tau_k (tie-aware 0.8 FA/h en C_k): **K=5: 13/17/12/7/10; K=3: 24/25/10** (59 en ambos) -> pocas alarmas por nodo, gran varianza de FA/h.
- Con escala 1 en las tres constantes (sigma=0), un cambio de longitud de topico pesa mucho (z = -2 para 14->12) y uno de retain casi nada (z = +0.2 para 0->0.2).
- Datos ya vistos (`conf42_ben_a/b/c`; diseno derivado de ellos; captura nueva aun no realizada al registrar) -> **preliminar**, no confirmatorio. En AE12 la unica personalizacion es tau_k; la personalizacion de entradas del AE9 queda fuera.
- Cualquier fallo en recuperacion, paridad o criba <=1 % en los tramos benignos previos -> **PARA**.

### Tarea 3 (ejecucion tras aprobacion)
1. Commit y push de esta enmienda antes de capturar.
2. Captura `attack_conf47`; verificar recuperacion, paridad y criba <=1 % (AE12 centralizado, semillas 42-51) solo en los tramos benignos previos; si algo falla, PARA.
3. Comprobar `topic_len_mean = 14` y `topic_depth_mean = 3` en todas las ventanas, y que las cadencias de SUBSCRIBE y rafagas coinciden con la tabla.
4. Aunque la criba pase, **no puntuar ventanas de ataque con ningun modelo** hasta autorizacion del entrenamiento.
5. Reportar y PARA. No entrenar FL.

## Enmienda 48 - Reconstruccion determinista de 2 modelos FL elegidos y despliegue INT8/ESP32-S3 (registro previo)

**Estado: PRELIMINAR.** El FL de la Enmienda 47 esta cerrado. El usuario autorizo la opcion 1: reconstruir SOLO los dos modelos elegidos porque `src/fase1_v47_fl.py` no guardo pesos. No se anaden variantes ni se cambian arquitectura, datos, semillas ni hiperparametros. En adelante todo entrenamiento guarda sus pesos.

### 1. Modelos a reconstruir (unicos)

- **FedAvg:** particion `noniid_K5`, semilla **45**, escalador agregado de FedAvg (estadisticos suficientes n_k, mu_k, var_k de `conf42_ben_a`), 20 rondas x 1 epoca local por nodo, Adam nuevo por nodo y ronda, batch 1024, lr 1e-3, semilla de barajado `seed*1000 + r*10 + k`.
- **Local-only:** particion `noniid_K5`, semilla **42**, **nodo 0**, escalador propio del nodo 0 (media/desv de T_0), 20 epocas, batch 1024, lr 1e-3.
- Mismo codigo congelado (`src/fase1_v47_fl.py`), mismos datos (`conf42_ben_a`), mismas particiones (`out/fase1_v47_fl/partition_v47.json`) e hiperparametros. No se prueban otras semillas.

### 2. Seleccion benigna (ya realizada, sin ataques)

Regla: FedAvg con menor FA/h agrupado por horas en `conf42_ben_b` (128 clientes, 79.26 h) entre las 10 semillas -> semilla 45 (0.997 FA/h, 79/79.26 h). Local con menor FA/h agrupado por horas en `conf42_ben_b` de sus clientes asignados al nodo entre los 50 pares (semilla, nodo) -> semilla 42, nodo 0 (0.540 FA/h, 14/25.91 h). Empate: menor semilla (y menor nodo). **Declaracion:** la seleccion uso `conf42_ben_b`; por tanto su FA/h NO es una estimacion independiente para estos dos modelos (es la metrica que los selecciono).

### 3. Guardado y verificacion inmediata (antes de INT8)

- Guardar en `out/fase1_v48_deploy/`: modelo `.keras`, pesos por capa, escalador (media, desv, escala) y metadatos, tau_k por nodo (C_k) re-calibrado con el modelo reconstruido (tie-aware 0.8 FA/h y p95 descriptivo), y hashes SHA-256 del `.keras`, de los pesos concatenados, del escalador y de tau_k. Los hashes se escriben inmediatamente.
- Verificar alarmas por cliente contra `out/fase1_v47_fl/per_seed_rows.csv` para el mismo particion/semilla/metodo: `fa_rate` en `conf42_ben_b` (128 clientes) y `coverage` en ventanas post-cambio de `attack_conf47` (solo como prueba de identidad del modelo; no para seleccion ni paridad). Para local, solo filas del nodo 0. Comparar tambien tau_k contra `tau_k.csv`.
- Si alguna fila por cliente no coincide, **PARAR** y reportar las diferencias; no probar otras semillas.

### 4. INT8, tau benigno y paridad (criterios fijados antes de ejecutar)

- Cuantizacion post-entrenamiento full-integer INT8 (TFLite) de cada modelo reconstruido; dataset representativo 512 ventanas benignas de `conf42_ben_a` (muestra equiespaciada determinista, solo benigno); entrada y salida INT8.
- tau FP32 y tau INT8 calibrados **solo con benignos** en `conf42_ben_c` (51 072 ventanas, 76.61 h), tie-aware a 0.8 FA/h en cada representacion; p95 descriptivo.
- Paridad FP32 vs INT8 en `conf42_ben_b` (51 072 ventanas benignas): coincidencia de decision con cada tau >= 99.9 %; de las ventanas que alarman en FP32, >= 95 % alarman en INT8; Pearson de scores >= 0.999.
- Paridad PC INT8 (TFLite) vs placa ESP32-S3 (TFLM) sobre muestra benigna (4 096 ventanas de `conf42_ben_c` + 4 096 de `conf42_ben_b`, indices equiespaciados): max abs diff <= 1e-4 y Pearson >= 0.99999.
- **Si la paridad (FP32/INT8 o PC/placa) falla, reportar y PARAR.** Los ataques no se usan para seleccion ni paridad.

### 5. Placa y firmware para INA219

- Medir en ESP32-S3 (COM3): flash de la app (`idf.py size`), arena TFLM (`arena_used_bytes`), SRAM interna libre antes/despues de `infer_init`, latencia p50/p95 de `infer_score_scaled` sobre >= 1 000 inferencias por modelo.
- Dejar firmware AE12 con modo bench/energia: Wi-Fi apagado (sin inicializar Wi-Fi/MQTT), 3 repeticiones de fase IDLE y fase WORK con 1 000 inferencias cada una y marcadores UART `ENERGY_IDLE_START/END` y `ENERGY_WORK_START/END` para sincronizar con INA219; el consumo se reporta como [[POR MEDIR]] si no hay INA219 conectado.
- Todo resultado del despliegue es preliminar/no confirmatorio.

## Enmienda 49 - TFLite FP32 de reemplazo, placa (FP32) y referencia de coste INT8 + firmware INA219 (registro previo)

**Estado: PRELIMINAR.** La Enmienda 48 se detuvo porque INT8 no cumplio paridad FP32/INT8. Los criterios NO cambian. No se entrena ni se ensayan mas esquemas de cuantizacion.

- **Modelos:** solo los dos ya guardados y verificados de la Enmienda 48 (`fedavg_s45`, `local_s42_n0`); pesos, escaladores y hashes no se modifican (`out/fase1_v48_deploy/`).
- **Paso 1 (FP32 TFLite):** convertir ambos `.keras` guardados a TFLite FP32 sin cuantizar (solo float32). Calibrar tau FP32 Keras y tau FP32 TFLite solo con benignos `conf42_ben_c` (76.6113 h, tie-aware 0.8 FA/h en cada representacion) y verificar paridad Keras/TFLite en `conf42_ben_b` (51 072 benignas) con los MISMOS criterios de la Enmienda 48: coincidencia de decision >= 99.9 %; de las alarmas Keras, >= 95 % alarman en TFLite; Pearson de scores >= 0.999. Si falla, PARAR y reportar.
- **Paso 2 (solo si pasa FP32):** en ESP32-S3 (COM3) con TFLM FP32 del modelo elegido: paridad PC TFLite FP32 vs placa sobre la muestra benigna de 4 096 (`conf42_ben_c`) + 4 096 (`conf42_ben_b`) indices equiespaciados: max abs diff <= 1e-4 y Pearson >= 0.99999 (si falla, PARAR y reportar); flash de la app (`idf.py size`), arena TFLM (`arena_used_bytes`), SRAM interna pico (minimo heap interno libre antes/despues y durante el bench; delta respecto al reposo previo a `infer_init`), latencia p50/p95 de la inferencia >= 1 000 invocaciones.
- **Paso 3 (INT8, solo coste):** mismas metricas de recursos (flash, arena, SRAM pico, latencia p50/p95) con el `.tflite` INT8 ya generado en la Enmienda 48, marcado explicitamente **"sin paridad, solo referencia de coste"**. No se reclama paridad ni decision para INT8.
- **Paso 4 (firmware INA219):** firmware para FP32 e INT8 con modo bench/energia: Wi-Fi y MQTT apagados (sin inicializar), 3 repeticiones de IDLE y WORK con >= 1 000 inferencias por repeticion, marcadores UART inequivocos para sincronizar INA219; energia = (corriente WORK - corriente IDLE) integrada * tiempo / n, con reposo restado. Sin INA219 conectado en esta estacion, la energia real queda [[POR MEDIR]]; el firmware se prueba por marcadores/tiempos.
- **Alcance:** latencia y energia miden SOLO la inferencia (preprocesado/escalado y calculo de features quedan fuera); no se mide extraccion de features salvo que se indique aparte. Todo resultado de placa/energia es preliminar/no confirmatorio.
