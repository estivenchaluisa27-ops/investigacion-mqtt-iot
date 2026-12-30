# Sección 1 — Introducción y planteamiento

> Borrador académico en Markdown, convertible a LaTeX IEEEtran / Word. Los marcadores `[[...]]` indican decisiones o datos pendientes de confirmar.

## Título propuesto

**Detección de anomalías MQTT en el borde mediante TinyML federado personalizado: clientes simulados en contenedores y despliegue en ESP32‑S3**

*Alternativa en inglés:* *Personalized Federated TinyML for Edge MQTT Anomaly Detection: Simulated Clients and ESP32-S3 Deployment*.

## Resumen (borrador, ~150 palabras)

El protocolo MQTT concentra gran parte del tráfico de telemetría en Internet of Things (IoT) y su naturaleza publish/subscribe amplía la superficie de ataque mediante secuestro de tópicos, flooding de publicaciones y abuso de sesión. Los sistemas de detección de intrusiones (IDS) basados en la nube introducen latencia y exponen telemetría sensible, mientras que los benchmarks habituales (TON_IoT, BoT-IoT) capturan tráfico de red agregado y no preservan la semántica de MQTT. Este trabajo propone un IDS que ejecuta inferencia cuantizada en INT8 sobre un ESP32‑S3 con TensorFlow Lite for Microcontrollers, alimentado por firmas de comportamiento de sesión MQTT obtenidas de un sobre de metadatos publicado por un gateway de captura en `mirror/<node>/#`. Se evalúa un esquema de aprendizaje federado personalizado con `K_FL = 5` clientes simulados en contenedores (ablación `K_FL = 3`) coordinados por un gateway: FedAvg es el agregador base, FedProx se evalúa como ablación de heterogeneidad y «personalizado» se define operativamente como la calibración local del umbral `τ_k` por cliente o nodo; los prototipos EMA, la similitud y el agrupamiento quedan fuera del checkpoint. El entrenamiento ocurre en contenedores/PC y las dos placas ESP32‑S3 se reservan para validar la inferencia, no para entrenar. Se evalúa la detección con particiones temporales con *purge* y particiones agrupadas por escenario/captura, reportando balanced accuracy, macro-F1, tasa de falsos positivos, huella de memoria, latencia y energía por inferencia medida en hardware real con INA219 + Arduino UNO. Los resultados preliminares muestran [[POR MEDIR: brecha frente a entrenamiento local y coste energético]].

**Palabras clave:** MQTT, TinyML, aprendizaje federado, detección de anomalías, ESP32‑S3, IDS embebido, eficiencia energética.

---

## 1.1 Contexto y motivación

Los despliegues IoT de escala creciente han convertido a MQTT en el protocolo dominante de mensajería ligera publish/subscribe: su cabecera de dos bytes, los niveles de calidad de servicio (QoS 0–2) y el acoplamiento débil entre publicadores y suscriptores lo hacen idóneo para sensores con recursos limitados. Esa misma flexibilidad, sin embargo, amplía la superficie de ataque: un cliente comprometido puede publicar en tópicos ajenos, suscribirse masivamente para interceptar telemetría, saturar al broker con mensajes PUBLISH o RETAIN, abusar del intervalo *KeepAlive* o manipular el identificador de cliente y el mensaje de testamento (*will message*) [[A1], [A7]].

Las defensas tradicionales se despliegan en dos extremos con limitaciones complementarias:

- **En la nube o en el broker:** inspección centralizada con capacidad limitada de reacción en lazo cerrado, consumo de ancho de banda para transportar toda la telemetría y exposición de datos potencialmente sensibles (salud, industria, hogar).
- **En el nodo mediante reglas estáticas:** autenticación mutua (mTLS), listas de control de acceso (ACL) por tópico y límites de tasa. Son necesarias pero insuficientes frente a comportamientos anómalos que no violan ninguna regla sintáctica: un cliente autorizado que cambia su cadencia, su patrón de tópicos o su secuencia de publicación [[A2], [A8]].

El avance de TinyML (*Tiny Machine Learning*) permite ejecutar modelos de inferencia directamente sobre microcontroladores de unos pocos cientos de kilobytes de SRAM, con tiempos de respuesta del orden de milisegundos y consumo en el rango del milijulio por inferencia [[A5], [A9]]. En paralelo, el aprendizaje federado (FL) permite mejorar modelos de forma colaborativa sin centralizar los datos crudos, lo que encaja con nodos geográficamente distribuidos y con restricciones de privacidad [[A3], [A4]].

## 1.2 Brecha de investigación

A pesar de la madurez de ambas líneas, convergen muy poco en la práctica, y confluyen cuatro brechas concretas:

1. **Desajuste entre protocolo y benchmark.** TON_IoT y BoT-IoT son conjuntos de referencia ampliamente usados para IDS IoT, pero sus versiones normalizadas (NF-ToN-IoT-v3, NF-BoT-IoT-v3) representan flujos NetFlow y descartan los campos semánticos de MQTT (topic, QoS, flags RETAIN/WILL, clientId, KeepAlive). Publicar resultados «MQTT» apoyándose exclusivamente en esas versiones conduce a detectores de tráfico de red genérico, no de comportamiento publish/subscribe. Los conjuntos específicos de MQTT (MQTTset, CICIoT2023, CICIoMT2024) o generadores reproducibles como GothX [[A12]] cubren esa laguna pero rara vez se combinan con despliegue embebido real.
2. **Asimetría inferencia–entrenamiento.** La revisión reciente de Edge AI/TinyML sobre plataformas como ESP32 y STM32 muestra que la inferencia ya se ejecuta en el dispositivo, pero el entrenamiento y la gestión del ciclo de vida del modelo siguen siendo centralizados en la práctica totalidad de los estudios [[A9]]. Un ESP32‑S3 N16R8 no está pensado para entrenar con retropropagación completa una red de tamaño medio; por tanto, en este trabajo «TinyML federado» se evalúa como *inferencia local en la placa + federación simulada en contenedores con personalización ligera*, no como entrenamiento profundo a bordo.
3. **Heterogeneidad no-IID y falsos positivos.** Los nodos IoT observan tópicos, cargas y condiciones distintas. FedAvg degrada bajo no-IID y eleva la tasa de falsos positivos, el principal coste operativo de un IDS industrial [[A4], [A6]]. La literatura reciente propone agregación personalizada y agrupada [[A4], [A6]], pero rara vez se valida con el presupuesto de memoria y energía de un microcontrolador y con métricas por clase.
4. **Validación optimista y compresión peligrosa.** Las divisiones aleatorias a nivel de fila sobre capturas pcap producen fugas de sesión y accuracy cercanas al 99,9 % que no se sostienen en operación. Además, se ha demostrado que la poda uniforme por capa en detectores IoT compactos destruye el macro-F1 por *input-layer starvation* (incluso en TON_IoT), mientras que la poda global o la recalibración de las estadísticas de normalización preservan el desempeño [[A7]]. Los estudios de TinyML, por su parte, reportan de forma inconsistente flash, RAM pico, latencia y energía [[A9], [A10]].

## 1.3 Pregunta de investigación

> ¿Puede un nodo ESP32‑S3 ejecutar inferencia TinyML cuantizada en tiempo real sobre firmas de comportamiento de tráfico MQTT, y puede un esquema de aprendizaje federado personalizado —simulado con `K_FL = 5` clientes en contenedores (ablación `K_FL = 3`) sobre un broker MQTT— superar al entrenamiento puramente local bajo tráfico no-IID, sin transmitir telemetría cruda y dentro de un presupuesto medible de memoria, latencia y energía?

## 1.4 Contribuciones

1. **Perfilado semántico MQTT para TinyML:** conjunto reducido de características de sesión y protocolo (cadencia PUBLISH/SUBSCRIBE, estructura y entropía de tópicos, QoS, KeepAlive, *Remaining Length*, flags RETAIN/WILL, identificador de cliente) calculado sobre el sobre de metadatos de `mirror/<node>/#`, diseñado para inferencia en microcontrolador y combinable con agregados de flujo de TON_IoT/BoT-IoT.
2. **Esquema de federación evaluado con clientes simulados e inferencia en ESP32‑S3:** inferencia INT8 con TensorFlow Lite for Microcontrollers en 2 placas ESP32‑S3 N16R8; federación simulada en `K_FL = 5` contenedores (ablación `K_FL = 3`) sobre MQTT con FedAvg como agregador base, FedProx como ablación y calibración local del umbral `τ_k` como definición operativa de «personalizado»; las placas solo infieren y validan el modelo global, sin entrenamiento on-device.
3. **Evaluación orientada al despliegue:** protocolo de validación con split temporal con *purge* y split agrupado por escenario/captura, comparación frente a centralizado, local-only y reglas de protocolo + ACL mínima, e informe conjunto de balanced accuracy, precisión por clase, tasa de falsos positivos, huella de memoria, latencia p95, energía por inferencia medida con INA219 + Arduino UNO (3 repeticiones de ≥1000 inferencias) y bytes por ronda, incluyendo el análisis de compresión segura.

## 1.5 Organización del artículo

La Sección 2 revisa el estado del arte y sitúa la propuesta; la Sección 3 describe la arquitectura, el modelo, el esquema federado y el protocolo experimental; la Sección 4 presenta los resultados preliminares y la huella de recursos; la Sección 5 discute amenazas a la validez y la proyección; la Sección 6 concluye.

---

*Nota de alcance para el checkpoint del 5 de enero (ajustada el 2026-12-28):* `N_placas = 2` (ESP32‑S3 N16R8); `K_FL = 3–5` clientes federados simulados en contenedores, con `K_FL = 5` principal y `K_FL = 3` como ablación; las placas solo ejecutan inferencia; la energía se mide con INA219 + Arduino UNO y es un resultado obligatorio. «Personalizado» significa calibración local del umbral `τ_k`; FedAvg es el agregador base y FedProx una ablación. El entrenamiento on-device, los prototipos EMA, la ponderación por similitud y el agrupamiento quedan fuera del alcance del checkpoint. Las Secciones 1–3 y los resultados preliminares constituyen la mitad del artículo; las secciones de discusión ampliada, robustez adversarial y conclusiones se completan en la versión final.
