# Sección 2 — Estado del arte

> Todas las referencias `[A#]` corresponden a preprints/publicaciones verificadas en arXiv API y Crossref (consulta: 28 de diciembre de 2026; 25/25 identificadores resueltos y títulos normalizados coincidentes). Los identificadores permiten localizar el texto original y comprobar cifras antes del envío final.

## 2.1 Cuatro líneas de trabajo convergentes

**IDS y anomalías en MQTT.** Los ataques contra el ecosistema publish/subscribe se han abordado tanto con modelos secuenciales (LSTM + atención sobre MQTTset, MQTT, BoT-IoT e IoT-23 [A11]) como con defensas en el plano de datos: un pipeline P4 *protocol-aware* valida orden de sesión, autoriza prefijos de tópico y examina *KeepAlive* y *Remaining Length*, alcanzando 98 % de verdaderos positivos con latencia sub-milisegundo [A2]. En el plano de aplicación, arquitecturas Zero Trust combinan mTLS sobre MQTT, verificación continua de identidad y FL para detección de anomalías, con F1 = 0,9091 y ROC-AUC = 1,0 sobre Raspberry Pi [A1]. El procesamiento de flujos en el borde con MQTT también ha mostrado reducciones de hasta 92,8 % en coste de ancho de banda frente a esquemas en la nube [A13]. Estas soluciones, sin embargo, requieren gateways o hardware de red programable y no resuelven la inferencia autónoma en el sensor.

**TinyML sobre microcontroladores.** La cuantización INT8 con TensorFlow Lite for Microcontrollers (TFLM) [A25] permite desplegar autoencoders de ~180 KB y 9 ms de inferencia en ESP32-S3 con recall del 84 % y F1 del 79 % en detección de anomalías ECG [A5], y modelos de apenas 3,32 KB de SRAM para clasificación de fallos en enlaces ópticos [A14]. El aprendizaje prototípico contrastivo con actualización de prototipos por promedio móvil exponencial (EMA) *en el propio dispositivo* ha sido validado en ESP32-S3 con orquestación vía MQTT, logrando 82,35–95,00 % de exactitud en cinco tipos de máquina sin retropropagación completa [A15]. Un benchmark reciente de diez dispositivos sub-vatio advierte que, en plataformas con acelerador, la latencia escala con el tráfico de memoria y no con el número de MACs [A10].

**Aprendizaje federado heterogéneo y eficiente en comunicación.** CLAD combina FL agrupada con una micro-arquitectura de doble cabecera que explota simultáneamente clientes etiquetados y no etiquetados: +30 % relativo en detección con 80 % de clientes sin etiquetas y la mitad de coste de comunicación [A3]. La agregación personalizada basada en similitud de procesos mejora el F1 en 46,52 % frente a entrenamiento local aislado y reduce los falsos positivos en 51,24 % frente a FedAvg en IIoT no-IID [A4]. Para detección generativa no supervisada, la partición de parámetros compartidos/privados (compartir únicamente el decoder en modelos de difusión) iguala a la federación completa con menor carga de comunicación [A16]. Sobre LPWAN, el compromiso comunicación–precisión depende de la asignación de factor de dispersión [A17].

**Fiabilidad, compresión segura y robustez.** La revisión de GenAI + FL para IDS identifica como retos abiertos la heterogeneidad no-IID, la escasez de etiquetas, la eficiencia de comunicación y la ausencia de benchmarks federados [A6]. Se ha demostrado que la poda uniforme al 80 % de sparsity provoca *input-layer starvation* y reduce el macro-F1 de 0,542 a 0,271 en CICIoT2023, con el mismo patrón en TON_IoT; proteger la primera capa, podar globalmente o recalcular las estadísticas de normalización con datos sin etiquetar evita el colapso [A7]. En el frente adversarial, un agente DQN logra tasas de evasión de 61,9–98,3 % contra IDS desplegados en el borde entrenados con telemetría TON_IoT [A18], y las redes *weightless* (WiSARD y variantes con filtros de Bloom) también ceden ante perturbaciones en BoT-IoT pese a su ligereza [A19]. La agregación selectiva basada en distancia de modelos mitiga actualizaciones de clientes comprometidos [A20].

## 2.2 Matriz comparativa

| Ref. | Enfoque | Hardware / despliegue | Datos | Aporte principal | Limitación frente a esta propuesta |
|---|---|---|---|---|---|
| [A1] | FL + Zero Trust + mTLS/MQTT + LLM | Raspberry Pi | Sensores propios | F1 0,9091; ROC-AUC 1,0 | Sin microcontrolador ni métricas de energía |
| [A2] | P4 *protocol-aware* MQTT | BMv2 / Mininet | Tráfico sintético | 98 % TPR, < 1 ms/paquete | Requiere plano de datos programable, no IDS en sensor |
| [A3] | CLAD: FL agrupada + doble cabecera | Simulación | IIoT / NIDS | +30 % con 80 % sin etiquetas, ½ comunicación | Sin despliegue en MCU ni perfilado MQTT |
| [A4] | FL personalizada por similitud (process mining) | Simulación | Series temporales industriales | +46,5 % F1 vs local, −51 % FP | Sin restricciones de memoria/energía embebidas |
| [A5] | Autoencoder INT8 TFLM | ESP32-S3 | MIT-BIH (ECG) | 180 KB, 9 ms, F1 0,79 | Dominio fisiológico (ECG), no tráfico de red |
| [A6] | Revisión GenAI + FL para IDS | — | Múltiples | Taxonomía y retos abiertos | Trabajo de revisión, sin prototipo |
| [A7] | Poda segura en IDS IoT | Simulación | CICIoT2023, TON_IoT | *Input-layer starvation* y reparación | No evalúa cuantización ni despliegue real |
| [A8] | IDs basado en reglas + ML de eventos | Arquitectura | Flujos sintéticos | Defensa híbrida CEP + FL | Prototipo de arquitectura, sin MCU |
| [A9] | Revisión Edge AI / TinyML | ESP32, STM32, ATmega | Agricultura | ~50 % cuantización; asimetría inferencia–entrenamiento | Identifica la brecha, no la cierra |
| [A10] | Benchmark 10 dispositivos sub-vatio | ESP32-S3, STM32N6, GAP9… | 4 CNN + 2 transformers | Latencia ligada a tráfico de memoria | No evalúa IDS ni FL |
| [A11] | LSTM + atención | Servidor | MQTTset, MQTT, BoT-IoT, IoT-23 | Supera baselines clásicos | Modelo pesado, sin FL ni TinyML |
| [A12] | GothX: generador MQTT/Kafka | Servidor | MQTTset enriquecido + CVE | Tráfico reproducible y etiquetado | Herramienta de datos, no detector |
| [A13] | EdgeStream (streaming + MQTT) | Nodos de borde | Telemetría | Hasta 92,8 % menos ancho de banda | Sin TinyML ni federación |
| [A14] | CNN INT8 3,32 KB SRAM | ESP32-S3 | Enlace óptico | 74,68 % exactitud en tiempo real | Clasificación de fallos físicos, no ciberseguridad |
| [A15] | Prototipos EMA *on-device* + MQTT | ESP32-S3 | DCASE Task 2 | 82–95 % sin retropropagación | Acústica; recolección/reentrenamiento remoto por Firebase/MQTT, no federan el modelo |
| [A16] | FL generativa con parámetros divididos | Simulación | Mantenimiento predictivo | Decoder sharing ≈ federación completa | Sin MCU ni MQTT |
| [A17] | FL sobre LoRa (SCAFFOLD) | Simulación / LPWAN | SHM | Asignación de SF para equilibrar latencia | No considera MQTT ni TinyML |
| [A18] | Evasión DQN contra IDS en el borde | Raspberry Pi 3B+ | TON_IoT | 61,9–98,3 % de evasión | Evalúa ataque, no defensa federada |
| [A19] | WiSARD / Bloom WiSARD adversarial | Simulación | BoT-IoT, CICIDS, UNSW | Vulnerabilidad de WNN ligeros | Sin despliegue embebido |
| [A20] | Agregación selectiva EM | Simulación | NIDS | Excluye clientes anómalos | Sin validación en hardware |

## 2.3 Síntesis: el hueco que ocupa este trabajo

Ningún trabajo de la tabla reúne simultáneamente **(i)** firma semántica de sesión MQTT, **(ii)** inferencia INT8 en un microcontrolador de la familia ESP32 con medición de memoria/latencia/energía, **(iii)** personalización federada resistente a no-IID, evaluada con clientes simulados en contenedores y transporte de actualizaciones por el propio MQTT, y **(iv)** validación con split temporal/por escenario y métricas por clase. [A15] es el precedente más cercano en hardware y orquestación, pero opera sobre audio y no federan el modelo; [A1] y [A2] cubren MQTT y Zero Trust en nodos de mayor capacidad; [A3], [A4] y [A16] aportan la teoría de federación personalizada sin contrastarla en un MCU. Esta propuesta integra esas piezas y las evalúa bajo restricciones reales de despliegue. **Alcance del checkpoint:** la federación se simula con `K_FL = 3–5` clientes en contenedores; la inferencia se valida en `N_placas = 2` placas ESP32‑S3 N16R8. No se reclama entrenamiento federado dentro de las placas.

---

## Referencias

- **[A1]** Alshehri, A. & Tunc, C. (2026). *Federated Learning and LLM-Driven Threat Intelligence for Zero Trust IoT Architecture*. arXiv:2607.17035.
- **[A2]** Binh, B. N. T. et al. (2026). *A Protocol-Aware P4 Pipeline for MQTT Security and Anomaly Mitigation in Edge IoT Systems*. arXiv:2601.07536 (ICOIN 2026).
- **[A3]** Ofeidis, I. et al. (2026). *CLAD: A Clustered Label-Agnostic Federated Learning Framework for Joint Anomaly Detection and Attack Classification*. arXiv:2605.06571.
- **[A4]** Vitale, F. et al. (2026). *Process Mining-Enabled Federated Anomaly Detection for the Industrial IoT*. arXiv:2611.17869 (IEEE AIoT 2026).
- **[A5]** Nagarajan, S. & Kurian Polachan, R. (2026). *ArrythML: An Autoencoder-Based TinyML Approach for On-Device Arrhythmia Detection*. arXiv:2606.02256 (IEEE Access 2026).
- **[A6]** Liu, J. et al. (2026). *Generative AI and Federated Learning for Intrusion Detection Systems: A Survey*. arXiv:2607.01305.
- **[A7]** Biswas, M. A. (2026). *Input-Layer Starvation: Why Per-Layer Pruning Breaks IoT Intrusion Detectors*. arXiv:2609.30729.
- **[A8]** Liang, E. (2026). *SECUREVENT: Hybrid AI/ML Security Monitoring for Distributed Event-Based Systems*. arXiv:2606.01741.
- **[A9]** Samanta, R., Saha, B. & Ghosh, S. K. (2026). *Edge AI and TinyML for Resource-Constrained Agriculture: Hardware Platforms, Model Optimization, and Deployment Strategies*. arXiv:2603.15085.
- **[A10]** Bonazzi, P. et al. (2026). *TinyML Hits the Memory Wall: A Benchmark of Ten Sub-Watt Edge Devices*. arXiv:2611.03392.
- **[A11]** Pang, Y. & Li, C. (2024). *Enhancing Cybersecurity in IoT Networks: A Deep Learning Approach to Anomaly Detection*. arXiv:2412.08301.
- **[A12]** Poisson, M. et al. (2024). *GothX: a generator of customizable, legitimate and malicious IoT network traffic*. arXiv:2407.07456 (CSET 2024).
- **[A13]** Atul, Shukla, V., Shukla, V. & Das, M. K. (2026). *Secure and Low-Latency IoT Analytics Using an Edge-Based Streaming Architecture*. arXiv:2606.14712.
- **[A14]** Bhattarai, S. et al. (2026). *Fault Detection and Bit-Error Rate Diagnostics in Optical Wireless Links Using Edge-AI*. arXiv:2610.21402.
- **[A15]** Zewail, R. et al. (2026). *On-Edge Acoustic Continual Anomaly Detection: A Cross-Platform Comparative Study*. arXiv:2611.15465 (JAC-ECC 2026).
- **[A16]** Milasheuski, U. et al. (2026). *On the Tradeoffs of On-Device Generative Models in Federated Predictive Maintenance Systems*. arXiv:2605.07860 (IEEE IoT J 2026).
- **[A17]** Bandaru, L. et al. (2026). *Federated learning for remote IoT over LPWAN*. arXiv:2611.11156.
- **[A18]** North, L. A. et al. (2026). *Adversarial RL for Port-Scan Evasion: Attacker Feature Visibility in Edge-Deployed IDS*. arXiv:2610.08864.
- **[A19]** Coutinho, L. S. et al. (2026). *Binarization as an Attack Surface in Weightless Neural Networks*. arXiv:2611.17646 (ARTMAN/ACSAC 2026).
- **[A20]** Kamiguchi, S. & Nishio, T. (2026). *Robust Unsupervised Network Intrusion Detection via Federated Learning with Selective Aggregation under Anomalous Sample Contamination*. arXiv:2607.25439.
- **[A21]** Vaccari, I., Chiola, G., Aiello, M., Mongelli, M. & Cambiaso, E. (2020). *MQTTset, a New Dataset for Machine Learning Techniques on MQTT*. Sensors, 20(22), 6578. https://doi.org/10.3390/s20226578.
- **[A22]** Sarhan, M., Layeghy, S. & Portmann, M. (2021). *Towards a Standard Feature Set for Network Intrusion Detection System Datasets*. Mobile Networks and Applications, 27(1), 357–370. https://doi.org/10.1007/s11036-021-01843-0.
- **[A23]** McMahan, H. B., Moore, E., Ramage, D., Hampson, S. & Agüera y Arcas, B. (2017). *Communication-Efficient Learning of Deep Networks from Decentralized Data*. AISTATS 2017, PMLR 54, 1273–1282. arXiv:1602.05629.
- **[A24]** Li, T., Sahu, A. K., Zaheer, M., Sanjabi, M., Talwalkar, A. & Smith, V. (2020). *Federated Optimization in Heterogeneous Networks*. MLSys 2020. arXiv:1812.06127.
- **[A25]** David, R., Duke, J., Jain, A., Janapa Reddi, V., Jeffries, N., Li, J., Kreeger, N., Nappier, I., Natraj, M., Regev, S., Rhodes, R., Wang, T. & Warden, P. (2021). *TensorFlow Lite Micro: Embedded Machine Learning on TinyML Systems*. arXiv:2010.08678.
