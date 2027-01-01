# Informe final MQTT-HSD v1 (cierre de v1)

**Fecha:** 2027-01-01  
**Etiqueta git:** `v1` → commit `7e75ab7` (metodos, umbrales y resultados congelados; esta etiqueta no cambia metodos, umbrales ni resultados).  
**Plan:** Enmiendas 41, 42 (rev3) y 43 de `docs/FASE1_PROTOCOLO.md`; evidencia en `out/fase1_v42_eval/summary.json` y `out/fase1_v42_eval/integrity.json`.

## 1. Que es v1 (congelado, sin cambios)

MQTT-HSD v1 es un detector hibrido estadistico con reglas (no un autoencoder ni un modelo de aprendizaje profundo): una alarma unica `S = max(u_cond, u_seq, u_drift)` con CDF globales compartidas congeladas de `cal10i-l`, mas la regla `foreign_namespace_share > 0`; `tau_S = 0.9997430230765277`. El comparador congelado Alt-Z4 es `max(|z| de 4 senales)` por cliente con el mismo suavizado (cond MA4, drift MA4, seq sin MA), mediana de primeras 20 ventanas como baseline, escalas globales de `cal10i-l` y `tau_AltZ4 = 5.264852434933531`. Ambos con regla de namespace. En esta parte no se modifico ni un metodo, ni una feature, ni un umbral, ni un resultado.

## 2. Criterios preregistrados (Enmienda 42 rev3 / 43)

1. **Cobertura (metrica principal):** diferencia pareada por cliente `MQTT-HSD - Alt-Z4` en fraccion de ventanas post-cambio detectadas, excluyendo `L2-0`, IC95 bootstrap de clientes (B=10000). Exito: diferencia **>= +5 pp** Y limite inferior IC95 **> 0**.
2. **FA/h:** ambos metodos con limite superior IC95 Poisson **<= 1 FA/h** en validacion benigna nueva; `DeltaFA/h (HSD - Alt-Z4)` con limite superior IC95 bootstrap de clientes **<= +0.25 FA/h**. Si se supera, no se declara superioridad.
3. **Secundaria predefinida:** diferencia pareada HSD - Alt-Z4 en `L2-drift` (no decide el exito primario).
4. **Control nulo:** `L2-0` reportado aparte, fuera de la metrica primaria.
5. **Datos nuevos:** 4 bloques benignos + 1 bloque de ataque; bloques previos quemados.

## 3. Resultados: que pasa y que falla

Integridad (5/5 bloques OK): `conf42_ben_a..d` con 128 clientes nuevos cada uno, 2.457.600/2.457.600 publishes y 98.176/98.176 subscribes cada uno, 76.71/79.26/76.61/81.18 h, 51.072 ventanas cada uno; `conf42_attack` con 160 clientes, 768.000/768.000 publishes, 30.560/30.560 subscribes, 24.14 h, 15.840 ventanas. Recovery 1.0, paridad 0.0 y cero errores en los 5. Validacion benigna total: **313.765 h, 512 clientes, 204.288 ventanas**.

| Criterio | Resultado | Pasa / falla |
|---|---|---|
| Integridad de los 5 bloques | exacta, recovery 1.0, paridad 0.0, 0 errores; 313.765 h benignas | **PASA** |
| Cobertura: diff pareada >= +5 pp | HSD 93.45 % vs Alt-Z4 88.75 %; **+4.71 pp** (IC95 +2.98 a +6.54) | **FALLA** (4.71 < 5) |
| Cobertura: limite inferior IC95 > 0 | +2.98 pp | **PASA** |
| FA/h HSD <= 1 (limite superior Poisson) | 414 FA = **1.319 FA/h** (Poisson 1.195-1.453; bootstrap cliente 1.060-1.607; 168/512 clientes) | **FALLA** |
| FA/h Alt-Z4 <= 1 (limite superior Poisson) | 719 FA = **2.292 FA/h** (Poisson 2.127-2.465; bootstrap cliente 1.962-2.637; 214/512 clientes) | **FALLA** |
| Margen DeltaFA/h (HSD - Alt-Z4) <= +0.25 | **-0.972 FA/h** (IC95 -1.279 a -0.672) | **PASA** (HSD tiene menos FA/h que Alt-Z4) |
| Secundaria L2-drift | HSD 79.20 % vs Alt-Z4 60.26 %; **+18.94 pp** (IC95 +15.86 a +21.97; 24/24 clientes positivos) | **Hallazgo secundario** |
| Control nulo L2-0 | 3/1.026 ventanas, 1/16 clientes en ambos | Reportado aparte |
| Clientes detectados (sin L2-0) | 96/96 ambos (Wilson 0.962-1.0) | — |
| Retardo mediano | 1.0 ventana ambos; diferencia media -2.99 ventanas (IC95 -4.17 a -1.89; 26 mas rapido / 63 igual / 7 mas lento) | — |

Por variante (diferencia pareada HSD - Alt-Z4): `L2-seq` -0.12 pp (IC95 -0.31 a 0.00); `L2-cond` -0.00 pp (-0.72 a +0.72); `L2-takeover` 0.00 pp; `L2-drift` +18.94 pp. Ventanas post-cambio analizadas sin L2-0: 6.359 de 96 clientes.

**Veredicto predefinido:** **cobertura sin superioridad demostrada; drift queda como hallazgo secundario.** No se confirma superioridad de MQTT-HSD sobre Alt-Z4. En el bloque benigno nuevo ambos metodos superan el presupuesto de 1 FA/h (HSD 1.319; Alt-Z4 2.292); el margen diferencial entre ellos si se cumple.

## 4. Analisis post hoc EXPLORATORIO de falsas alarmas

**Caracter:** analisis post hoc **EXPLORATORIO** sobre los 4 bloques benignos nuevos (`conf42_ben_a..d`); no es confirmatorio y no modifica metodos, umbrales ni resultados. Fuente: `out/fase1_v42_posthoc/summary.json`, `per_client_fa.csv`.

**Por capa (no exclusiva; un mismo evento puede disparar varias):** de 414 falsas alarmas, `drift` participa en **310 (74.9 %)**, `seq` en 59 (14.3 %), `cond` en 46 (11.1 %), `rule` en 0 (0 %). Por causa exclusiva: drift 309, seq 59, cond 45, cond+drift 1.

**Por bloque:** `conf42_ben_a` 116 FA = 1.512 FA/h (43/128 clientes con alarma; cond 14, seq 13, drift 90); `conf42_ben_b` 85 FA = 1.072 FA/h (42/128; cond 10, seq 17, drift 58); `conf42_ben_c` 138 FA = 1.801 FA/h (47/128; cond 7, seq 16, drift 115); `conf42_ben_d` 75 FA = 0.924 FA/h (36/128; cond 15, seq 13, drift 47).

**Por tramo de sesion** (cuartiles de `window_index` relativos dentro de la sesion de cada cliente; rango observado aprox. Q1 0-99, Q2 100-199, Q3 200-298, Q4 299-398):

| Tramo | FA | FA/h | cond | seq | drift |
|---|---:|---:|---:|---:|---:|
| Q1 | 49 | 0.625 | 13 | 24 | 12 |
| Q2 | 53 | 0.674 | 12 | 10 | 31 |
| Q3 | 127 | 1.625 | 12 | 11 | 105 |
| Q4 | 185 | 2.355 | 9 | 14 | 162 |

Las falsas alarmas crecen hacia el final de la sesion, sobre todo por `drift` (Q1-Q2 ~0.63-0.67 FA/h vs Q4 2.36 FA/h). Ventanas de warm-up (`window_index < 20`): 10 FA (0.636 FA/h; cond 4, seq 6, drift 0); ventanas puntuadas (`>= 20`): 404 FA = 1.356 FA/h (cond 42, seq 53, drift 310).

**Por cliente:** 168/512 clientes tuvieron >=1 falsa alarma; 344 con 0, 96 con 1, 22 con 2, 19 con 3, y el resto 4-17. Las 10 primeras cuentas concentran **25.4 %** de las 414 FA (los 5 primeros, ~1 % de clientes, 15.2 %). Maximo: `b42c085` 17 FA (todas drift, 45.1 FA/h), `b42a029` 15 (drift), `b42b030` 11 (drift), `b42c019` 10 (9 drift, 1 seq), `b42c059` 10 (drift). La cola de drift esta concentrada en pocos clientes y en el tramo final; esto es una observacion post hoc para futuras hipotesis, no un ajuste de v1.

## 5. Limitaciones

- **Banco simulado:** capturas MQTT controladas en Mosquitto dedicado con clientes sinteticos; no hay validacion externa ni trafico MQTT real. Las conclusiones no generalizan a MQTT real.
- **Sin autoencoder:** MQTT-HSD v1 es un detector hibrido estadistico con reglas; no usa AE ni red neuronal. Las CDF son globales y compartidas, no por cliente.
- **Sin placa:** no hay firmware del detector hibrido ni medicion de latencia/RAM en ESP32-S3; las estimaciones de RAM son teoricas de diseno.
- **Estres pendiente:** las condiciones de ataque desde el inicio, gradual, sensores lentos (warm-up de 20 ventanas W=50 exige 1,000 mensajes; 8.3-16.7 h por cliente), tasas irregulares, reinicios y cambios legitimos de topico quedan para campana posterior (Enmienda 43).
- **Contrato de features:** ventana W=50 por cliente, 12 features agregadas mas extendidas de tap; `L2-0` (mimica exacta) es invisible en esencia; los bloques previos estan quemados.
- **FA/h:** la tasa realizada de ambos metodos supera 1 FA/h en las 313.765 h nuevas; no se cumple el presupuesto operativo.
- **Alcance de la evidencia:** un solo diseno de banco y umbrales congelados de una calibracion previa (cal10i-l); no se reabrieron ajustes tras el resultado.

## 6. Historial resumido

- Enmienda 41 (E7): se definio MQTT-HSD con `S=max(u_cond,u_seq,u_drift)` y CDF de `cal10i-l`; en `val11` 8 FA = 0.827 FA/h y en `attack_val12` recall global 94.26 % excluyendo L2-0; auditoria posterior.
- Enmienda 42 rev3: se congelaron MQTT-HSD y Alt-Z4, criterios y captura confirmatoria nueva; se anadio potencia, peso por variante y conclusion predefinida si falla.
- Enmienda 43: se acoto la campana a 4 bloques benignos + `conf42_attack`; estres, sensores lentos y reinicios quedaron pendientes.
- Campana: 5 bloques completos (313.765 h benignas nuevas); evaluacion unica sobre datos nuevos: cobertura +4.71 pp (<5), FA/h 1.319 y 2.292 (>1), drift +18.94 pp.
- Tag `v1` sobre `7e75ab7`; este informe es post-resultado y no altera metodos, umbrales ni resultados.

## 7. Revision bibliografica (solo referencias verificadas)

Verificacion: metadatos comprobados en Crossref/editor (DOI resuelto y autores); **PRISM-MQTT es preprint no revisado por pares, marcado como tal**. No se citan referencias no verificadas.

| Referencia verificada | Que ya existe |
|---|---|
| Ciklabakkal, E., Donmez, A., Erdemir, M., Suren, E., Yilmaz, M. K., & Angin, P. (2019). ARTEMIS: An Intrusion Detection System for MQTT Attacks in Internet of Things. *2019 38th Symposium on Reliable Distributed Systems (SRDS)*, 369-371. DOI: 10.1109/SRDS47363.2019.00053 | IDS para IoT que procesa datos de dispositivos y detecta desviaciones del comportamiento normal, con prototipo de dispositivos suscritos a topicos MQTT y evaluacion bajo ataques MQTT. |
| Li, R., Li, Q., Zhou, J., & Jiang, Y. (2022). ADRIoT: An Edge-Assisted Anomaly Detection Framework Against IoT-Based Network Attacks. *IEEE Internet of Things Journal*, 9(13), 10576-10587. DOI: 10.1109/JIOT.2021.3122148 | Deteccion por dispositivo: modulo en el borde con captura y preprocesamiento de trafico y **detectores dedicados a cada tipo de dispositivo** (LSTM autoencoder no supervisado); ya existe la idea de perfiles por dispositivo/cliente. |
| Empl, P., Bohm, F., & Pernul, G. (2024). Process-Aware Intrusion Detection in MQTT Networks. *Proceedings of the 14th ACM CODASPY*, 91-102. DOI: 10.1145/3626232.3653271 | MISSION: captura, consolida y modela flujos MQTT con conciencia de proceso para NIDS; redescubre procesos predefinidos y detecta dos ataques MQTT en una red IoT simulada. |
| Kumar, R., & Swarnkar, M. (2026). MGIDS: A Graph-based Intrusion Detection System for MQTT-based IoT Networks. *ACM Transactions on Internet of Things*, 7(4), Article 39, 1-31. DOI: 10.1145/3811424 | IDS hibrido para trafico MQTT cifrado y no cifrado con codificacion de distancia de covarianza y grafo dinamico; el propio articulo declara que **no aborda explicitamente escenarios adversarios/data poisoning** y que la deriva de concepto a largo plazo es trabajo futuro. |
| Xu, L., Ding, X., Peng, H., Zhao, D., & Li, X. (2023). ADTCD: An Adaptive Anomaly Detection Approach Toward Concept Drift in IoT. *IEEE Internet of Things Journal*, 15931-15942. DOI: 10.1109/JIOT.2023.3265964 | Deteccion adaptativa ante **concept drift** en IoT; discute latencia de actualizacion, peso desigual de datos nuevos y **self-poisoning** por auto-actualizacion del modelo. |
| Qiao, H., Novikov, B., & Blech, J. O. (2022). Concept Drift Analysis by Dynamic Residual Projection for Effectively Detecting Botnet Cyber-Attacks in IoT Scenarios. *IEEE Transactions on Industrial Informatics*, 18(6), 3692-3701. DOI: 10.1109/TII.2021.3108464 | Analisis de deriva de concepto con proyeccion residual dinamica para deteccion de botnets IoT; reporta mejora de 15-26 % frente a modelos sin analisis de deriva en Bot-IoT. |
| Abdulrahaman, M. D., Balogun, N. A., & Oloyede, M. O. (2026). A Systematic Review of Concept Drift Approaches for Anomaly Detection in IoT Networks. *SN Computer Science*, 7, 18. DOI: 10.1007/s42979-025-04624-8 | Revision sistematica de enfoques de deriva de concepto para deteccion de anomalias en redes IoT; existe amplia literatura metodologica sobre drift. |
| Nguyen, T. D., Rieger, P., Miettinen, M., & Sadeghi, A.-R. (2020). Poisoning Attacks on Federated Learning-based IoT Intrusion Detection System. *Workshop on Decentralized IoT Systems and Security (DISS 2020)*. DOI: 10.14722/diss.2020.23003 | Ataques de envenenamiento/backdoor en IDS IoT basados en federated learning: el adversario inyecta trafico malicioso en datos benignos de entrenamiento para que el modelo clasifique malicioso como benigno. |
| Yang, R., He, H., Wang, Y., Qu, Y., & Zhang, W. (2023). Dependable federated learning for IoT intrusion detection against poisoning attacks. *Computers & Security*, 132, 103381. DOI: 10.1016/j.cose.2023.103381 | Estudia ataques de **label-flipping** en FL para IDS IoT y propone un mecanismo ligero de deteccion de participantes anomalos en el servidor para mitigar poisoning. |
| Alsabbagh, W., Amogbonjaye, S., Kim, C., & Langendorfer, P. (2024). Pirates of the MQTT: Raiding IIoT Systems with a Rogue Client. *2024 8th Cyber Security in Networking Conference (CSNet)*. DOI: 10.1109/CSNet64211.2024.10851733 | Ataques con cliente MQTT rogue en IIoT (caso Fischertechnik): conexiones anonimas y mensajes retenidos permiten inyectar datos falsos; mitigan con ACL por topico, MAC, mTLS, monitorizacion de actividad y deteccion de anomalias. |
| Muleta, E. H. (2026). PRISM-MQTT: Protocol-Resolved Information-Shift Monitoring with Attack-Proof Conformal Thresholds for Lightweight MQTT Anomaly Detection at IoT Edge Gateways. *Research Square preprint* (no revisado por pares). DOI: 10.21203/rs.3.rs-11655559/v1 | Preprint muy cercano: vistas de protocolo separadas, z-scores robustos normalizados por deriva, umbral conformal y actualizacion de baseline acotada con CUSUM; reporta que ataques lentos pueden ser absorbidos por la adaptacion. Evidencia solo de emulador; validacion pendiente. |

**Que ya existe y que no aporta v1 como novedad:**
- **Deteccion por cliente/dispositivo:** ya existe (ADRIoT con detectores por tipo de dispositivo; ARTEMIS con comportamiento normal; MISSION y MGIDS en MQTT). v1 no inventa el perfilado por cliente; aporta una implementacion estadistica ligera con baseline mediana por cliente y comparacion pareada a igual FA/h en banco controlado.
- **Deriva:** ya existe ampliamente (ADTCD, Qiao et al., revision sistematica 2026) y en MQTT el preprint PRISM-MQTT ya usa z-scores robustos normalizados por deriva y baseline acotado; la aportacion de v1 es un score de ventana simple evaluado con umbral congelado y resultado mixto (drift +18.94 pp como secundario, sin superioridad global).
- **Envenenamiento en IoT:** ya existen ataques de poisoning/backdoor y label-flipping en IDS IoT/FL (Nguyen et al. 2020; Yang et al. 2023); MGIDS 2026 declara no abordar poisoning y PRISM-MQTT preprint advierte absorcion lenta por baseline adaptativo. No se encontro en la busqueda realizada un estudio peer-reviewed especifico de envenenamiento de detectores MQTT por cliente a nivel de broker; esto es un hueco observado en la busqueda, no una afirmacion de inexistencia universal.
