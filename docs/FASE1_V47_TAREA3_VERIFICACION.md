# Enmienda 47 — Tarea 3: captura `attack_conf47` y verificacion (2027-01-01)

Estado: **PRELIMINAR** (datos ya vistos). **No se ha puntuado ninguna ventana
de ataque con ningun modelo.** No se ha entrenado local-only ni FedAvg.

## Captura (`out/fase1_v47_capture/attack_conf47/`)

- 106 clientes = 90 atacantes `c47a000`..`c47a089` (3 familias x 3 variantes x 10,
  prefijo `c47a`, semilla `20270301`) + 16 benignos base `c47b000`..`c47b015`
  (generador benigno conf42, 2000 publishes, churn benigno t->d).
- Atacantes sin churn (`churn_at = pre_publishes`); fase benigna 1250-2000
  publishes (`pre`) y 400 publishes en fase de ataque.
- Duracion 378.3 s. `summary.json`: 213 685/213 685 publishes y 8 893/8 893
  SUBSCRIBE (recuperacion 1.0/1.0), 0 errores de worker/tap, 0 desalineaciones,
  paridad de features 0.0, 4 397 ventanas stride 50 (742 etiqueta ataque, 3 655
  benignas).
- `windows_stride50.csv` con columnas extra `role`, `family`, `variant`.
- Crudos (`tap_events.jsonl`, `windows_stride1.csv`, `broker.log`,
  `manifest.json`) ignorados en git.

## Verificacion (`verify.json`, `src/fase1_v47_verify.py`)

1. **Recuperacion/paridad recomputadas desde `tap_events.jsonl`:** publishes
   213 685/213 685 (1.0), SUBSCRIBE 8 893/8 893 (1.0), desalineaciones 0,
   paridad 0.0, sin errores. **PASA.**
2. **Topicos:** 222 578 sobres, `len(topic)` = 14 y profundidad 3 en el 100 %;
   4 397/4 397 ventanas con `topic_len_mean = 14.0` y `topic_depth_mean = 3.0`
   (0 violaciones). **PASA.**
3. **Cadencias (plan y capturado):**
   - subscribe L0/L1/L2: 10/10 atacantes por celda con 50/25/16 SUBSCRIBE post
     por atacante (cada 8/16/25 publishes), todos a un unico destino ajeno fijo,
     QoS 0, y en pre a topicos propios (sustituye a la suscripcion autorizada).
     Capturado = plan para suscripciones en los 90 atacantes. **PASA.**
   - flood L2: 10 atacantes, 8 grupos de 5 publishes `is_attack` consecutivos,
     posiciones 50,100,...,400 publishes post, mismo topico por grupo, delay de
     plan 2.0 ms; total 40 eventos de ataque por atacante. **PASA.**
   - Parametros realizados por celda (media de 10 atacantes): flood L0 QoS 0,
     retain 0, payload 24.0, 1 topico; flood L1 QoS 0.19, payload 23.8,
     3.3 topicos; flood L2 440 publishes post (400 + 8x5), 40 ataque;
     compromised L0 6 topicos (propios `c{k}`), QoS 0.48, retain 0.20,
     payload 51.3; compromised L1 QoS 0.50, retain 0.20, payload 33.2;
     compromised L2 400 ataque (control nulo por diseno); subscribe L0/L1/L2
     50/25/16 SUBSCRIBE de ataque y 400 publishes benignos.
4. **Criba <=1 % (solo ventanas benignas):** AE12 centralizado Keras entrenado
   en `conf42_ben_a` (escalador propio, sigma=0 -> escala 1 en
   `topic_len_mean`, `topic_depth_mean`, `retain_ratio`), tau tie-aware 0.8 FA/h
   en `conf42_ben_c` (61 FA / 76.61 h), semillas 42-51, alarma score >= tau.
   Puntuadas 3 632 ventanas benignas: 656 de los 16 base + 2 976 de los tramos
   pre-cambio de los 90 atacantes (ventanas con indice < f_idx//50, donde f_idx
   cuenta los eventos previos a la fase post). No se puntuaron las 742 ventanas
   con etiqueta de ataque ni las 765 ventanas post (23 benignas + 742 ataque).

   | Semilla | tau | FA cal | Bloque benigno sobre tau | Pre-atacantes | Base | conf42_ben_b |
   |---|---|---|---|---|---|---|
   | 42 | 0.33564 | 61 | 0.2753 % (10/3632) | 0.0000 % | 1.5244 % (10 churn/16) | 0.1312 % |
   | 43 | 0.274188 | 61 | 0.0826 % (3/3632) | 0.0000 % | 0.4573 % (3 churn/16) | 0.1664 % |
   | 44 | 0.178616 | 61 | 0.2203 % (8/3632) | 0.0000 % | 1.2195 % (8 churn/16) | 0.1312 % |
   | 45 | 0.103896 | 61 | 0.2478 % (9/3632) | 0.0000 % | 1.3720 % (8 churn/16, 1 no churn) | 0.1253 % |
   | 46 | 0.10869 | 61 | 0.1652 % (6/3632) | 0.0000 % | 0.9146 % (6 churn/16) | 0.1273 % |
   | 47 | 0.236229 | 61 | 0.0826 % (3/3632) | 0.0000 % | 0.4573 % (3 churn/16) | 0.1331 % |
   | 48 | 0.278866 | 61 | 0.1101 % (4/3632) | 0.0336 % | 0.4573 % (3 churn/16) | 0.1508 % |
   | 49 | 0.124698 | 61 | 0.1377 % (5/3632) | 0.0000 % | 0.7622 % (5 churn/16) | 0.1762 % |
   | 50 | 0.221176 | 61 | 0.1101 % (4/3632) | 0.0000 % | 0.6098 % (4 churn/16) | 0.1253 % |
   | 51 | 0.0910583 | 61 | 0.2203 % (8/3632) | 0.0672 % | 0.9146 % (5 churn/16, 1 no churn) | 0.1997 % |

   **Criterio registrado (<=1 % de las ventanas benignas del bloque en cada
   semilla): PASA en las 10 semillas** (0.08-0.28 %).

   Observacion descriptiva: el subconjunto de los 16 base por separado supera
   1 % en 3 semillas (42, 44, 45: 1.52 %, 1.22 %, 1.37 %). Las ventanas sobre
   tau son, salvo 2 casos, la ventana de transicion del churn benigno
   (`t{k}`->`d{k}`, `distinct_topics` 6-8 y `topic_entropy` ~2.0-3.0): los base
   tienen sesiones cortas (41 ventanas por cliente) por lo que esa ventana pesa
   1/41 frente a 1/399 en `conf42_ben_*`; el generador benigno es el mismo.

## Parada

Se reporta y se para. **No se han puntuado ventanas de ataque ni se ha
entrenado FL/local-only.** Siguiente paso solo tras autorizacion expresa.
