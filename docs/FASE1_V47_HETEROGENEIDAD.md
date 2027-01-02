# Enmienda 47 — Tabla de heterogeneidad entre nodos (FL cerrado)

**Estado: PRELIMINAR.** Datos benignos de entrenamiento `conf42_ben_a`
(128 clientes, 51 072 ventanas). Perfil por cliente = medianas de
`publish_rate`, `payload_len_mean`, `topic_entropy`. Particiones NO-IID:
KMeans(`random_state=42`, `n_init=10`) sobre el perfil estandarizado; control
IID: round-robin por `client_id` ordenado. Fuente:
`out/fase1_v47_fl/partition_v47.json` (sin reentrenar; el FL está cerrado).
`eta^2` sin valores p (se eliminó Kruskal-Wallis de la Enmienda 46). Las
medianas son de clientes del nodo (mediana de las medianas por cliente).

## NO-IID K=5 (principal)

| Nodo | Clientes | Ventanas | Horas | publish_rate | payload_len_mean | distinct_topics | topic_entropy | interval_mean_ms | qos_mean | subscribe_rate |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 30 | 11970 | 20.43 | 7.743 | 20.480 | 3 | 1.563 | 126.694 | 0.150 | 0.322 |
| 1 | 30 | 11970 | 20.14 | 7.820 | 20.690 | 4 | 1.965 | 125.480 | 0.140 | 0.325 |
| 2 | 18 | 7182 | 10.57 | 9.401 | 28.050 | 3 | 1.566 | 104.367 | 0.180 | 0.391 |
| 3 | 22 | 8778 | 9.20 | 12.948 | 21.550 | 3 | 1.566 | 75.755 | 0.180 | 0.539 |
| 4 | 28 | 11172 | 16.37 | 9.229 | 27.140 | 4 | 1.966 | 106.306 | 0.190 | 0.384 |

Asignación de otros bloques (conteo de clientes por nodo): calibración
`conf42_ben_c` 25/31/27/22/23; prueba benigna `conf42_ben_b` 38/28/22/21/19;
ataque `attack_conf47` 21/16/17/20/16 (primarios 18/15/14/19/14).
Alarmas que sostienen τ_k a 0.8 FA/h en C_k: **13/17/12/7/10**.
Horas de calibración por nodo: 16.79/21.40/15.81/9.07/13.55 h.

`eta^2` (sin p): `publish_rate` **0.568**, `payload_len_mean` **0.686**,
`distinct_topics` **0.833**, `topic_entropy` **0.833**,
`inter_arrival_mean_ms` 0.468, `qos_mean` 0.020, `subscribe_rate` 0.568.
**Los clientes difieren claramente entre nodos** (heterogeneidad alta en tasa,
payload y tópicos; baja en QoS).

## NO-IID K=3 (ablación)

| Nodo | Clientes | Ventanas | Horas | publish_rate | payload_len_mean | distinct_topics | topic_entropy | interval_mean_ms | qos_mean | subscribe_rate |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 46 | 18354 | 30.22 | 8.148 | 22.840 | 3 | 1.565 | 120.449 | 0.180 | 0.338 |
| 1 | 51 | 20349 | 33.47 | 8.328 | 23.380 | 4 | 1.966 | 117.837 | 0.140 | 0.346 |
| 2 | 31 | 12369 | 13.02 | 12.642 | 23.340 | 4 | 1.963 | 77.551 | 0.180 | 0.526 |

Asignación de otros bloques: calibración 48/47/33; prueba benigna 58/44/26;
ataque 36/24/30 (primarios 31/22/27). Alarmas que sostienen τ_k:
**24/25/10**. Horas de calibración: 31.09/32.00/13.53 h.
`eta^2`: `publish_rate` 0.720, `payload_len_mean` **0.006** (sin
heterogeneidad en payload en K=3), `distinct_topics` 0.758,
`topic_entropy` 0.757, `inter_arrival_mean_ms` 0.566, `qos_mean` 0.006,
`subscribe_rate` 0.720.

## IID control K=5 (round-robin)

| Nodo | Clientes | Ventanas | Horas | publish_rate | payload_len_mean | distinct_topics | topic_entropy | interval_mean_ms | qos_mean | subscribe_rate |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 26 | 10374 | 15.30 | 9.308 | 22.590 | 3 | 1.566 | 105.347 | 0.200 | 0.387 |
| 1 | 26 | 10374 | 15.61 | 8.526 | 23.140 | 4 | 1.962 | 115.041 | 0.140 | 0.355 |
| 2 | 26 | 10374 | 15.80 | 8.926 | 22.010 | 4 | 1.965 | 109.878 | 0.190 | 0.371 |
| 3 | 25 | 9975 | 14.93 | 9.241 | 25.820 | 4 | 1.964 | 106.286 | 0.120 | 0.384 |
| 4 | 25 | 9975 | 15.07 | 8.793 | 23.860 | 4 | 1.963 | 111.551 | 0.180 | 0.366 |

Asignación de otros bloques: calibración 26/26/26/25/25; prueba benigna
26/26/26/25/25; ataque 18/18/18/18/18 (primarios 20/19/19/19/19).
Alarmas que sostienen τ_k: 12/13/12/12/11. Horas de calibración:
15.58/16.60/15.11/15.01/14.32 h.
`eta^2`: `publish_rate` 0.002, `payload_len_mean` 0.063,
`distinct_topics` 0.020, `topic_entropy` 0.020,
`inter_arrival_mean_ms` 0.002, `qos_mean` 0.038, `subscribe_rate` 0.002.
Control sin heterogeneidad relevante entre nodos.

## Notas

- Limitación: nodos de tamaños y horas desiguales (9.20–20.43 h en K=5 train;
  calibración 9.07–21.40 h; prueba benigna 9.06–25.91 h); asignación de
  clientes de calibración/prueba por centroide más cercano.
- Fuente exacta de todas las cifras: `out/fase1_v47_fl/partition_v47.json`
  (sección `partitions[*].nodes[*].client_median` y `heterogeneity_eta2`).
