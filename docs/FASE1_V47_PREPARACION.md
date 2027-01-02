# Enmienda 47 — Preparacion FL (particiones v47 y codigo), 2027-01-01

Estado: **PRELIMINAR**. **No se ha entrenado local-only ni FedAvg y no se ha
puntuado ninguna ventana (ni benigna ni de ataque) con ningun modelo.**
Solo particiones y codigo con pruebas unitarias.

## 1. Particiones v47 (`out/fase1_v47_fl/partition_v47.json`)

Generadas con `src/fase1_v47_partition.py` (no modifica `fase1_v46_partition.py`).
Perfil por cliente = medianas de `publish_rate`, `payload_len_mean`,
`topic_entropy`. NO-IID KMeans(`random_state=42`, `n_init=10`) sobre el perfil
estandarizado con `conf42_ben_a` (128 clientes). Calibracion `conf42_ben_c` y
prueba benigna `conf42_ben_b` (solo; `val11` excluido) al centroide mas cercano.
Atacantes (`attack_conf47`, 90): perfil con SOLO sus ventanas pre-cambio
(`window_index < f_idx//50`; 2 976 ventanas, 26-41 por atacante) y centroide mas
cercano. IID control = round-robin por `client_id` ordenado (K=5); atacantes
`k = idx mod 5`.

| Particion | Nodos (train) | Tamanos train | Cal clientes/ventanas/h | Prueba benigna cli/vent/h | Atacantes por nodo | Primarios (80) por nodo | Post ventanas primarias | Alarmas tau_k 0.8 FA/h |
|---|---|---|---|---|---|---|---|---|
| noniid K=5 | 0..4 | 30/30/18/22/28 | 25/9975/16.79; 31/12369/21.40; 27/10773/15.81; 22/8778/9.07; 23/9177/13.55 | 38/15162/25.91; 28/11172/18.98; 22/8778/13.52; 21/8379/9.06; 19/7581/11.78 | 21/16/17/20/16 | 18/15/14/19/14 | 158/127/117/162/118 | **13/17/12/7/10** |
| noniid K=3 | 0..2 | 46/51/31 | 48/19152/31.09; 47/18753/32.00; 33/13167/13.53 | 58/23142/38.70; 44/17556/29.42; 26/10374/11.13 | 36/24/30 | 31/22/27 | 266/187/229 | **24/25/10** |
| iid_rr K=5 | 0..4 | 26/26/26/25/25 | 26/10374/15.58; 26/10374/16.60; 26/10374/15.11; 25/9975/15.01; 25/9975/14.32 | 26/10374/15.94; 26/10374/15.53; 26/10374/16.16; 25/9975/15.83; 25/9975/15.79 | 18/18/18/18/18 | 20/19/19/19/19 | 140/137/134/137/134 | 12/13/12/12/11 |

- Totales verificados en las 3 particiones: cal 128 clientes (51 072 ventanas),
  prueba benigna 128 clientes (51 072 ventanas, 79.26 h), ataque 90 clientes
  (765 ventanas post), primarios 80 clientes / **682 ventanas post** /
  659 etiqueta ataque; celda control nulo `compromised|L2` = 10 clientes,
  83 ventanas post, reportada aparte.
- Alarmas tau_k coinciden con la Enmienda 47: **13/17/12/7/10** (K=5) y
  **24/25/10** (K=3).
- Heterogeneidad eta^2 SIN valores p (se elimino Kruskal-Wallis): K=5
  publish_rate 0.568, payload_len_mean 0.686, distinct_topics 0.833,
  topic_entropy 0.833; K=3 0.720 / 0.006 / 0.758 / 0.757; IID round-robin
  <=0.063 (payload 0.063). Profundidad 3 del topico en todos los bloques
  conf42/attack_conf47.
- Solapes train/cal/test/ataque = 0 en todas las combinaciones.

## 2. Codigo del estudio (`src/fase1_v47_fl.py`)

Implementa las reglas congeladas sin ejecutar nada:
- AE12 (2 164 parametros; verificado en test), 10 semillas 42-51; local-only
  20 epocas; FedAvg 20 rondas x 1 epoca, promedio ponderado por n_k, **Adam
  nuevo en cada nodo y ronda**; barajado con semilla `seed*1000 + r*10 + k`.
- Escalador local por nodo (desv < 1e-8 -> 1) y escalador FedAvg agregado solo
  con `n_k`, `mean_k`, `var_k`; brazo secundario FedAvg con escalador local
  (solo K=5 no-IID).
- tau_k tie-aware 0.8 FA/h en C_k; p95 solo descriptivo.
- Cobertura: 80 clientes primarios, ventanas post-cambio; FA/h en
  `conf42_ben_b` (128 clientes, 79.26 h); Delta = FedAvg - local; media por
  cliente sobre 10 semillas; IC95 bootstrap B=10 000, semilla 20270101,
  estratificado por celda (8 celdas x 10) para cobertura y bootstrap de
  clientes benignos ponderado por horas para FA/h.
- Secundarios: Delta por celda (9, incl. `compromised|L2`), Delta por semilla,
  tau p95, K=3 e IID.
- Veredicto con el orden predefinido de Enmienda 47 (fedavg_relevante /
  local_relevante / equivalentes / no_concluyente_o_compromiso).
- Salvaguarda: sin `--train` el modulo solo imprime la configuracion y sale;
  no lee datos, no construye modelos, no puntua.

## 3. Pruebas (`tests/test_fase1_v47_fl.py`)

18 tests unittest OK (sin entrenar):
- Escalador local sigma=0 -> escala 1; escalador agregado = estadisticos
  agrupados exactos; independencia de orden; promedio ponderado de pesos.
- Tau tie-aware y alarmas soportadas; cobertura y FA/h por cliente.
- Delta pareado por cliente, bootstrap estratificado por celda y ponderado por
  horas (determinista, contiene la estimacion), 4 reglas de veredicto.
- Alineacion de scores por nodo en `_eval_method`.
- Particiones v47: totales, alarmas tau_k, eta^2 sin p, solapes 0, AE12
  2 164 parametros.

## 4. Parada

No se ejecuta entrenamiento FL ni se puntuan ventanas de ataque. El siguiente
paso (`python -m src.fase1_v47_fl --train`) requiere autorizacion explicita.
