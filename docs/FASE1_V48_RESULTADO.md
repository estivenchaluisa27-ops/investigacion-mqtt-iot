# Enmienda 48 — Reconstruccion, INT8 y paridad (PARADA por paridad)

**Estado: PARADO en paridad FP32/INT8.** No se midio en placa ni se toco el
firmware. Todo es PRELIMINAR; los modelos se eligieron por su FA/h en
`conf42_ben_b`, que no es una estimacion independiente.

## 1. Reconstruccion determinista (autorizada, solo 2 modelos)

Mismo codigo (`src/fase1_v47_fl.py`), datos (`conf42_ben_a`), particiones
(`partition_v47.json`), semillas e hiperparametros de la Enmienda 47.

| Modelo | Configuracion | Pesos / escalador / tau_k / hashes | Verificacion por cliente |
|---|---|---|---|
| `fedavg_s45` | noniid_K5, semilla 45, escalador agregado | `out/fase1_v48_deploy/{models,weights,scalers,tau_k,hashes_fedavg_s45.json}` | 218/218 filas exactas (128 `fa_rate` + 90 `coverage`), max diff 0.0; tau_k 5/5 nodos exactos (max diff 0.0) |
| `local_s42_n0` | noniid_K5, semilla 42, nodo 0, escalador del nodo | `out/fase1_v48_deploy/{models,weights,scalers,tau_k,hashes_local_s42_n0.json}` | 59/59 filas exactas (38 `fa_rate` + 21 `coverage`), max diff 0.0; tau_k nodo 0 exacto (max diff 0.0) |

Hashes SHA-256: `fedavg_s45` keras `4d191ce708e3619868623080f02dd29f2ecf487a3279fbd5606224fa6e617287`, pesos logicos `df79dd601db7dbb9c9c0bdee6228216c3a89f4394581d73d266c3db6ee1536ad`; `local_s42_n0` keras `29f268e21221216905c9bf7622cfefe492b0ba8f3ef006c5c1789a2d4bf90899`, pesos logicos `2e6d0ebdfa382f82c593a7e54e7adf2a432bbe11e013d81013dd4966945be6dd` (ver `hashes_*.json` para el resto).

Nota de transparencia: la primera verificacion de `local_s42_n0` marcó 15
diferencias en `coverage`. La causa fue un error de alineacion en mi script de
verificacion (se pasaban scores de todas las ventanas de ataque del nodo a
`client_coverage` con solo las filas post-cambio); se corrigio re-puntuando
directamente las filas post del nodo desde los artefactos guardados, sin
reentrenar y sin probar otras semillas. Con la alineacion correcta: 59/59
filas exactas (`verify_local_s42_n0.json`).

## 2. Seleccion (ya declarada)

Regla benigna sin ataques sobre `conf42_ben_b`: FedAvg semilla 45
(0.997 FA/h, 79/79.26 h) y local semilla 42 nodo 0 (0.540 FA/h, 14/25.91 h).
**Su FA/h en `conf42_ben_b` no es una estimacion independiente** (fue el
criterio de seleccion).

## 3. INT8 y tau benigno

`src/fase1_v48_int8.py`, INT8 full-integer post-entrenamiento (TFLite), 512
ventanas benignas equiespaciadas de `conf42_ben_a` como representativas.
Tamanio de ambos `.tflite`: **9 056 B**. τ tie-aware 0.8 FA/h calibrado
**solo con `conf42_ben_c`** (51 072 ventanas, 76.6113 h):

| Modelo | τ FP32 | τ INT8 | FA cal FP32/INT8 | p95 FP32 | p95 INT8 |
|---|---|---|---|---|---|
| `fedavg_s45` | 3.51281571 | 4.52511930 | 61 / 61 | 1.070116 | 1.071357 |
| `local_s42_n0` | 4.19453295 | 4.50318956 | 61 / 61 | 3.098662 | 3.151631 |

## 4. Paridad FP32 vs INT8 en `conf42_ben_b` (51 072 ventanas) — FALLA

Criterios fijados antes: coincidencia >= 99.9 %; alarmas FP32 cubiertas por
INT8 >= 95 %; Pearson >= 0.999.

| Modelo | Coincidencia | Alarmas FP32 / INT8 | Cobertura de alarmas FP32 por INT8 | Pearson | p99 abs diff | Veredicto |
|---|---|---|---|---|---|---|
| `fedavg_s45` | 99.9726 % (pasa) | 81 / 83 | **92.59 %** (falla <95 %) | **0.980636** (falla <0.999) | 0.013123 | **NO CUMPLE** |
| `local_s42_n0` | 99.9197 % (pasa) | 15 / 54 | **93.33 %** (falla <95 %) | **0.815609** (falla <0.999) | 0.120413 | **NO CUMPLE** |

Ambos modelos incumplen dos de los tres criterios. Segun la Enmienda 48:
**se reporta y se PARA**. No se ejecuto la paridad PC/placa, ni mediciones en
ESP32-S3 (flash/arena/SRAM/latencia), ni se modifico el firmware para INA219.

## 5. Artefactos

- `out/fase1_v48_deploy/`: modelos `.keras`, pesos `.npz`, escaladores JSON,
  tau_k JSON, hashes y verificaciones.
- `out/fase1_v48_int8/`: `*.tflite`, `*_parity.json`,
  `*_board_sample.csv` (muestra benigna 4096+4096 preparada; no enviada).
- `src/fase1_v48_reconstruct.py`, `src/fase1_v48_int8.py`.
