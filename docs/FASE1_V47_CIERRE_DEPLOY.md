# Enmienda 47 — Cierre FL y despliegue: selección benigna y bloqueo de pesos

Estado: **PRELIMINAR / BLOQUEADO** (2026-01-01). No se ha reentrenado nada.

## 1. Heterogeneidad entre nodos

Documentada en `docs/FASE1_V47_HETEROGENEIDAD.md` (tablas por nodo para
NO-IID K=5, K=3 e IID round-robin; `eta^2` sin p; asignación de cal/prueba/
ataque; alarmas soportadas τ_k). Fuente: `out/fase1_v47_fl/partition_v47.json`.

## 2. Regla de selección benigna (sin ataques)

Los modelos del estudio FL **no se guardaron a disco** durante la ejecución
(`src/fase1_v47_fl.py` no contenía `model.save`); en `out/fase1_v47_fl/` solo
están `results.json`, `per_seed_rows.csv`, `tau_k.csv`, `train.log` y las
particiones. Por tanto la selección solo puede usar las métricas benignas ya
guardadas por semilla (`per_seed_rows.csv`, bloque benigno de prueba
`conf42_ben_b`, 128 clientes, 79.26 h, `metric = fa_rate`):

- **FedAvg:** entre las 10 semillas (42–51) del brazo `fedavg`, K=5 no-IID,
  escalador agregado, se elige el menor FA/h agrupado por horas en
  `conf42_ben_b` (suma de alarmas / suma de horas). Empate: menor semilla.
- **Local-only:** entre los 50 pares (semilla 42–51 × nodo 0–4) del brazo
  `local`, K=5 no-IID, se elige el menor FA/h agrupado por horas de sus
  clientes de prueba benigna asignados a ese nodo. Empate: menor semilla,
  luego menor nodo.

Resultado de la regla (solo datos benignos; ningún dato de ataque):

| Brazo | Candidato elegido | FA/h benigna `conf42_ben_b` (alarmas/horas) | Alternativas relevantes |
|---|---|---|---|
| FedAvg global (K=5 no-IID, escalador agregado) | **semilla 45** | **0.997** (79 / 79.26 h) | rango semillas 0.997–1.337 |
| AE12 local (K=5 no-IID, escalador del nodo) | **semilla 42, nodo 0** | **0.540** (14 / 25.91 h) | rango nodos 0.540–1.986 |

Notas de la regla: usa `conf42_ben_b` (bloque benigno ya puntuado en FL) y no
usa ataques; no es confirmatoria. El FA/h local entre nodos no es directamente
comparable (distintas horas de C_k y distintos τ_k); se eligió por el criterio
declarado y queda constancia del confound. La semilla 45 de FedAvg y el par
(42, nodo 0) de local son los identificadores a materializar.

## 3. Bloqueo

Sin los pesos entrenados no se puede:

- convertir a INT8 los dos modelos elegidos (se necesita el `.keras` y su
  escalador);
- calibrar τ benigno INT8/FP32 sobre `conf42_ben_c`;
- verificar paridad float/INT8 y PC/placa;
- medir flash/arena/latencia en ESP32-S3;
- generar `model_data.c`/`model_config.h` ni compilar/flashear el firmware
  AE12 para la prueba de energía con INA219.

Reentrenar para regenerar los pesos está prohibido por la instrucción
("no reentrenes ni añadas variantes"). Además, verificar una reconstrucción
determinista contra el original no es posible bit a bit porque los scores
originales no se guardaron (solo las decisiones benignas por cliente en
`per_seed_rows.csv`, que sí permiten comparar alarmas por cliente).

Opciones para desbloquear (requieren decisión del usuario):

1. **Reconstruir determinísticamente** únicamente los dos modelos elegidos
   (semilla 45 FedAvg K=5 no-IID escalador agregado; semilla 42 nodo 0 local
   K=5 no-IID escalador del nodo) con el mismo código congelado
   (`src/fase1_v47_fl.py`), semillas y datos, sin cambiar arquitectura,
   hiperparámetros ni añadir variantes; después verificar que las alarmas
   benignas por cliente en `conf42_ben_b` coinciden exactamente con las filas
   guardadas de `per_seed_rows.csv` para esos dos modelos. Si no coinciden,
   parar y reportar.
2. No desplegar (FL queda cerrado como estudio simulado; sin artefactos en
   placa).

## 4. Criterios propuestos para la fase 3 (no ejecutados)

- Cuantización INT8 full-integer post-entrenamiento (TFLite) con dataset
  representativo de 512 ventanas benignas de `conf42_ben_a` (muestra
  equiespaciada determinista); entrada/salida int8.
- τ FP32 y τ INT8 calibrados **solo con benignos** (`conf42_ben_c`, 51 072
  ventanas, 76.61 h), tie-aware a 0.8 FA/h en cada representación; p95
  descriptivo.
- Paridad FP32/INT8 sobre benigno `conf42_ben_b` (51 072 ventanas):
  coincidencia de decisión ≥ 99.9 % con cada τ; de las ventanas que alarman
  en FP32, ≥ 95 % alarman en INT8; Pearson de scores ≥ 0.999 (p99 diff
  reportado).
- Paridad PC INT8 (TFLite) vs placa ESP32-S3 (TFLM) sobre muestra benigna
  (4 096 ventanas de `conf42_ben_c` + 4 096 de `conf42_ben_b`): max abs diff
  ≤ 1e-4 y Pearson ≥ 0.99999; si falla, reportar y parar.
- Placa: flash de la app (`idf.py size`), arena TFLM (`arena_used_bytes`),
  SRAM interna libre antes/después de `infer_init`, latencia p50/p95 de
  `infer_score_scaled` sobre ≥ 1 000 inferencias en modo bench local (sin
  Wi-Fi), y firmware con fases IDLE/WORK × 3 repeticiones de 1 000
  inferencias para sincronizar INA219 (Wi-Fi apagado, reposo restado);
  energía real no medible aquí sin INA219 ([[POR MEDIR]]).
