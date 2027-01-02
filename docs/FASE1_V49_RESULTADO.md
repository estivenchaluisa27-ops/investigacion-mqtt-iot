# Enmienda 49 — FP32 TFLite, paridad, ESP32-S3 y firmware INA219 (PRELIMINAR)

**Estado:** pasos 1, 2 y 3 completados; paso 4 firmware listo y probado por marcadores; energía real **[[POR MEDIR]]** (sin INA219 conectado). No se entrenó ni se ensayaron más esquemas de cuantización. Todo lo de placa es preliminar.

## 1. TFLite FP32 y paridad Keras/TFLite (`src/fase1_v49_fp32.py`)

Conversión `TFLiteConverter.from_keras_model` sin optimizaciones (float32) de los dos `.keras` guardados en la Enmienda 48. τ Keras y τ TFLite FP32 calibrados solo con benignos `conf42_ben_c` (51 072 ventanas, 76.6113 h) a 0.8 FA/h tie-aware.

| Modelo | `.tflite` FP32 | τ Keras | τ TFLite FP32 | Coincidencia `conf42_ben_b` | Alarmas Keras/TFLite | Cubiertas por TFLite | Pearson | max abs diff | Veredicto |
|---|---|---|---|---|---|---|---|---|---|
| `fedavg_s45` | 11 888 B | 3.51281571 | 3.51281582 | **100 %** | 81 / 81 | **100 %** | **1.00000000** | 1.79e-6 | **PASA** |
| `local_s42_n0` | 11 888 B | 4.19453295 | 4.19453441 | **100 %** | 15 / 15 | **100 %** | **1.00000000** | 6.55e-6 | **PASA** |

FA en calibración `conf42_ben_c`: 61/61 alarmas con ambos τ. Criterios (coincidencia ≥99.9 %, alarmas Keras cubiertas ≥95 %, Pearson ≥0.999): **cumplidos en ambos**.

## 2. Paridad PC/placa FP32 en ESP32-S3 (COM3)

TFLM AE12 FP32; muestra benigna de 4 096 (`conf42_ben_c`) + 4 096 (`conf42_ben_b`) ventanas, índices equiespaciados, enviadas por UART0 en modo lab. Criterios fijados: max abs diff ≤1e-4 y Pearson ≥0.99999.

| Modelo | n | max abs diff | Pearson | Veredicto |
|---|---|---|---|---|
| `fedavg_s45` FP32 | 8 192 | **1.148e-6** | **1.00000000** | **PASA** |
| `local_s42_n0` FP32 | 8 192 | **4.255e-6** | **1.00000000** | **PASA** |

## 3. Recursos, latencia y firmware en ESP32-S3

ESP32-S3 N16R8, ESP-IDF v6.1.1, TFLM AE12, modo lab (`MQTTSTF_LAB=1`); Wi-Fi y MQTT **no inicializados** (`wifi=off`). Latencia: 3 repeticiones × 1 000 inferencias = 3 000 invocaciones medidas por inferencia con `esp_timer_get_time`; percentiles por numpy linear (coinciden con los del firmware).

| Configuración | Flash app bin | Libre partición | `.tflite` | Arena usada | Arena reservada | Heap interno pre → post | Delta pico heap modelo | Arena + heap delta | Stack HWM | Latencia p50 / p95 (µs) | Media / min / max (µs) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `fedavg_s45` **FP32** | 966 832 B | 81 744 B | 11 888 B | 1 288 B | 32 768 B | 275 571 → 275 439 B | **132 B** | 1 420 B | 1 044 B | **131 / 132** | 131.2 / 130 / 155 |
| `local_s42_n0` **FP32** | 966 848 B | 81 728 B | 11 888 B | 1 288 B | 32 768 B | 275 571 → 275 439 B | **132 B** | 1 420 B | 1 044 B | **131 / 132** | 131.2 / 130 / 163 |
| `fedavg_s45` **INT8**<br>*sin paridad, solo referencia de coste* | 964 128 B | 84 448 B | 9 056 B | 2 108 B | 32 768 B | 275 571 → 275 439 B | **132 B** | 2 240 B | 724 B | **124 / 125** | 124.6 / 124 / 232 |
| `local_s42_n0` **INT8**<br>*sin paridad, solo referencia de coste* | 964 128 B | 84 448 B | 9 056 B | 2 108 B | 32 768 B | 275 571 → 275 439 B | **132 B** | 2 240 B | 724 B | **119 / 120** | 119.6 / 119 / 217 |

Notas de recursos:
- `arena_used` = `MicroInterpreter::arena_used_bytes()`; la arena estática reservada es 32 768 B para ambos (presupuesto común).
- SRAM pico atribuible a la inicialización/modelo: heap interno libre antes→después de `infer_init` = **132 B** en las cuatro configuraciones; `heap_min` previo 243 540 → post 243 408 B (misma diferencia 132 B; el mínimo histórico previo ya incluía el arranque). Estado de pilas: stack HWM reportado 1 044 B (FP32) / 724 B (INT8) de una pila de tarea principal de 3 584 B.
- Flash medido = `esp32s3_node.bin` del build real; la diferencia FP32/INT8 es de 2 704–2 720 B en la app (el `.tflite` INT8 es 2 832 B menor). Build de producción sin `MQTTSTF_LAB` también compila (`build_production_check.log`, bin 964 128 B).
- INT8 **no tiene paridad** (Enmienda 48: falla FP32/INT8); sus cifras son **solo referencia de coste**. No se usan para decisión.
- **Alcance de latencia y energía:** miden SOLO `infer_score_scaled` (para INT8 incluye cuantización de entrada, `Invoke`, descuantización y MSE). **No incluyen extracción de features ni escalado raw**; la extracción de features no se midió aparte.

## 4. Firmware INA219 (FP32 e INT8) — preparado y probado por marcadores

Firmware AE12 en `firmware/main/` (modo `MQTTSTF_LAB=1`):
- Arranque lab: Wi-Fi/MQTT apagados; imprime `LAB_BOOT ... wifi=off`, `LAB_GOLDEN`.
- Comando `BENCH`: fase de latencia (3×1 000 inferencias, vuelca `LAT_RAW` y estadísticas) y fase de energía: 3 repeticiones de
  `ENERGY_IDLE_START rep=r ms=5000` → reposo 5 s → `ENERGY_IDLE_END rep=r` → `ENERGY_WORK_START rep=r n=1000` → 1 000 inferencias sin UART dentro de la ventana → `ENERGY_WORK_END rep=r duration_us=... checksum=...` → `BENCH_DONE`.
- Duraciones WORK verificadas (1 000 inferencias): FP32 130 343/130 325/130 325 µs (`fedavg_s45`) y 130 331/130 314/130 314 µs (`local_s42_n0`); INT8 123 751/123 646/123 726 µs y 118 723/118 638/118 648 µs. 3 repeticiones y 1 000 inferencias por repetición confirmadas en las cuatro configuraciones; marcadores en `serial.log` y `energy_markers` de `metrics.json`.
- Cálculo con reposo restado listo en `src/fase1_v49_energy_ina.py`: recibe CSV INA219 (`time_s,current_ma,voltage_v`) y marcas `ENERGY_*` sincronizadas; calcula `P_idle`, `P_work`, `E_net = (P_work − P_idle) × t_work` y `E_net / n` por repetición. Probado con CSV sintético (400 µJ/inferencia esperado y obtenido).
- **Energía real: [[POR MEDIR]]** — no hay INA219 conectado. No se inventan cifras.

## 5. Artefactos y reproducibilidad

- `src/fase1_v49_fp32.py` → `out/fase1_v49_fp32/{model}_fp32_parity.json`, `*.tflite`.
- `src/fase1_v49_export.py` → `firmware/main/{model_data.c,model_data.h,model_config.h}` y copias en `out/fase1_v49_board/{model}_{dtype}/`.
- `src/fase1_v49_board.py` → por config: `serial.log`, `latency_raw.csv`, `metrics.json`, y para FP32 `board_parity.json`.
- `src/fase1_v49_summary.py` → `out/fase1_v49_board/summary.json`.
- Build/flash logs en `out/fase1_v49_board/{build,flash}_<config>.log`; build de producción en `build_production_check.log`.
- `src/fase1_v49_energy_ina.py` listo para INA219; salida por defecto `out/fase1_v49_board/energy_ina.json`.
- El firmware en `firmware/main/` quedó con la última configuración generada (`local_s42_n0_int8`, INT8 sin paridad) y el build de producción compila; para desplegar cualquiera de las 4 configuraciones regenerar con `src.fase1_v49_export --model ... --dtype ...` (las copias de cada `model_data.c`/`model_config.h` están en `out/fase1_v49_board/<config>/`) antes de compilar/flashear.
