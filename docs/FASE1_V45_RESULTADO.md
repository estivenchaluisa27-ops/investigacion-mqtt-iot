# Enmienda 45 — Paridad INT8 de `ae9_l`: diagnóstico, dos esquemas y decisión

> Registro previo: `docs/FASE1_PROTOCOLO.md` (Enmienda 45, commit `c8f2d6d`, 2027-01-01 17:25 -05:00). Sin cambiar arquitectura, entradas ni pesos de `ae9_l`: solo cuantización post-entrenamiento y umbral INT8 calibrado con benignos. V1 intacta; sin captura; sin reentrenar.

## 1. Diagnóstico (esquema 0 = full-int8 actual, `out/fase1_v45_ae9_int8/diagnostico.json`)

Muestra: 5 000 benignos puntuables de calibración `conf42_ben_c+d`.

| Causa medida | Semilla 42 | Semilla 43 | Semilla 44 |
|---|---|---|---|
| Rango de entrada int8 `[-1.85, 5.77]` (escala 0.0299, zp −66); saturación en cal benigna | 0.11 % | 0.11 % | 0.11 % |
| Rango de reconstrucción float (p0.1 / p99.9 / max) | −1.83 / 5.46 / 7.24 | −1.86 / 5.42 / 7.23 | −1.84 / 5.42 / 7.43 |
| Rejilla de salida int8 (paso 0.030) | `[-1.89, 5.77]` | `[-1.87, 5.82]` | `[-1.85, 5.77]` |
| Solo redondear la **salida** a la rejilla int8: Pearson / ratio mediano de score | 0.9998 / 1.25× | 0.9995 / 1.31× | 0.9945 / 7.41× |
| Solo redondear la **entrada** a la rejilla int8: Pearson / ratio mediano | 0.987 / 1.03× | 0.674 / 1.04× | 0.994 / 1.001× |
| **Full-int8 real**: Pearson float/INT8 / ratio mediano de score | 0.589 / 7.8× | 0.283 / 5.4× | 0.080 / 76.7× |
| Con `tau_float`: FA en 5 000 cal (float → INT8) | 5 → 17 | 5 → 25 | 6 → 47 |

- **Saturación de entrada**: 0.11 % en benigno de calibración; el representativo de 512 (linspace de `conf42_ben_a` fit) no cubre la cola benigna extrema (máx 5.77 vs 10.18 del fit). No explica la caída.
- **Paso de salida**: 0.030 frente a scores float diminutos (medianos 3.2e-4 / 2.5e-4 / 1.0e-5). El redondeo de salida por sí solo infla el score mediano 1.25–7.41×.
- **Causa principal**: cuantización de activaciones intermedias (escalas por tensor: enc1 0.0145, enc2 0.0251, bottleneck 0.0478, dec1 0.0445, dec2 0.0363) propagada a una salida int8 de paso 0.030; los pesos ya están int8 por canal. Además el intento anterior aplicó `tau_float` sobre scores INT8 sin recalibrar.

## 2. Esquemas probados (máximo 2, registrados antes de convertir)

| | S1 — INT8 completo, rep 4096 | S2 — 16x8, rep 4096 |
|---|---|---|
| Conversión | `TFLITE_BUILTINS_INT8`, I/O int8 | `EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8`, I/O int16 |
| Representativo | 4 096 ventanas benignas de `conf42_ben_a` fit: 2 048 uniformes + 2 048 del 10 % más extremo por `max|z|` (102 clientes, sin calibración ni ataque) | mismo |
| Rango de entrada | `[-2.27, 8.27]` (escala 0.0413, zp −73) | `[-8.255, 8.254]` (escala 0.00025192, zp 0; int16) |
| Rango de salida | `[-2.28, 8.33]` (escala 0.0413–0.04165) | `[-8.29, 8.29]` (escala 0.000253–0.000255) |
| Tamaño `.tflite` | 15 384 B | 18 184 B |

Cada esquema calibró su `tau_INT8` solo con benignos `conf42_ben_c+d` (148,706 h puntuables; tie-aware a 0.8 FA/h realizada; 118 FA en cal = 0.794 FA/h en las 3 semillas). `tau_float` congelado de Enmienda 44. Evaluación: 89 472 ventanas puntuables (52 992 benignas de `conf42_ben_b+val11` + 36 480 de ataque de `attack_val8..12+conf42_attack`).

### Resultado por semilla

| Esquema | Semilla | `tau_INT8` | Acuerdo float/esquema (89 472 vent.) | Discrepancias (benigno / ataque) | Float alarms | % de alarmas float también alarmadas por el esquema | FA/h benigna eval: float → esquema | Pearson (cal) |
|---|---|---|---|---|---|---|---|---|
| **S1 INT8 full** | 42 | 0.16629 | 97.360 % (2 362 dis) | 14 / 2 348 | 14 152 | **99.41 %** | 0.475 → 0.402 | 0.956 |
| **S1 INT8 full** | 43 | 0.11782 | 97.632 % (2 119 dis) | 11 / 2 108 | 12 856 | **99.49 %** | 0.572 → 0.633 | 0.978 |
| **S1 INT8 full** | 44 | 0.0072108 | 92.958 % (6 301 dis) | 16 / 6 285 | 10 371 | **99.85 %** | 0.158 → 0.231 | 0.316 |
| **S2 16x8** | 42 | 0.16138 | 97.376 % (2 348 dis) | 11 / 2 337 | 14 152 | **99.62 %** | 0.475 → 0.390 | 0.967 |
| **S2 16x8** | 43 | 0.11688 | 97.651 % (2 102 dis) | 10 / 2 092 | 12 856 | **99.56 %** | 0.572 → 0.621 | 0.991 |
| **S2 16x8** | 44 | 0.0054403 | 92.912 % (6 342 dis) | 10 / 6 332 | 10 371 | **99.94 %** | 0.158 → 0.207 | 0.339 |

### Criterio registrado (deben cumplirlo las 3 semillas)

| Criterio | S1 | S2 |
|---|---|---|
| (a) coincidencia de decisiones float/esquema ≥ 99.9 % | **NO** (95.98 % media; 92.96–97.63 %) | **NO** (95.98 % media; 92.91–97.65 %) |
| (b) ≥ 95 % de las ventanas que alarma float también alarmadas | **SÍ** (99.41–99.85 %) | **SÍ** (99.56–99.94 %) |
| **Veredicto por semilla** | falla en las 3 | falla en las 3 |

Lectura: en benigno la coincidencia sí supera 99.9 % (discrepancias 10–16 de 52 992 ventanas = 99.97–99.98 %). El fallo está en las ventanas de ataque: el esquema añade 2 092–6 342 alarmas extra respecto a float (saturación de entrada en ataque: `z` llega a 294.8 y el 4.2 % de los valores exceden 8.3; en semilla 44 el score cuantizado mínimo ~0.005–0.007 es comparable a `tau_float` 0.0043). No falta detección de alarmas float (b se cumple), sobra alarma del modelo cuantizado sobre ataque, lo que rompe la paridad de decisión.

## 3. Decisión (regla registrada)

- **Ninguno de S1/S2 cumple (a) y (b) en las 3 semillas.**
- Por la regla de Enmienda 45: **se usa AE12 para el estudio** (FL, placa, energía); `ae9_l` de 9 señales queda como **resultado exploratorio** y no se despliega.
- Tiempo consumido: registro 17:25 -05:00 → conversión/evaluación terminada 17:29:35 -05:00 (**< 5 min** de las 4 h de límite).
- Nota para decisión del usuario: si el criterio de (a) se interpretara únicamente sobre ventanas benignas, S1 y S2 lo cumplirían (99.97–99.98 %) y (b) también; la no conformidad registrada proviene de las ventanas de ataque. No se cambió el criterio tras ver resultados.

## 4. Evidencia

- `src/fase1_v45_int8_diag.py`, `out/fase1_v45_ae9_int8/diagnostico.json`
- `src/fase1_v45_int8_schemes.py`, `out/fase1_v45_ae9_int8/summary_schemes.json`, `out/fase1_v45_ae9_int8/S1_int8_full_rep4096/*.tflite`, `out/fase1_v45_ae9_int8/S2_16x8_rep4096/*.tflite`
- Registro en `docs/FASE1_PROTOCOLO.md` (Enmienda 45, commit `c8f2d6d`).
