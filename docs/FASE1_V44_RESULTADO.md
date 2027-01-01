# Enmienda 44 — Resultado de la prueba corta: AE con señales por cliente (exploratoria, datos quemados)

> **Naturaleza:** exploratoria, datos ya quemados. No confirma nada, no captura, no entrena federado. V1 sigue congelada y V2 pausada. Registrada antes de entrenar en `docs/FASE1_PROTOCOLO.md` (commit `d86ba1f`) y nota `sigma=0` (commit `617f639`).

## 1. Qué se probó

AE denso entrenado solo con benignos sobre **9 señales por ventana y cliente**:
`s_cond` = MA4(payload_topic_eta2); `s_seq` = topic_repeat_run_mean_frac; y desviaciones por cliente `MA4(clip4(|x - mediana primeras 20| / sigma_global))` de `publish_rate`, `payload_len_mean`, `inter_arrival_mean_ms`, `qos_mean`, `retain_ratio`, `subscribe_rate`, y `topics` = media de las desviaciones de `distinct_topics` y `topic_entropy`. Escalas estimadas solo en `conf42_ben_c+d`. Subconjunto puntuable: `window_index >= 23`.

- **Arquitecturas (3 × 3 semillas 42/43/44):** `ae9_s` 9-16-8-4-8-16-9 (669 params), `ae9_m` 9-32-16-8-16-32-9 (1 969), `ae9_l` 9-64-32-8-32-64-9 (5 969).
- **Bloques (clientes disjuntos, verificado: 0 solapes):** entrenamiento `conf42_ben_a` (b42a, 128 clientes, 48 128 filas puntuables); calibración `conf42_ben_c+d` (b42c,b42d, 256 clientes, 148,706 h puntuables); selección de arquitectura (solo benignos) `val9+val10` (zm0,zp0, 128 clientes, 14,770 h); evaluación benigna `conf42_ben_b+val11` (b42b,zu0, 192 clientes, **82,120 h puntuables**, 52 992 filas); evaluación de ataque `attack_val8..12 + conf42_attack` (ay0..cc0,b42e; **344 clientes de ataque**: L2-seq 64, L2-cond 96, L2-drift 64, L2-takeover 64, L2-0 56 control nulo; 288 detectables).
- **Umbral solo en calibración** (`conf42_ben_c+d`), por modelo y semilla, misma regla `OR foreign_namespace_share > 0` para todos:
  - `OP-iguala` (comparación principal, «a igual FA/h realizada»): `threshold_at_fa_per_hour` tie-aware a 0.8 FA/h realizada en calibración (realizada exacta 0.787–0.794 FA/h en todos).
  - `OP-0.8b`: `threshold_cluster_bootstrap` (procedimiento HSD, B=400, alpha=0.95, objetivo 0.8 FA/h).
  - HSD y Alt-Z4 se recalibraron como copia sobre las mismas calibraciones (V1 intacto); sus umbrales V1 congelados se reportan como contexto.
- **Selección de arquitectura (sin mirar ataque):** menor FA/h media (3 semillas) en `val9+val10` con `tau_bootstrap`: `ae9_s` 0.587, `ae9_m` 0.812, **`ae9_l` 0.158 → seleccionada** (sin empate). No se cambió nada después.

## 2. Tabla principal — OP-iguala (umbral 0.8 FA/h realizada en calibración)

Evaluación benigna: 82,120 h puntuables (`conf42_ben_b+val11`, 192 clientes). Ataque: 288 clientes detectables.

| Método | Cobertura global (excl. L2-0) | L2-seq | L2-cond | L2-drift | L2-takeover | L2-0 (control) | Clientes detectados | Retardo mediano (vent.) | FA/h benigna (eval) | FA/h Poisson 95% |
|---|---|---|---|---|---|---|---|---|---|---|
| **AE nuevo `ae9_l`** (media 3 semillas) | **58.10 %** | 95.65 % | 36.02 % | 15.48 % | 96.30 % | 0.01 % | 288/288 | 3.0 | **0.402** | semillas: 0.475 [0.338–0.649], 0.572 [0.421–0.761], 0.158 [0.084–0.271] |
| AE antiguo `ae12` (media 3 semillas) | 21.48 % | 0.05 % | 0.10 % | 0.15 % | 96.30 % | 0.14 % | 87/288 | 2.0 | 0.930 | 0.962 / 0.865 / 0.962 |
| Alt-Z4 | 79.43 % | 95.65 % | 81.87 % | 42.69 % | 96.30 % | 0 % | 288/288 | 3.0 | 0.706 | [0.536–0.913] |
| MQTT-HSD | 89.41 % | 95.69 % | 90.33 % | 74.83 % | 96.30 % | 0.05 % | 288/288 | 2.0 | 0.585 | [0.431–0.775] |

Contexto V1 con umbrales congelados sobre la misma evaluación benigna: HSD 1.047 FA/h [0.838–1.293]; Alt-Z4 2.082 FA/h [1.782–2.419].

### Todas las arquitecturas y semillas (OP-iguala)

| Arquitectura | Semilla | Cobertura global | L2-seq | L2-cond | L2-drift | L2-takeover | FA/h benigna |
|---|---|---|---|---|---|---|---|
| ae9_s (669 p) | 42 | 89.3 % | 95.8 % | 93.1 % | 70.2 % | 96.3 % | 0.840 |
| ae9_s | 43 | 62.4 % | 95.7 % | 10.4 % | 73.4 % | 96.3 % | 0.499 |
| ae9_s | 44 | 88.6 % | 95.7 % | 91.9 % | 68.6 % | 96.3 % | 0.694 |
| ae9_m (1 969 p) | 42 | 54.5 % | 95.6 % | 16.7 % | 28.4 % | 96.3 % | 1.084 |
| ae9_m | 43 | 53.4 % | 95.0 % | 31.7 % | 1.5 % | 96.3 % | 0.499 |
| ae9_m | 44 | 45.5 % | 82.9 % | 16.8 % | 0.1 % | 96.3 % | 0.572 |
| **ae9_l (5 969 p)** | 42 | 66.0 % | 95.7 % | 55.7 % | 21.7 % | 96.3 % | 0.475 |
| **ae9_l** | 43 | 59.9 % | 95.7 % | 36.0 % | 23.6 % | 96.3 % | 0.572 |
| **ae9_l** | 44 | 48.4 % | 95.7 % | 16.4 % | 1.1 % | 96.3 % | 0.158 |
| ae12 antiguo | 42 | 21.5 % | 0.0 % | 0.1 % | 0.2 % | 96.3 % | 0.962 |
| ae12 antiguo | 43 | 21.4 % | 0.0 % | 0.1 % | 0.1 % | 96.3 % | 0.865 |
| ae12 antiguo | 44 | 21.5 % | 0.1 % | 0.1 % | 0.2 % | 96.3 % | 0.962 |
| Alt-Z4 | — | 79.4 % | 95.7 % | 81.9 % | 42.7 % | 96.3 % | 0.706 |
| MQTT-HSD | — | 89.4 % | 95.7 % | 90.3 % | 74.8 % | 96.3 % | 0.585 |

Medias por arquitectura: `ae9_s` cobertura 80.1 % / FA/h 0.678; `ae9_m` 51.1 % / 0.718; `ae9_l` 58.1 % / 0.402. La selección por benignos eligió `ae9_l`; no se cambia la arquitectura tras ver ataques.

### Diferencias pareadas por cliente (OP-iguala, B=10000, semilla 20270101)

| Contraste | Δ cobertura (pp) | IC95 (pp) | Clientes mejor/empate/peor |
|---|---|---|---|
| AE nuevo − Alt-Z4 | **−21.33** | **[−23.89, −18.80]** | 4 / 112 / 172 |
| AE nuevo − HSD | −31.30 | [−34.64, −27.99] | 4 / 110 / 174 |
| AE nuevo − AE antiguo | +36.62 | [+32.63, +40.77] | 224 / 64 / 0 |
| AE antiguo − Alt-Z4 | −57.95 | [−62.23, −53.67] | 3 / 55 / 230 |
| Alt-Z4 − HSD | −9.97 | [−11.61, −8.42] | 0 / 139 / 149 |

Por variante, AE nuevo − Alt-Z4: L2-seq −0.00 pp [−0.02, +0.02]; L2-cond **−45.85 pp** [−48.20, −43.45]; L2-drift **−27.22 pp** [−29.84, −24.55]; L2-takeover 0.00 pp.

Por semilla de `ae9_l` vs Alt-Z4: 42 → −13.40 pp [−15.18, −11.65]; 43 → −19.53 pp [−22.21, −16.88]; 44 → −31.06 pp [−34.63, −27.51]. Ninguna semilla se acerca al criterio.

FA/h pareada (bootstrap por cliente, eval benigna): AE nuevo − Alt-Z4 **−0.304** [−0.617, −0.049]; AE nuevo − HSD −0.183 [−0.450, +0.057]; AE nuevo − AE antiguo −0.528 [−0.755, −0.271]; AE antiguo − Alt-Z4 +0.223 [−0.168, +0.571]; Alt-Z4 − HSD +0.122 [−0.170, +0.452].

### Punto secundario OP-0.8b (cluster bootstrap, regla HSD)

| Método | Cobertura global | FA/h benigna |
|---|---|---|
| AE nuevo `ae9_l` (media semillas) | 55.34 % | 0.264 |
| AE antiguo `ae12` | 21.47 % | 0.820 |
| Alt-Z4 | 76.25 % | 0.511 |
| HSD (copia) | 21.40 % (solo takeover) | 0.000 |

En `OP-0.8b` el bootstrap por cliente de HSD sobre `conf42_ben_c+d` exige un umbral por encima del máximo score (`tau=1+eps`, 0 FA en calibración) → HSD se queda sin detección (solo regla de namespace). AE nuevo − Alt-Z4 en cobertura: −20.91 pp [−23.44, −18.39].

## 3. Decisión según el criterio registrado

- (a) Límite inferior IC95 de (AE nuevo − Alt-Z4) en cobertura ≥ −5 pp: **NO** (−23.89 pp).
- (b) Dentro del margen de FA/h: AE nuevo 0.402 FA/h ≤ 1.0 ✓; límite superior IC95 de ΔFA/h (AE − Alt-Z4) = −0.049 ≤ +0.25 ✓.
- **Veredicto: NO COMPETITIVO.** El AE de 9 señales por cliente queda como **candidato a capa genérica**; habría que demostrar qué aporta antes de federarlo. No se añaden arquitecturas ni se cambian entradas tras ver resultados.

Hallazgos adicionales (exploratorios, no cambian el veredicto): (i) gran inestabilidad entre semillas, sobre todo en L2-cond (p. ej. `ae9_s` semilla 42 93.1 % vs semilla 43 10.4 %); (ii) `ae9_s` (la más pequeña) dio mayor cobertura media (80.1 %) pero más FA/h (0.678) y no fue la elegida por la regla benigna; (iii) en `OP-iguala` el AE nuevo tiene menos FA/h que Alt-Z4 (−0.304) pero pierde 21.3 pp de cobertura concentrados en cond y drift; (iv) la regla de tópicos explica takeover en todos (96.3 %) y L2-seq la detectan todos (≈95.7 %); (v) `L2-0` control nulo: 1/56 clientes en AE nuevo (1 ventana) frente a 0/56 Alt-Z4 y 2/56 HSD.

## 4. INT8 (arquitectura seleccionada `ae9_l`, 3 semillas)

| Semilla | `.keras` FP32 (bytes) | INT8 `.tflite` (bytes) | Params | Pearson float/INT8 | Spearman | Δscore mediano | Acuerdo de alarma a `tau` | FA en 5 000 cal: float → INT8 |
|---|---|---|---|---|---|---|---|---|
| 42 | 115 251 | **15 384** | 5 969 | 0.775 | 0.665 | 0.00199 | 0.9984 | 11 → 17 |
| 43 | 115 251 | **15 384** | 5 969 | 0.560 | 0.682 | 0.00090 | 0.9972 | 7 → 21 |
| 44 | 115 251 | **15 384** | 5 969 | 0.030 | 0.165 | 0.00084 | 0.9918 | 5 → 46 |

**Lectura:** INT8 reduce 115 251 → 15 384 B (≈7.5×) y conserva el orden solo parcialmente; la reconstrucción cuantizada es ruidosa frente a scores de MSE pequeños y **la FA en la muestra de calibración se multiplica 1.5–9× a igual umbral** (el acuerdo global ≈0.99 es engañoso porque casi todo es no-alarma). Paridad float/INT8 al punto de operación: **NO satisfactoria**; para usar INT8 habría que recalibrar el umbral con scores INT8 (como se hizo en M4/V1), cosa que no se hace aquí.

**Memoria:** *medida* = tamaño de archivo (`.tflite` 15 384 B; `.keras` 115 251 B; pesos FP32 ≈ 23 876 B = 5 969×4). *Estimada* = estado por cliente en placa ≈ 168 B (8 medianas de línea base 32 B + 8 buffers MA4 128 B + contadores 8 B) y arena TFLM **no medida** en esta prueba.

**Señales a calcular en la placa:** se reutilizan 8 features del firmware actual (`publish_rate`, `subscribe_rate`, `inter_arrival_mean_ms`, `distinct_topics`, `topic_entropy`, `qos_mean`, `retain_ratio`, `payload_len_mean`), pero hay que añadir: `payload_topic_eta2` + MA4 (asociar payload a tópico dentro de la ventana), `topic_repeat_run_mean_frac` (secuencia de tópicos), línea base mediana de las primeras 20 ventanas por cliente de 8 features, 8 constantes `sigma` congeladas, recorte a 4 y buffer MA4 de 4 ventanas para 8 señales; `foreign_namespace_share` ya se observa en el tap/gateway con `client_id` y `topic`.

## 5. Evidencia

- Registro: `docs/FASE1_PROTOCOLO.md` (Enmienda 44 + nota de implementación), commits `d86ba1f`, `617f639`, `75ddd0c`.
- Código: `src/fase1_v44_features.py`, `fase1_v44_signals.py`, `fase1_v44_build.py`, `fase1_v44_train.py`, `fase1_v44_eval.py`, `fase1_v44_int8.py`; pruebas `tests/test_fase1_v44_signals.py` (5 OK).
- Salidas: `out/fase1_v44_ae/train_summary.json`, `out/fase1_v44_ae/eval/{summary.json,table_methods.csv,per_client_iguala.csv,per_client_0p8b.csv}`, `out/fase1_v44_ae/int8/summary.json`, `out/fase1_v44_ae/signals_meta.json`.
- Crudos derivados locales (no versionados): `out/fase1_v44_ae/{features,signals,models}/`.
