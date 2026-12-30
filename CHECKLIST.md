# CHECKLIST VIVO — Proyecto INVESTIGACION (MQTT/TinyML/FL)

> **Regla:** este documento se actualiza en **cada avance**, antes de cerrar la tarea.
> Cada ítem marcado debe llevar **evidencia verificable** (comando, log, commit o archivo).
> Última actualización: **2026-12-30 16:29** · Último commit: ver `git log -1`.

---

## 1. Estado actual (2026-12-30)

- **Rama:** `main`, árbol limpio.
- **Repositorio:** `estivenchaluisa27-ops/investigacion-mqtt-iot` (privado).
- **Hito activo:** M1, M2, M3 y **M4 cerrados**; **Bloque A ejecutado y revisado (puntos 1–5)**; **simulación federada `src/fl_sim.py` ejecutada** (K_FL=5 y K_FL=3, 3 semillas). **Siguiente = ataques propios, mediciones de energía (estimaciones teóricas esta semana), tablas/figuras y redacción**.
- **Skills activas para siguientes pasos:** `tflite-micro-integration`, `mqtt-security`, `research-paper-writing` (instaladas en `~\.agents\skills`); `session-guard` cargada; `scientific-thinking-scholar-evaluation`, `ml-pipeline-workflow`, `python-testing-patterns`, `documentation-and-adrs` revisadas desde disco. El catálogo actual no expone algunas como invocables; se usan sus `SKILL.md` como guía.
- **VS Code:** funciona con la carpeta `firmware/` como raíz del workspace; extensión ESP-IDF 2.3.0, `idf.currentSetup` en `firmware/.vscode/settings.json`, target `esp32s3`, puerto COM3.
- **Bloqueo de fase:** solo hay 1 ESP32‑S3 conectada (COM3). No hay Arduino UNO ni segunda placa (requeridos por el plan para energía y `N_placas=2`).

---

## 2. Hitos de firmware (ESP32‑S3 N16R8, ESP-IDF v6.1.1)

| Hito | Descripción | Estado | Evidencia |
|---|---|---|---|
| M1 | Compila, flashea por COM3 y apaga LED RGB WS2812 | ✅ Hecho | Commit `455a988`; log real: chip ESP32‑S3 rev v0.2, 2 núcleos, 16 MB flash, 8 MB PSRAM, heap interno 380959 B, PSRAM 8386156 B; `WS2812 limpiado` en GPIOs 48/38/21/47 |
| M2 | Wi‑Fi LAB + MQTT con `node_1` y ACL mínima | ✅ Hecho | Commit `0afdf4c`; log real: IP `192.168.100.94`, MQTT conectado como `node_1`, suscrito a `mirror/node_1/#`, `hello` en `alerts/node_1` con PUBACK; `gw` publica en `mirror/node_1/test` y la placa lo recibe. Re‑verificado 2026‑12‑30 desde VS Code (build+flash+monitor): `SUBACK msg_id=21873`, `PUBACK msg_id=14561`, `alive heap interno=262195 B RSSI=-62/-58 dBm` |
| M3 | Ventana `W=50` + features `d=12` sobre tráfico MQTT recibido | ✅ Hecho | `firmware/main/features.[ch]`, `firmware/main/main.c` (parseo cJSON + reensamblado), `src/features.py`, `src/sim_envelopes.py`; build IDF OK, flash COM3 OK; log real: escenario normal `pub=10.2041 ia_mean=100.0000 tlen=8.0000 tdepth=2.0000 ntop=1.0000 plen=24.0000` y escenario flood `pub=45.9184 sub=5.1020 ia_mean=20.0000 ia_std=0.0000 tlen=9.0000 tdepth=3.0000 ntop=7.0000 ent=2.8057 qos=1.5000 retain=0.2000 plen=60.7800 plen_std=27.4060`, igual a Python (±0.0001); 12 tests Python OK |
| M4 | Inferencia TFLM INT8 + medición de recursos (flash/SRAM/latencia) | ✅ Hecho | `models/AE_MQTT_int8.tflite` (9 056 B; 2 164 params; solo ops `FULLY_CONNECTED`); `firmware/main/inference.cc`, `model_data.c`; build IDF OK (imagen 1 028 684 B; DIRAM 132 022/341 760 = 38.63 %); flash COM3 OK; log real: `TFLM listo: arena_usada=2108 B de 8192 B`, `M4 golden rc=0 score=0.00026063 (esperado ~0.00026329)`, `M4 score=... infer_us=394`; `out/int8_metrics.csv` y `out/int8_compare.json` |

### 2.1 Métricas del build base (ESP-IDF Size, 2026-12-30)

Comando: tarea `espressif.esp-idf-extension: ESP-IDF Size` en VS Code (carpeta `firmware/`, target `esp32s3`).

| Métrica | Valor |
|---|---|
| Imagen total | 964 844 bytes (~942 KB) |
| Flash Code | 702 738 B |
| Flash Data | 145 760 B |
| DIRAM usada / total | 118 790 / 341 760 B (34.76 %), libres 222 970 B |
| IRAM usada / total | 16 384 / 16 384 B (100 %) — valor del linker, el firmware compila |
| RTC SLOW | 36 / 8 192 B (0.44 %) |
| RTC FAST | 24 / 8 192 B (0.29 %) |
| Heap interno en ejecución | 262 195 B |

> Guardar estas cifras como línea base para comparar contra M4 (TFLM INT8).

### 2.2 Métricas del build con M3 (2026-12-30, `idf.py size`)

Comando: `. 'C:\Espressif\tools\Microsoft.v6.1.1.PowerShell_profile.ps1'; idf.py -C firmware size`

| Métrica | Valor |
|---|---|
| Imagen total | 974 676 bytes (bin app 0xedfd0 = 974 800 B; partición app 1 MB, 7 % libre) |
| DIRAM usada / total | 123 350 / 341 760 B (36.09 %), libres 218 410 B |
| IRAM usada / total | 16 384 / 16 384 B (100 %) |
| Dependencia nueva | `espressif/cjson ^1.7.19` en `firmware/main/idf_component.yml` |

### 2.3 Métricas del build con M4 (INT8/TFLM, 2026-12-30)

| Métrica | Valor |
|---|---|
| Modelo INT8 | `models/AE_MQTT_int8.tflite` — 9 056 B (FP32 Keras 66 694 B; 2 164 params) |
| Ops TFLM | 6 × `FULLY_CONNECTED` (resolver con 1 op registrada) |
| Cuantización | input int8 scale `0.03079828`, zp `-6`; output int8 scale `0.03140150`, zp `-8` |
| Imagen total | 1 028 684 B (Flash Code 745 622 B; Flash Data 166 700 B) |
| DIRAM usada / total | 132 022 / 341 760 B (38.63 %), libres 209 738 B |
| IRAM | 16 384 / 16 384 B (100 %) |
| Arena TFLM | 2 108 B usados de 8 192 B reservados |
| Heap interno en arranque | 308 127 B |
| Vector dorado en placa | score `0.00026063` vs host `0.00026329` (rc=0) |
| Latencia de inferencia | `infer_us=394` (≈0.39 ms; medición de una muestra, sin p50/p95 aún) |
| Dependencia nueva | `espressif/esp-tflite-micro ^1.4.0` en `firmware/main/idf_component.yml` |

---

## 3. Checklist del plan (checkpoint 5 de enero 2027)

Fuente: `Plan ISIS/00_plan_5_enero.md`.

- [ ] Título y pregunta de investigación cerrados (`01_introduccion.md`). — *borrador existe*
- [ ] Matriz comparativa de 20 trabajos 2024–2026 con arXiv/DOI verificados (`02_estado_del_arte.md`). — *borrador ajustado, verificación pendiente*
- [ ] Arquitectura y metodología completas (`03_diseno_metodologia.md`). — *borrador adaptado*
- [ ] Figura 1: arquitectura (`N_placas = 2` + `K_FL` contenedores ↔ broker ↔ gateways).
- [ ] Tabla 1: dataset y partición. — *datos reales listos en `out/split_summary.csv` + auditoría `out/split_audit.json`; falta transcribir al documento*
- [ ] Tabla 2: centralizado vs. local-only vs. FedAvg/FedProx con `τ_k` local. — *parcial: AE-MQTT/MLP/RF/Mahalanobis/PCA/IsolationForest, umbrales p95/p99 y métricas por clase en `out/baseline_metrics_summary.csv`; falta local-only y FL*
- [ ] Tabla 3: recursos en ESP32‑S3 (flash, SRAM pico, latencia p95, mJ/inferencia, bytes/ronda).
- [ ] Figura 2: convergencia de federación (`K_FL = 5` y `K_FL = 3`, 3 semillas).
- [ ] Párrafo de amenazas a la validez y carácter preliminar.
- [ ] Parámetros fijos registrados (`K_FL=5`, `W=50`, `d=12`, `μ=0.01`, `τ_k` p95, macro‑F1 ≥ 0.80, 3 semillas).

## 3.1 Plan inmediato (30 dic 2026 – 5 ene 2027) — contraste plan vs. estado real

| Fecha plan | Objetivo del plan | Estado real / ajuste |
|---|---|---|
| 30 dic | Bloque A y revisión 1–5 | ✅ Hecho (commits `5fb6287` y `3b2690e`); 16 tests OK |
| 31 dic | INT8 + TFLM en ESP32‑S3 + INA219 | ⏳ **Siguiente**: exportar AE‑MQTT a `.tflite` INT8, validar en host y montar TFLM en **1 placa**; INA219/Arduino y 2ª placa **no disponibles** → energía queda `[[POR MEDIR]]` |
| 1 ene | Simulación FL no‑IID `K_FL=5` (principal), `K_FL=3` (ablación), FedAvg/FedProx | ⏳ **Siguiente**: `src/fl_sim.py` en Python; Docker daemon detenido → simular con procesos locales y documentar la desviación |
| 2 ene | Ataques propios + medición energética; compuerta 12:00 | ⏳ Ataques propios pendientes; energía **bloqueada** por falta de INA219 + Arduino UNO |
| 3–4 ene | Ensamblar secciones 1–3 + resultados; revisión de consistencia | ⏳ Llenar `04_resultados_preliminares_plantilla.md` con cifras reales (Tablas 1–3) y figuras |
| 5 ene | Entrega | ⏳ Pendiente |

**Orden de ejecución acordado para los siguientes pasos:**

1. **M4 — INT8/TFLM (31 dic)**
   - Exportar `models/AE_MQTT_fp32.keras` a `.tflite` INT8 y comparar FP32 vs INT8 en el test (score, métricas, tamaño).
   - Integrar TFLM en `firmware/` con `esp-tflite-micro`; registrar solo las ops necesarias, dimensionar `tensor_arena`, usar `scale/zero_point` INT8 y validar con un vector dorado.
   - Medir flash, SRAM pico y latencia p50/p95 en la ESP32‑S3 (COM3).
   - Dejar explícito que solo hay **1 placa** y que la energía no se mide.

2. **Simulación FL (1 ene)**
   - Crear `src/fl_sim.py`: partición no‑IID por día/captura/prefijo de tópico; `K_FL=5` principal y `K_FL=3` ablación; `local-only`, `FedAvg`, `FedProx` (`μ=0.01`); umbral local `τ_k` p95; 3 semillas (42, 43, 44).
   - Guardar `out/fl_metrics.csv`, `out/fl_convergence.csv` y partición por cliente; reportar bytes/ronda y rondas hasta macro‑F1 ≥ 0.80.
   - Si Docker sigue detenido, ejecutar clientes como procesos Python y documentar la diferencia frente al plan de contenedores.

3. **Ataques propios y cierre (2 ene)**
   - Generar 3 familias contra Mosquitto (PUBLISH flooding, topic‑hijack/suscripción no autorizada, anomalía de sesión), capturar y etiquetar por ventana.
   - Compuerta 12:00: si no hay al menos flooding y anomalía de sesión etiquetadas, declararlo como trabajo futuro.
   - Energía: `[[POR MEDIR]]` por falta de INA219 + Arduino UNO; no inventar valores.

4. **Redacción (3–4 ene)**
   - Sustituir `[[POR MEDIR]]` por resultados reales en `04_resultados_preliminares_plantilla.md`; completar Tablas 1–3, Figuras 1–2 y amenazas a la validez.
   - Aplicar `research-paper-writing` y `scientific-thinking-scholar-evaluation` para revisar afirmaciones contra evidencia.

5. **Entrega (5 ene)**
   - Revisar cifras, citas, tablas y figuras; entregar PDF/DOCX/LaTeX y artefactos.

---

## 4. Pipeline de datos y modelos

- [x] `data/` con MQTTset descargado y procesado — zip 879 MB en `data/raw/mqttset.zip` (ignorado); CSV crudos 3.4 GB; `src/prepare_mqttset.py` generó **62 451 ventanas** (61 274 benignas, 1 177 de ataque) en `data/processed/mqttset_windows.csv` (ignorado)
- [x] Contrato del sobre MQTT + ventana `W=50` + 12 features (`src/features.py`, `src/sim_envelopes.py`, `src/README.md`) — 12 tests OK; paridad firmware↔Python verificada en placa
- [x] Split anti‑fuga (`src/baseline.py`) — temporal con purge 50 (70/15/15) y agrupado por día/captura; manifiestos `data/processed/splits_*.json`, `out/split_summary.csv` y auditoría `out/split_audit.json`
- [x] Auditoría del purge: **100 ventanas** faltantes = 50 en `train-val` (`legitimate_1w:42601..42650`) + 50 en `val-test` (`legitimate_1w:52018..52067`), **0 ataques**; agrupado sin descartes ni solapamiento
- [x] Modelo principal **AE‑MQTT** (autoencoder denso `12→32→16→8→16→32→12`, solo benigno, salida **linear**) y comparaciones MLP, Random Forest, Mahalanobis, PCA e **Isolation Forest** — `out/baseline_metrics.csv`, `out/baseline_metrics_summary.csv`, `models/AE_MQTT_fp32.keras`, `models/AE_MQTT_scaler.json`; 3 semillas 42/43/44
- [x] Métricas completas: balanced accuracy, macro‑F1, PR‑AUC, FPR, precisión/recall/F1 por clase, TN/FP/FN/TP y recall por familia (`malaria`, `malformed`, `bruteforce`, `slowite`, `flood`)
- [x] Umbrales **p95 y p99** calibrados solo con validación benigna — AE p95→p99: temporal bal_acc 0.9752→0.9948, FPR 0.0496→0.0104, precisión ataque 0.121→0.398; grouped bal_acc 0.9753→0.9953, FPR 0.0493→0.0094, precisión 0.865→0.971
- [x] MLP diagnosticado (`out/mlp_debug.json`): train AUC 1.0, val AUC 0.5 en 2/3 semillas; probados `class_weight` 1/10/50/100, 120 épocas y monitores `val_loss`/`val_auc`; no es bug, es falta de representatividad de ataques (49 en train vs malaria/malformed en test)
- [x] Ablación (`out/feature_ablation.csv`): una característica sola (`topic_len_mean`, `payload_len_std`) ya da bal_acc ≈ 0.975 y PR‑AUC 1.0 → **riesgo de atajo**; drop‑one con AE no cambia el resultado; `retain_ratio` constante 0
- [x] Activación de salida (`out/ae_activation_comparison.csv`): `linear` vs `tanh` casi idénticos (temporal 0.9752/0.5955 vs 0.9749/0.5941); se mantiene `linear`
- [x] `src/fl_sim.py` (local-only, FedAvg/FedProx con `τ_k` local) — ejecutado: `out/fl_metrics.csv`, `out/fl_convergence.csv`, `out/fl_partition.json`
- [x] Cuantización INT8 → `models/AE_MQTT_int8.tflite` — 9 056 B; métricas FP32 vs INT8 en `out/int8_metrics.csv` y `out/int8_compare.json`
- [ ] Ataques propios + captura etiquetada (compuerta 2 ene 12:00) — pendiente

### 4.1 Resumen real del Bloque A revisado (media de 3 semillas)

| Split | Modelo | Umbral | Bal. acc | Macro‑F1 | PR‑AUC | FPR | Recall ataque |
|---|---|---|---:|---:|---:|---:|---:|
| temporal | **AE‑MQTT** | p95 | 0.9752 | 0.5955 | 1.0000 | 0.0496 | 1.0000 |
| temporal | **AE‑MQTT** | p99 | 0.9948 | 0.7822 | 1.0000 | 0.0104 | 1.0000 |
| temporal | MLP | 0.5 | 0.8148 | 0.8781 | 0.8808 | 0.0000 | 0.6296 |
| temporal | RandomForest | 0.5 | 0.8571 | 0.9161 | 1.0000 | 0.0000 | 0.7143 |
| temporal | Mahalanobis | p95 | 0.9753 | 0.5960 | 1.0000 | 0.0493 | 1.0000 |
| temporal | PCA | p95 | 0.9754 | 0.5962 | 1.0000 | 0.0492 | 1.0000 |
| temporal | IsolationForest | p95 | 0.9744 | 0.5924 | 0.3659 | 0.0512 | 1.0000 |
| grouped | **AE‑MQTT** | p95 | 0.9753 | 0.9512 | 1.0000 | 0.0493 | 1.0000 |
| grouped | **AE‑MQTT** | p99 | 0.9953 | 0.9903 | 1.0000 | 0.0094 | 1.0000 |
| grouped | MLP | 0.5 | 0.5015 | 0.4349 | 0.2396 | 0.0000 | 0.0030 |
| grouped | RandomForest | 0.5 | 0.9898 | 0.9932 | 1.0000 | 0.0000 | 0.9795 |
| grouped | Mahalanobis | p95 | 0.9751 | 0.9507 | 1.0000 | 0.0498 | 1.0000 |
| grouped | PCA | p95 | 0.9744 | 0.9494 | 1.0000 | 0.0512 | 1.0000 |
| grouped | IsolationForest | p95 | 0.9746 | 0.9498 | 0.9996 | 0.0507 | 1.0000 |

### 4.2 Simulación federada no-IID (`out/fl_metrics.csv`, media de 3 semillas)

| K_FL | Método | Bal. acc | Macro‑F1 | PR‑AUC | FPR | Recall ataque |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Centralizado | 0.9764 | 0.9532 | 1.0000 | 0.0472 | 1.0000 |
| 5 | Local‑only | 0.9761 | 0.9527 | 1.0000 | 0.0477 | 1.0000 |
| 5 | FedAvg + τ_k | 0.9752 | 0.9510 | 1.0000 | 0.0495 | 1.0000 |
| 5 | FedProx + τ_k (μ=0.01) | 0.9758 | 0.9519 | 1.0000 | 0.0485 | 1.0000 |
| 3 | Local‑only | 0.9757 | 0.9518 | 1.0000 | 0.0487 | 1.0000 |
| 3 | FedAvg + τ_k | 0.9755 | 0.9515 | 1.0000 | 0.0490 | 1.0000 |
| 3 | FedProx + τ_k (μ=0.01) | 0.9761 | 0.9526 | 1.0000 | 0.0478 | 1.0000 |

Conclusión preliminar: con MQTTset y 3 semillas, **local-only, FedAvg y FedProx quedan prácticamente empatados con el centralizado** (≈0.975–0.976 bal. acc); no hay evidencia de que la federación mejore al centralizado en este dataset. FedProx supera levemente a FedAvg en K_FL=5 (0.9758 vs 0.9752) y K_FL=3 (0.9761 vs 0.9755). La partición no-IID se hizo por día; `out/fl_partition.json` documenta días y tamaños por cliente. Docker está activo, pero la simulación se ejecutó con procesos Python locales (sin contenedores), desviación que debe declararse.

Limitaciones registradas: en MQTTset cliente→broker `retain_ratio` es 0; el split temporal deja `malaria` en train y prueba solo `malformed`/`bruteforce`; la validación temporal no tiene ataques; el MLP agrupado memoriza las 2 familias del train y no generaliza a malaria/malformed; el umbral p95 produce FPR ≈ 5 %; **una sola característica (`topic_len_mean`/`payload_len_std`) ya separa casi todo → riesgo de atajo de captura**.

---

## 5. Infraestructura verificada

| Componente | Estado | Evidencia |
|---|---|---|
| Broker Mosquitto 2.1.4 (servicio Windows) | ✅ Activo | Escucha en `0.0.0.0:1883`; config en `C:\Program Files\Mosquitto\mosquitto.conf`, ACL/passwd en `C:\ProgramData\mosquitto`; IP LAN del PC `192.168.100.5`; regla firewall TCP 1883 LocalSubnet |
| Usuarios ACL | ✅ | `node_1` (lee `mirror/node_1/#`, escribe `alerts/node_1`) y `gw` (readwrite `mirror/#`, `alerts/#`, `nodes/#`); claves fuera de git en `firmware/secrets.local.json` |
| Firmware fuente | ✅ | `firmware/main/main.c`, `broker/setup.ps1`, `broker/mosquitto.conf`, `broker/acl` versionados |
| Puente USB‑UART | ✅ | Único COM3 (CH343, VID_1A86 PID_55D3) |
| Entorno Python `.venv` | ✅ | tensorflow 2.22.1, keras 3.16.0, scikit-learn 1.9.1, numpy 2.4.6, pandas 3.1.2, scipy 1.17.1, matplotlib 3.11.2, paho-mqtt 2.2.0, shap 0.51.0, esptool 5.7.0, pyserial 3.5 |
| ESP-IDF v6.1.1 | ✅ | Instalado en `C:\Espressif\v6.1.1` (target esp32s3, flash 16MB, PSRAM octal 8MB) |
| VS Code + extensión ESP-IDF 2.3.0 | ✅ | Workspace = carpeta `firmware/`; `firmware/.vscode/settings.json` con `idf.currentSetup`; barra inferior `ESP-IDF v6.1.1`, `esp32s3`; build/flash/monitor operativos por COM3 |
| Docker Desktop | ⚠️ CLI 29.10.2, daemon detenido | Servicio `com.docker.service` Stopped |
| INA219 + Arduino UNO | ❌ No disponibles | Bloquea medición energética obligatoria del 2 ene (Plan, decisión 4) |
| Segunda ESP32‑S3 | ❌ No disponible | Restricción del usuario: solo 1 placa en esta fase |

---

## 6. Bitácora (más reciente arriba)

| Fecha | Qué se hizo | Evidencia / commit |
|---|---|---|
| 2026-12-30 16:29 | M4 completado: AE-MQTT INT8 (9 056 B), TFLM en ESP32-S3, golden en placa `0.00026063`, arena 2 108/8 192 B, inferencia 394 µs; simulación FL no-IID K_FL=5/3 con FedAvg/FedProx/local-only (3 semillas) | `src/quantize.py`, `src/export_tflm.py`, `firmware/main/inference.cc`, `firmware/main/model_data.c`, `out/int8_*.csv/json`, `out/fl_*.csv/json`; build+flash+monitor OK; este commit |
| 2026-12-30 16:05 | Instaladas 3 skills externas (`tflite-micro-integration`, `mqtt-security`, `research-paper-writing`); cargada `session-guard`; plan de siguientes pasos contrastado con `Plan ISIS/00_plan_5_enero.md` y memoria; desviaciones por hardware/Docker registradas | `~\.agents\skills\*`; `CHECKLIST.md`; este commit |
| 2026-12-30 15:46 | Revisión puntos 1–5: auditoría del purge (100 ventanas), métricas por clase/familia, umbrales p95/p99, MLP diagnosticado, Isolation Forest, ablación de características y comparación linear/tanh | `src/baseline.py`, `out/split_audit.json`, `out/baseline_metrics*.csv`, `out/mlp_debug.json`, `out/feature_ablation.csv`, `out/ae_activation_comparison.csv`; 16 tests OK; commit `3b2690e` |
| 2026-12-30 14:48 | Bloque A: descargado MQTTset (Kaggle/DOI), convertido a 62 451 ventanas, splits anti-fuga, entrenados AE-MQTT + MLP/RF/Mahalanobis/PCA (3 semillas) y guardadas métricas/modelo FP32 | `src/prepare_mqttset.py`, `src/baseline.py`, `out/*.csv`, `models/AE_MQTT_fp32.keras`; 15 tests OK; commit `5fb6287` |
| 2026-12-30 14:16 | Fase A1 + M3: contrato de sobre MQTT, features `d=12`, simulador `gw`, parser cJSON y ventana deslizante en firmware; paridad verificada en COM3 con escenarios normal y flood | `src/features.py`, `src/sim_envelopes.py`, `firmware/main/features.[ch]`; `idf.py -C firmware build` OK; 12 tests OK; log monitor `FEAT_A`/`FEAT_B`; este commit |
| 2026-12-30 13:52 | VS Code configurado en `firmware/` (target `esp32s3`, v6.1.1, COM3); build OK, flash y monitor verificados; métricas de tamaño registradas | `firmware/.vscode/settings.json`; log monitor `SUBACK`/`PUBACK`/`alive`; este commit |
| 2026-12-30 13:45 | Creado este checklist vivo | Commit `0456d91` (`CHECKLIST.md`) |
| 2026-12-30 | Firmware M2: Wi‑Fi LAB + MQTT `node_1` con ACL mínima y broker en LAN | Commit `0afdf4c` |
| 2026-12-30 | Firmware M1: bring-up ESP-IDF + apagado LED RGB | Commit `455a988` |
| 2026-12-30 | Estado inicial del proyecto + revisión de literatura | Commit `ebe639e` |

---

## 7. Cómo se actualiza

1. Al terminar cada tarea: marcar el ítem (⬜→✅) y añadir la **evidencia** en la misma línea.
2. Añadir una fila en la **Bitácora** con fecha, hecho y commit/comando.
3. Actualizar **Estado actual** (fecha, último commit, hito activo).
4. Si algo se desvía del plan: anotarlo en **Bloqueos / riesgos** y avisar al usuario.
