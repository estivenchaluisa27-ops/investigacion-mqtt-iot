# CHECKLIST VIVO — Proyecto INVESTIGACION (MQTT/TinyML/FL)

> **Regla:** este documento se actualiza en **cada avance**, antes de cerrar la tarea.
> Cada ítem marcado debe llevar **evidencia verificable** (comando, log, commit o archivo).
> Última actualización: **2026-12-31** · Último commit: ver `git log -1`.

---

## 0. Plan pendiente y automatización (2026-12-31)

> Plan operativo autónomo. Cada fila se cierra solo con evidencia verificable y queda reflejada en la bitácora.

| # | Pendiente | Estado | Criterio de cierre / evidencia |
|---|---|---|---|
| P1 | Enmienda 18: evaluar `τ` calibrado con `cal_near+val2_near` y `cal_shift+val2_shift` (cluster bootstrap, 3 semillas) sobre capturas nuevas `val3_near`/`val3_shift` | ✅ Hecho (2026-12-31) | `out/fase1_tau_protocol_val3_{near,shift}/tau_protocol_summary.json`; ambos bloques: 0 FA en 3 semillas para 3 metodos (0.000 FA/h; cota Poisson 95 % 0.630/0.429 FA/h); cumple ≤1.00 FA/h; `val3_*` quemado |
| P2 | Si P1 cumple: capturar bloque de ataque nuevo y medir recall@1 FA/h con el `τ` congelado; si P1 falla: cerrar línea de umbral global sin nuevos ajustes | ✅ Hecho (2026-12-31); P1 cumplio | `out/fase1_v2_attack_val3/` (3200 ventanas, 832 ataque) + `out/fase1_v2_attack_val3_eval/`: FA/h 0/0.093/0; recall global AE12 6.65 %, AE11 10.10 %, max\|z\| 14.18 %; superioridad AE NO cumple (IC95 en contra); Enmienda 19 |
| P3 | Verificar referencias [A1]-[A20] de `02_estado_del_arte.md` y buscar disponibilidad de MQTTEEB-D | En ejecución (subagente de investigación) | Informe con estado por referencia (ID/título) y cita/URL de MQTTEEB-D o constancia de no disponibilidad |
| P4 | Cerrar documentación de resultados Fase 1 v2 + placebo + tau y actualizar pendientes obsoletos (FL/placas) | Pendiente | Entradas en `CHECKLIST.md` y `docs/FASE1_PROTOCOLO.md` + commit |
| P5 | Energía INA219 y validación en segunda placa `N_placas=2` | Bloqueado por hardware | Solo hay 1 ESP32-S3 (COM3), sin Arduino UNO; no inventar cifras en `04_resultados_preliminares_plantilla.md` |
| P6 | Validación externa MQTTEEB-D (zero-shot o solo recalibración de `τ` con benigno externo) | Pendiente de P3 | Solo si el dataset es localizable y descargable; si no, dejar constancia documentada |
| P7 | Enmienda 20 + spike de conversión TFLM de arquitecturas AE candidatas v3 (antes de entrenar) | ✅ Hecho (2026-12-31) | `docs/FASE1_PROTOCOLO.md` Enmienda 20; `src/fase1_v3_models.py`, `src/fase1_v3_tflm_spike.py`, `tests/test_fase1_v3_tflm_spike.py`; `out/fase1_v3_tflm_spike/spike_summary.json`: DAE 6192 B, VAE 6904 B (3 salidas), Conv1D 13128 B con `CONV_2D/FULLY_CONNECTED/RESHAPE`, GRU falla conversión y queda PC-only; modelos sin entrenar; Puertas 1/2 activas; `final_test` intacto |
| P8 | Diagnóstico de `vae_elbo` y sonda de scores en desarrollo (Enmienda 23) | ✅ Hecho (2026-12-31) | `src/fase1_v3_diagnose.py`, `src/fase1_v3_score_probe.py`, `out/fase1_v3_diagnose/*`, `out/fase1_v3_score_probe/*`; `elbo_b03` = 48.84 % global, L2 5.29 %, L1_sub 92.39 %, 0.935 FA/h en `attack_val4` quemado; atajo L2 detectado: `distinct_topics >= 4` da 0 FA y 98.80 % L2 en near, pero shift benigno llega a 5 topics; no confirmatorio |
| P9 | Entrenar variantes VAE v3.1 y congelar candidato (Enmienda 24) | ✅ Hecho (2026-12-31) | `src/fase1_v31_train.py`, `out/fase1_v31_train/*` (15 modelos); ninguna variante reentrenada supera al VAE v3 con score beta 0.3; `src/fase1_v31_freeze.py`, `out/fase1_v31_freeze/tau_selected_per_seed.csv`; requiere captura nueva |
| P10 | Auditoría de factibilidad externa MQTTEEB-D (Enmienda 25) | ✅ Hecho (2026-12-31) | `data/raw/mqtteeb_d/*`, `src/fase1_v3_external_audit.py`, `out/fase1_v3_external_audit/*`: 222,813 filas; 9/12 features faltantes (topic/client_id/PUBLISH/SUBSCRIBE/retain/payload); zero-shot y recalibración de τ no válidos; requiere tap externo o adaptador nuevo |
| P11 | Captura confirmatoria v3.1 `vae_elbo_b03` y despliegue TFLM/ESP32-S3 | Hecho (2026-12-31) | Enmienda 26-29: `val5_near`/`val5_shift`/`attack_val5` 156800/156800 pubs, 6208/6208 subs, 3200 ventanas cada una, 0 errores, paridad 0.0; a 1 FA/h `vae_elbo_b03` FA/h 0.402/0/0.088, recall global 47.60 % vs `max_abs_z_12` 33.77 % (+13.82 pp IC95 +7.57 a +20.35), L2 1.12 % (inferior -1.04 pp), L1_sub 94.07 %; INT8 9944 B, paridad de vector; **placa ESP32-S3**: tau de placa 1.88351548 (pools Enmienda 20), `val6_near` 3 FA/4.870 h = 0.616 FA/h, `val6_shift` 0/6.223 h = 0 FA/h; paridad placa-host Pearson 0.99999 y ventana real `qn000` 1.126710 vs 1.1267100; `infer_us` mediana 461 us (456-1084); build de produccion `CONFIG_COMPILER_OPTIMIZATION_SIZE=y` y flash COM3 OK |
| P12 | Cierre de L2 como resultado negativo y auditoria de novedad de topics (Enmienda 29) | Hecho (2026-12-31) | `pi3` near 26.56-32.81 %, shift 100 %, techo `alpha/pi3` ~0.46-0.56 % near y ~0.15 % shift; detecciones L2 13/14 con `distinct_topics>=4` (transicion, fuera de soporte near); `lambda` benigno 0.000 % en pools y `attack_val5`; no se preregistra H-L2; L2 cerrado negativo para contrato de 12 features por ventana; `val5_*`/`attack_val5`/`val6_*` quemados; 143 tests OK |
| P13 | Cierre de Puertas 1 y 2 con comparadores simples y no supervisados (Enmiendas 30-31) | Hecho (2026-12-31) | `final_test` v2 (3200 ventanas, 2368 benignas/832 ataque): `vae_elbo_b03` 47.40 % global, FA/h medio 0.979 (semilla 44 1.334); `mahalanobis_12` 51.20 % (AE-Mah -3.81 pp, IC95 -7.05 a -0.44); `distinct_topics` 99.04 % y `topic_entropy` 97.12 % con 0 FA/h; Puerta 1 disparada, Puerta 2 positiva no cumple; veredicto `puertas_cerradas_negativo_sin_superioridad`; 146 tests OK |
| P8 | Enmiendas 21-22: entrenar v3, congelar τ, capturar/evaluar `val4_near`, `val4_shift` y `attack_val4` nuevos | ✅ Hecho (2026-12-31) | `out/fase1_v3_train/*` (21 modelos), `out/fase1_v3_eval/*`: `vae_elbo` único candidato que cumple FA/h (0.067/0/0.654 ≤1) y superioridad global +8.37 pp vs `max_abs_z_12` (IC95 +4.33 a +12.70; IC99 Bonferroni +3.45 a +14.42; L1_sub +15.22 pp; L2 +1.52 pp no significativo); `dae`/`conv1d`/`gru`/`vae_mse` no cumplen; `val4_*`/`attack_val4` quemados; falta despliegue TinyML del VAE |

| P14 | Cribado exploratorio de modelos y features v2 (Enmienda 32) | Hecho (2026-12-31) | `src/fase1_v32_model_screen.py`, `src/fase1_v32_features_v2.py`, `out/fase1_v32_model_screen/*`, `out/fase1_v32_features_v2/*`: CUSUM Mahalanobis k=1 con umbral max train (62.2232) da 0 FA en `val5_near` (3200) y 58.65 % global / 24.76 % L2 / 92.55 % L1_sub en `attack_val5`; resto de familias ~51-52 % global y L2 ~3.5-4.6 %; features v2 estaticas no mejoran (52.0 % global) y novedad de topics da 100 % por `lambda=0` del generador; no confirmatorio; 154 tests OK |
| P15 | Hibrido CUSUM Mahalanobis por cliente + regla ACL (Enmienda 33) | Hecho (2026-12-31) | `src/fase1_v33_hybrid_cusum.py`, `tests/test_fase1_v33_hybrid_cusum.py`, `out/fase1_v33_hybrid_cusum/*`: umbral near 206.8743 (cal 15.987 h, 5 FA) y shift 190111.7815; en `attack_val5` CUSUM 0 FA / 32.69 % global / 0 % L2 / 65.38 % L1_sub; regla ACL 0 FA / 50 % global / 0 % L2 / 100 % L1_sub; hibrido OR igual a regla; no confirmatorio; 160 tests OK |
| P16 | Captura nueva con benignos dificiles/churn y L2 in-support (Enmienda 34) | Hecho (2026-12-31) | `src/fase1_v34_capture.py`, `src/fase1_v34_eval.py`, `out/fase1_v34_capture/*`, `out/fase1_v34_eval/summary.json`: `val7_near` y `val7_shift` 3200 ventanas benignas cada una (4.9935/6.4352 h); `attack_val6` 3200 ventanas = 2368 benignas (3.4626 h) + 416 L2 + 416 L1_sub; recovery 1.0 y paridad 0.0. Umbral congelado Enmienda 33: `val7_near` CUSUM 767 FA = 153.60 FA/h; `val7_shift` 0 FA; `attack_val6` near CUSUM 414 FA = 119.56 FA/h (global 55.89 %, L2 37.50 %, L1_sub 74.28 %); con umbral shift 0 FA/0 % recall; regla ACL 0 FA / 50 % global / 0 % L2 / 100 % L1_sub; `distinct_topics >= 4` 389.02 FA/h (63.94 % L2); conclusion: limite de observabilidad de 12 features para L2, sin reajuste ni superioridad; `val7_*`/`attack_val6` quemados; 168 tests OK (`out/fase1_v34_final_tests.log`) |
| P17 | E0 auditoria full-tap de L2 y E1 escalera de variantes con benignos emparejados (Enmienda 35) | Hecho (2026-12-31) | `src/fase1_v35_tap_audit.py`, `src/fase1_v35_ladder.py`, `tests/test_fase1_v35_tap_audit.py`, `tests/test_fase1_v35_ladder.py`; `out/fase1_v35_tap_audit/summary.json`: 3200 ventanas, paridad base 0.0; artifact `artifact_topic_suffix_c_share` AUC L2 1.000 y HGB solo-artefacto OOF 1.000; features extendidas (31, topics canonizados) max AUC L2 `qos_transition_rate` 0.571 (IC95 0.416-0.739), `qos_topic_mean_span` 0.550, `inter_arrival_autocorr1` 0.538 (IC95 0.513-0.569; unico IC95 > 0.5), `topic_gini` 0.537, `rate_half_ratio_log` 0.536; base12 `qos_mean` 0.578, `mahalanobis_12` 0.533, `distinct_topics` 0.523, `cusum_12` 0.618; HGB GroupKFold OOF base12 0.575 / ext31 0.497 / base+ext 0.556; L1_sub sigue separable (retain_ratio 0.989, mahalanobis_12 0.980). E1: `out/fase1_v35_ladder_catalog.json` bloque `attack_val7` 64 clientes (5 variantes x 8 ataque + 5 x 4 benignos emparejados + 4 base), sin captura hasta preregistrar E2; 181 tests OK (`out/fase1_v35_final_tests.log`) |
| P18 | E2 captura y evaluacion exploratoria de la escalera L2 con benignos emparejados (Enmienda 36) | Hecho (2026-12-31) | `src/fase1_v36_ladder_eval.py`, `tests/test_fase1_v36_ladder_eval.py`, `out/fase1_v35_capture/attack_val7/` (156800/156800 pubs, 6208/6208 subs, recovery 1.0, paridad 0.0, 3200 ventanas: 1040 label=1, 40 clientes ataque/20 benignos emparejados/4 base), `out/fase1_v36_ladder_eval/summary.json`: HGB GroupKFold OOF base12/ext31/base+ext por variante `L2-0` 0.478/0.490/0.407 (artefacto 1.000), `L2-seq` 0.576/**1.000**/1.000, `L2-cond` 0.540/0.942/0.927, `L2-drift` 0.931/0.698/0.921, `L2-takeover` 0.685/0.262*/0.699; univariadas `topic_repeat_run_mean_frac` 1.000 (seq), `payload_topic_eta2` 0.978 IC95 0.967-0.988 (cond), `topic_transition_unique_frac` 0.789 (drift); regla namespace 0 FA y 100 % post-cambio en takeover; a 1 FA/h (1.928 h benignas, 24 clientes) umbral por encima del maximo benigno y recall 0 % en todas las variantes (limite de exposicion); a FPR 1 % recall 100 % (seq), 83.5 % (cond), 13.5 % (drift), 12.5 % (takeover), <=2.5 % (L2-0 con features congeladas). `attack_val7` exploratorio; falta E3 confirmatoria con captura nueva y >=10 h benignas para 1 FA/h; 183 tests OK (`out/fase1_v36_final_tests.log`) |
| P19 | E3 confirmatoria de la escalera L2 con 20 h de calibracion (Enmienda 37) | Hecho (2026-12-31) | `src/fase1_v37_capture.py`, `src/fase1_v37_eval.py`, `tests/test_fase1_v37_capture_eval.py`, `out/fase1_v37_capture/{cal10a,cal10b,attack_val8}` (307200/307200 pubs, 12224/12224 subs, recovery 1.0, paridad 0.0; 6336 ventanas cada uno; attack_val8 3960 ataque/1980 benigno emparejado/396 base), `out/fase1_v37_eval/summary.json`: calibracion 19.009 h, 128 clientes, umbrales 1 FA/h congelados. Recall post-cambio en attack_val8: `L2-seq` [topic_repeat_run_mean_frac] **100 %**, FA/h 0.00, AUC 1.000; `L2-cond` [payload_topic_eta2] 38.7 %, FA/h 0.55, AUC 0.982 (0.978-0.985); `L2-drift` [drift_delta_score cliente] **100 %** (8/8), 0/24 benignos; `L2-takeover` [namespace>0] **100 %**, FA/h 0.00; `L2-0` [hgb_ladder] 0.2 %, AUC 0.544 (0.281-0.769). `hgb_ladder` global 11.45 %, AUC 0.657 (0.551-0.771): el modelo supervisado unico no confirma. Confirmadas seq/drift/takeover; cond parcial por AUC; L2-0 nulo. 189 tests OK (`out/fase1_v37_final_tests.log`) |
| P20 | E4 confirmatoria del detector sostenido de L2-cond y hibrido OR (Enmienda 38) | Hecho (2026-12-31) | `src/fase1_v38_capture.py`, `src/fase1_v38_eval.py`, `tests/test_fase1_v38_capture_eval.py`, `out/fase1_v38_capture/{cal10c,cal10d,attack_val9}` (cada uno 307200/307200 pubs, 12224/12224 subs, recovery 1.0, paridad 0.0; attack_val9 64 clientes = 48 ataque [16 L2-cond, 8 de cada otra variante] + 12 benignos emparejados + 4 base; 6336 ventanas, 3600 ataque/2736 benignas), `out/fase1_v38_eval/summary.json`: calibracion fresca 19.05 h, 128 clientes, umbral `roll_mean_4(payload_topic_eta2)` 0.1693 (10 FA en cal). `attack_val9` (2.43 h benignas): `L2-cond` **97.3 %** recall post-cambio (N=1184 ventanas, 16 clientes), AUC 0.997 (IC95 0.995-0.999), FA/h realizada 0.822 (2 FA; <=1 cumple); `L2-seq` 100 %, `L2-drift` 100 %, `L2-takeover` 100 %, `L2-0` 0.0 % (control nulo). Hibrido OR global 82.43 % pero 1.645 FA/h (4 FA en 2.43 h): cumple recall >=80 %, **no cumple <=1 FA/h** porque la union de 4 detectores calibrados a 1 FA/h suma alarmas; para operar el OR hay que calibrar el union a 1 FA/h en bloque nuevo (E5). 194 tests OK (`out/fase1_v38_final_tests.log`) |
| P21 | E5 alarma combinada unica a 1 FA/h (Enmienda 39) | Hecho (2026-12-31) | `src/fase1_v39_capture.py`, `src/fase1_v39_eval.py`, `tests/test_fase1_v39_capture_eval.py`, `out/fase1_v39_capture/{cal10e,cal10f,val9,attack_val10}` (307200/307200 pubs, 12224/12224 subs, recovery 1.0, paridad 0.0; 6336 ventanas c/u), `out/fase1_v39_eval/summary.json`: cal 19.41 h, 128 clientes. Implementacion literal `S=max(u_cond,u_seq,u_drift)`: `u_drift` constante por cliente (74 ventanas empatadas en 1) impide umbral <=1 FA/h (tau 1.0000000000000002, 0 FA cal); resultado literal **NO confirma** (0 % cond/seq/drift; solo regla namespace 100 %, global 16.67 %). Secundario exploratorio: score de ventana `max(u_cond,u_seq)` calibrado 1 FA/h (tau 0.9998, 11 FA cal): `val9` (9.26 h) 3 FA = **0.324 FA/h** (Poisson 95 % ~0.512, cumple); recall `attack_val10`: `L2-cond` **97.5 %**, `L2-seq` **100 %**, `L2-0` 0 %, `L2-drift` 0 % (benignos 4 FA/2.35 h = 1.71 FA/h, exposicion corta); regla drift por cliente (max cal 0.0375): **2/64 clientes benignos nuevos** en `val9` la superan (198 ventanas = 21.37 FA/h), 1/16 en benignos de attack_val10, detecta drift 8/8 e 1/8 L2-0. Conclusion: ventana cond+seq estable a 1 FA/h; regla drift por cliente no portable, redisenar como score de ventana (E6). 199 tests OK (`out/fase1_v39_final_tests.log`) |

---

## 1. Estado actual (2026-12-31)

- **Rama:** `main`; Fase 1 v2 + tau + validaciones val2/val3/attack_val3 actualizadas en este commit (sin archivos de sesión no relacionados).
- **Repositorio:** `estivenchaluisa27-ops/investigacion-mqtt-iot` (privado).
- **Meta vigente (2026-12-30):** ya no es entregar el 5 de enero; el 5 de enero pasa a hito interno. El objetivo es un aporte sólido en 3 capas: metodológica (detección real vs. artefacto), algorítmica (detector calibrado o demostrar que lo simple basta) y sistémica (latencia, energía, FL, tráfico propio).
- **Hito activo:** M1-M4 cerrados; Bloque A, FL simulada y Fase 0 ejecutados. **Decisión de consenso (2026-12-30):** AE-MQTT sigue siendo el modelo central y el benchmark difícil de Fase 1 es el instrumento de validación (no un artículo sobre sesgos de MQTTset). **Fase 1 iniciada:** protocolo preregistrado v1 en `docs/FASE1_PROTOCOLO.md` y E0 (matriz ataque × feature) ejecutado. **E1 piloto de captura ejecutado** (`src/fase1_pilot.py` + `src/fase1_tap.py`): 557/557 eventos recuperados, paridad de features 0.0, 509 ventanas; **siguiente:** E2 (placebo + benigno OOD) y paridad PC↔placa sobre datos del piloto. · **E2 desarrollo (simulador):** placebo AUC ~0.50 OK; OOD cercano FPR ~1.3 % OK; OOD con deriva FPR ~99 % (AE12) → gate E2 real pendiente de calibración/definición del bloque OOD. · **E2 calibración (dev):** `cal_shift` mejora AE11 (FPR deriva 1.72 % medio, semillas 1.12–2.78 %; AE12 6.05 %) pero el gate E2 real sigue pendiente y no se declara superado. · **Bloque piloto OOD real (1884):** 9600/9600 publishes recuperados, paridad 0.0, 96 ventanas no solapadas/grupo (insuficiente para gate; deriva real reproducida). · **Captura larga real (train+val):** train 156800/156800 publishes, 3136 ventanas no solapadas (≥3000), recovery 1.0, paridad 0.0; val 12800/12800, 256 ventanas. · **Captura real test:** 156800/156800 publishes, 3136 ventanas no solapadas, recovery 1.0, paridad 0.0. · **OOD real:** ood_near y ood_shift 156800/156800 cada uno, 3136 ventanas no solapadas, recovery 1.0, paridad 0.0. · **Cal real:** cal_near y cal_shift 51200/51200 cada uno, 1024 ventanas no solapadas, recovery 1.0; dataset real completo. · **Eval real benigna:** AE12/AE11/|z| FPR cal_mix_p99 <=0.06 % en test/ood_near/ood_shift; val_p99 falla OOD shift (~90–100 %). Sin ataques reales aún: recall/AUC no calculables. · **Ataques reales:** attack_test 700 ventanas ataque/276 benignas; AE11 recall@FPR1 77.90 % vs max|z| 73.57 % (+4.33 pp <5 → Puerta 2, sin superioridad); val_p99 FPR shift 90–99 %; cal_mix_p99 recall 0–0.76 %. Placebo v2 medido: AUC medio AE12 0.5064, AE11 0.4943, max|z| 0.5015; E2 en su parte de validez cubierta, sin superioridad del AE. · **Auditoria atajo subscribe (dev):** sin familia subscribe, flood+compromised recall@FPR1 AE11 70.07 % vs max|z| 75.11 %; regla subscribe_rate>0 detecta 100 % de subscribe con 0 % FPR en v1. · **V2 congelado y evaluado:** banco con suscripciones benignas; final_test semilla 20261230, 3200 ventanas (832 ataque L2/L1_sub), <=1 FA/h: recall global AE12 20.51 %, AE11 24.52 %, fusion 25.40 %, max|z| 38.58 %; L2 5.61/5.29/5.21/1.92 %; L1_sub 35.42/43.75/45.59/75.24 %; CUSUM ~0; fusion no mejora; Puertas 1 y 2 activas. Protocolo tau local por FA/h cerrado (Enmienda 15): cal_near/cal_shift/cal_mix, 1 FA/h; tau de near en shift ~500 FA/h; validacion externa ejecutada (Enmienda 16): no cumple 1 FA/h en holdout (AE12 1.48, AE11 1.74, max|z| 5.73 FA/h); holdout quemado. **Enmienda 17 (calibracion robusta por cliente + val2):** capturas `val2_near`/`val2_shift` completas (156800/156800 pubs, 6208/6208 subs, 3200 ventanas cada una; 4.8309 h y 7.3190 h); a 1 FA/h con cluster bootstrap, `val2_near` AE12 6.486 / AE11 4.002 / `max|z|` 0.207 FA/h y `val2_shift` AE12 0.638 / AE11 0.683 / `max|z|` 0.683 FA/h: **criterio <=1 FA/h en ambos bloques NO se cumple para AE12/AE11**; `max|z|` si cumple en val2 (sin recall). `val2_*` quemado; Puertas 1 y 2 activas. **Enmienda 18 (val3, 2026-12-31):** calibracion agregada `cal_*+val2_*` (128 clientes, 4224 ventanas, 6.3743 h near / 9.3367 h shift; `calibration_length_adequate=false`) validada en `val3_near`/`val3_shift` (64x2450; 3200 ventanas; 4.7590/6.9885 h; recovery 1.0; 0 errores; paridad 0.0): 0 FA en las 3 semillas para AE12/AE11/`max|z|` (0.000 FA/h; cotas Poisson 95 % 0.630/0.429 FA/h), **cumple <=1 FA/h**; `val3_*` quemado. **Enmienda 19 (attack_val3, 2026-12-31):** bloque escalonado nuevo semilla 20261231 (156800/156800 pubs, 6208/6208 subs, 3200 ventanas, 832 ataque L2/L1_sub, 3.6006 h benignas, 0 errores, paridad 0.0) evaluado con tau congelado de `cal_near+val2_near`: FA/h AE12 0.000 / AE11 0.093 / `max|z|` 0.000 (control FA/h cumple); recall global AE12 6.65 %, AE11 10.10 %, `max|z|` 14.18 %; L2 1.92/3.21/0.24 %; L1_sub 11.38/16.99/28.13 %; bootstrap pareado global AE12-`max|z|` -7.53 pp (-12.18 a -3.13), AE11-`max|z|` -4.09 pp (-8.05 a -0.32); **superioridad AE NO cumple**; `attack_val3` quemado; Puertas 1 y 2 activas; `final_test` intacto. **Enmienda 20 + spike TFLM (2026-12-31):** preregistradas cuatro arquitecturas AE candidatas (`dae`, `vae`, `conv1d`, `gru`) con datos `train`/`val` v2 benignos y calibración de τ sobre pool benigno fijo (`cal+holdout+val2+val3`: near 10624 ventanas/15.9871 h/256 clientes; shift 10624/22.9832 h/256); spike de conversión TFLM sin entrenar: `dae` 6192 B (`FULLY_CONNECTED`), `vae` 6904 B (3 salidas `int8`, `FULLY_CONNECTED`), `conv1d` 13128 B (`CONV_2D/FULLY_CONNECTED/RESHAPE`, lote fijo 1 en conversión), `gru` falla conversión con TensorFlow 2.22.1 y queda PC-only; **ningún modelo entrenado ni evaluado aún**; Puertas 1 y 2 activas; `final_test` intacto; `MQTTset` excluido.
- **Actualización v3 (2026-12-31, Enmiendas 21-22):** entrenados 7 modelos x 3 semillas (`out/fase1_v3_train/`, 21 `.keras`) y tau congelado por perfil (`cal_*+holdout_*+val2_*+val3_*`, 15.99 h near / 22.98 h shift). Capturas nuevas `val4_near`/`val4_shift` (3200 ventanas cada una, recovery 1.0, paridad 0.0) y `attack_val4` seed 20270101 (3200 ventanas, 832 ataque L2/L1_sub). Evaluación 1 FA/h: **solo `vae_elbo` cumple** FA/h (0.067/0/0.654) y superioridad global vs `max_abs_z_12` **+8.37 pp (IC95 +4.33 a +12.70; IC99 Bonferroni +3.45 a +14.42)**; L1_sub +15.22 pp, L2 +1.52 pp no significativo. `dae`/`conv1d`/`gru`/`vae_mse` no cumplen; `ae12`/`ae11`/`ae_flat60`/`gru` fallan FA/h. Resultado limitado al banco controlado; falta INT8/paridad/arena/latencia del VAE en ESP32-S3 y validación externa. `val4_*`/`attack_val4` quemados; `final_test` intacto.
- **Actualización v3.1 (2026-12-31, Enmiendas 23-25):** diagnóstico de `vae_elbo` sobre `attack_val4` quemado: AUC ELBO 0.986 L1_sub / 0.872 L2; sonda de scores sin reentrenar mejora con `MSE + 0.3*KL` a 48.84 % global (L2 5.29 %, L1_sub 92.39 %, 0.935 FA/h) condicionado a que L2 en `attack_val4` sale del soporte benigno near (`distinct_topics >= 4` regla trivial: 0 FA y 98.80 % L2; shift benigno llega a 5 topics). 15 variantes VAE v3.1 reentrenadas no superan al VAE v3 con score beta 0.3; candidato `vae_elbo_b03` congelado en `out/fase1_v31_freeze/`. Auditoría MQTTEEB-D: 222,813 filas, 13 columnas, solo 1/12 features presente y 2 derivables; zero-shot y recalibración de τ no válidos (faltan topic/client_id/PUBLISH/SUBSCRIBE/retain/payload). **Puertas 1 y 2 activas; válido solo en banco controlado; sin validación externa; falta captura nueva con L2 dentro de soporte y despliegue TFLM/ESP32-S3.**
- **Cierre v3.1 (2026-12-31, Enmiendas 26-29):** `val5_*`/`attack_val5` confirman global 47.60 % vs `max_abs_z_12` 33.77 % (+13.82 pp) y L1_sub 94.07 %; L2 1.12 % inferior (-1.04 pp) y se cierra negativo (techo `alpha/pi3` ~0.46-0.56 % near; 13/14 detecciones con `distinct_topics>=4`; `lambda` benigno 0.000 %; no se preregistra H-L2). Placa ESP32-S3 con INT8 seed42: tau 1.88351548 calibrado en pools Enmienda 20; holdout nuevo `val6_near` 3 FA/4.870 h = 0.616 FA/h y `val6_shift` 0/6.223 h = 0 FA/h; paridad placa-host Pearson 0.99999; `infer_us` mediana 461 us (456-1084); 143 tests OK. Afirmacion final: VAE v3.1 INT8 en ESP32-S3, banco controlado, mejora global/L1_sub a igual FA/h, L2 inferior y sin validacion externa.
- **Cierre de Puertas 1 y 2 (2026-12-31, Enmiendas 30-31):** evaluacion unica sobre `final_test` v2 con tau congelado y comparadores nuevos calibrados solo en pools benignos: `vae_elbo_b03` 47.40 % global (FA/h medio 0.979; semilla 44 1.334), `max_abs_z_12` 34.38 %, `mahalanobis_12` 51.20 %, `distinct_topics` 99.04 % (0 FA/h), `topic_entropy` 97.12 % (0 FA/h). `vae_elbo_b03-mahalanobis_12` -3.81 pp (IC95 -7.05 a -0.44); Puerta 1 disparada; Puerta 2 positiva no cumple; **veredicto: puertas cerradas en negativo, AE funcional sin superioridad demostrada**. L2 de `final_test` es fuera de soporte (99.04 % con `distinct_topics>=4`, max 6) y no reabre Enmienda 29. Afirmacion: VAE v3.1 INT8 en ESP32-S3, banco controlado, mejora vs `max_abs_z_12` en `attack_val5`, pero no supera a Mahalanobis ni a reglas simples; L2 inferior; sin validacion externa.
- **Actualizacion E4 (2026-12-31, Enmienda 38):** captura nueva `cal10c`+`cal10d` (19.05 h, 128 clientes) + `attack_val9` (64 clientes, 16 L2-cond). `roll_mean_4(payload_topic_eta2)` confirma `L2-cond`: 97.3 % recall a 1 FA/h (AUC 0.997, IC95 0.995-0.999, FA realizada 0.822 FA/h); `L2-seq`/`L2-drift`/`L2-takeover` 100 %, `L2-0` 0 %. Hibrido OR global 82.43 % pero 1.645 FA/h: recall >=80 % cumple, presupuesto 1 FA/h no (union de 4 alarmas a 1 FA/h); E5 pendiente: calibrar el OR a 1 FA/h. `attack_val9`/`cal10*` quemados.
- **Actualizacion E5 (2026-12-31, Enmienda 39):** captura nueva `cal10e`+`cal10f` (19.41 h) + `val9` (9.26 h benignas) + `attack_val10`. Implementacion literal del score combinado con `u_drift` por cliente NO confirma (empate de 74 ventanas del cliente max cal impide umbral 1 FA/h -> 0 % cond/seq/drift; solo namespace 100 %). Diagnostico: score de ventana `max(u_cond,u_seq)` a 1 FA/h da 0.324 FA/h en `val9` (3 FA) y recall `L2-cond` 97.5 % / `L2-seq` 100 % en `attack_val10`; regla de deriva por cliente falla portabilidad: 2/64 clientes benignos nuevos de `val9` superan el max de cal -> 21.37 FA/h. Pendiente E6: deriva como score de ventana. `cal10e/f`, `val9`, `attack_val10` quemados.
- **Hibrido v3.3 (2026-12-31, Enmienda 33):** preregistro e implementacion de `src/fase1_v33_hybrid_cusum.py` (CUSUM Mahalanobis k=1 por cliente + regla ACL, umbral calibrado solo en pools benignos fijos con cluster bootstrap B=400 alpha=0.95). Umbral primario near 206.8743 y shift 190111.7815; en `attack_val5` (quemado, exploratorio) CUSUM 0 FA / 32.69 % global / 0 % L2 / 65.38 % L1_sub, regla ACL 0 FA / 50 % global / 0 % L2 / 100 % L1_sub, hibrido OR igual a la regla; no confirmatorio; 160 tests OK.
- **Captura v3.4 (2026-12-31, Enmienda 34):** bloques nuevos con benignos dificiles (3-4 topics, churn) y L2 in-support. `val7_near` 153.60 FA/h (767 FA), `val7_shift` 0 FA/h, `attack_val6` con umbral near 119.56 FA/h (414 FA) y recall 55.89 % global / 37.50 % L2 / 74.28 % L1_sub; con umbral shift 0 FA y 0 % recall. Regla ACL 0 FA / 100 % L1_sub / 0 % L2; `distinct_topics >= 4` 389.02 FA/h en `attack_val6`. Veredicto: **limite de observabilidad del contrato de 12 features para L2**; sin reajuste de umbral ni superioridad; `val7_*`/`attack_val6` quemados; 168 tests OK (`out/fase1_v34_final_tests.log`).
- **Auditoria full-tap v3.5 (2026-12-31, Enmienda 35):** E0 sobre `attack_val6` reconstruye 3200 ventanas desde el tap (paridad base 0.0) y calcula 31 features extendidas con topics canonizados (`T0, T1, ...`) mas 3 de artefacto. L2-0 solo es separable por artefacto (`artifact_topic_suffix_c_share` AUC 1.000; HGB solo-artefacto OOF 1.000). Sin artefactos, la senal es pequena: max AUC L2 extendida `qos_transition_rate` 0.571 (IC95 0.416-0.739), `qos_topic_mean_span` 0.550, `inter_arrival_autocorr1` 0.538 (IC95 0.513-0.569, unico que excluye 0.5); base12 `qos_mean` 0.578 y `cusum_12` 0.618; HGB GroupKFold OOF 0.575/0.497/0.556 (base12/ext31/base+ext). L1_sub sigue separable (retain_ratio 0.989, mahalanobis 0.980). E1: generador de escalera L2 (`L2-0`, `L2-seq`, `L2-cond`, `L2-drift`, `L2-takeover`) con benignos emparejados, bloque `attack_val7` listo (64 clientes) sin capturar hasta preregistrar E2. 181 tests OK (`out/fase1_v35_final_tests.log`).
- **E2 escalera L2 (2026-12-31, Enmienda 36):** capturado `attack_val7` (seed 20270104, 64 clientes, 156800/156800 pubs, 6208/6208 subs, recovery 1.0, paridad 0.0, 3200 ventanas: 1040 `label=1`; 40 ataque / 20 benignos emparejados / 4 base). HGB GroupKFold OOF (base12/ext31/base+ext): `L2-0` 0.478/0.490/0.407; `L2-seq` 0.576/**1.000**/1.000; `L2-cond` 0.540/0.942/0.927; `L2-drift` 0.931/0.698/0.921; `L2-takeover` 0.685/0.262*/0.699; artefacto 1.000 en todas salvo takeover 0.987. Univariadas: `topic_repeat_run_mean_frac` 1.000 (seq), `payload_topic_eta2` 0.978 (IC95 0.967-0.988; cond), `topic_transition_unique_frac` 0.789 (drift); regla de namespace PUBLISH 0 FA y 100 % post-cambio en takeover. A 1 FA/h (1.928 h benignas, 24 clientes) el bootstrap exige 0 FA y el umbral queda sobre el maximo benigno: recall 0 % en todas las variantes (limite de exposicion, no hallazgo). A FPR 1 %: seq 100 %, cond 83.5 %, drift 13.5 %, takeover 12.5 %, L2-0 <=2.5 %. Conclusion: L2 con desviacion observable (secuencia, condicional, deriva, namespace) es detectable; L2-0 (mimica exacta) sigue invisible sin artefactos. Siguiente: E3 confirmatoria con captura nueva, semilla distinta y >=10 h benignas para calibrar 1 FA/h; 183 tests OK (`out/fase1_v36_final_tests.log`).
- **E3 escalera L2 con 20 h de calibracion (2026-12-31, Enmienda 37):** tres bloques nuevos con prefijo/semilla propios (`cal10a` zc/20270105, `cal10b` zd/20270106, `attack_val8` ay/20270107; 64 clientes x 4800 publishes): 307200/307200 pubs y 12224/12224 subs en cada uno, recovery 1.0, paridad 0.0, 6336 ventanas. Exposicion de calibracion 19.009 h (128 clientes). Con umbrales congelados a 1 FA/h, recall en `attack_val8`: `L2-seq` **100 %** (`topic_repeat_run_mean_frac`, FA/h 0.00, AUC 1.000), `L2-cond` 38.7 % (`payload_topic_eta2`, FA/h 0.55, AUC 0.982 IC95 0.978-0.985), `L2-drift` **100 %** (`drift_delta_score` cliente 8/8, 0/24 benignos), `L2-takeover` **100 %** (regla `foreign_namespace_share > 0`, FA/h 0.00), `L2-0` 0.2 % (control nulo). `hgb_ladder` entrenado en `attack_val7` y aplicado sin reentrenar da global 11.45 % (AUC 0.657, IC95 0.551-0.771): el score supervisado unico no confirma la escalera; el rendimiento viene de detectores especificos por desviacion. `attack_val8`/`cal10a`/`cal10b` quemados; 189 tests OK (`out/fase1_v37_final_tests.log`).
- **Cribado v3.2 (2026-12-31, Enmienda 32):** exploratorio con datos quemados. Cribado de familias sobre 12 features (`src/fase1_v32_model_screen.py`, `out/fase1_v32_model_screen/*`): a 0 FA, CUSUM Mahalanobis por cliente k=1 con umbral max train (62.2232) da 0 FA en `val5_near` (3200 ventanas) y 58.65 % global / 24.76 % L2 / 92.55 % L1_sub en `attack_val5`; con umbral oraculo a 0 FA da 62.98 / 31.97 / 93.99 %; el resto de familias (HGB, ExtraTrees, GMM8, Mahalanobis, regla `distinct_topics`) queda ~51-52 % global y L2 ~3.5-4.6 %; `max_abs_z_12` 34.50 % global. Sonda de features v2 (`src/fase1_v32_features_v2.py`, `out/fase1_v32_features_v2/*`): estaticas por topico no mejoran (52.0 % global), novedad de topics da 100 % por `lambda=0` del generador (0/3200 ventanas en `val5_near`); no confirmatorio; no se reafirma superioridad; 154 tests OK.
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
| M4 | Inferencia TFLM INT8 + medición de recursos (flash/SRAM/latencia) | ✅ Hecho (regenerado con datos corregidos; umbral p95 recalibrado con TFLM en placa) | `models/AE_MQTT_int8.tflite` (9 056 B; 2 164 params; 6 ops `FULLY_CONNECTED`); `firmware/main/inference.cc`, `model_data.c`; build IDF OK (imagen 1 028 704 B; DIRAM 132 022/341 760 = 38.63 %); flash COM3 OK; log real: `TFLM listo: arena_usada=2108 B de 8192 B`, `M4 golden rc=0 score=0.00346292 (TFLite ~0.00453693; deriva TFLM 1 LSB)`, `M4 score=42308.843750 thr=0.003828 anomaly=1 infer_us=387–401` (mediana ~394 µs; un pico aislado 950 µs); calibración TFLM: `out/tflm_calibration.json`, `out/tflm_metrics.csv` (8749 val + 4677 test) |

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
| Cuantización | input int8 scale `0.0315958634`, zp `-3`; output int8 scale `0.0317353606`, zp `-6` |
| Umbrales | FP32 p95/p99 `0.000920`/`0.002777`; INT8 TFLite `0.004543`/`0.006941`; **firmware TFLM placa p95 `0.00382812615`**, p99 `0.0069435211` |
| Imagen total | 1 028 704 B (Flash Code 745 626 B; Flash Data 166 716 B) |
| DIRAM usada / total | 132 022 / 341 760 B (38.63 %), libres 209 738 B |
| IRAM | 16 384 / 16 384 B (100 %) |
| Arena TFLM | 2 108 B usados de 8 192 B reservados |
| Heap interno en arranque | 308 127 B |
| Vector dorado en placa | TFLM `score=0.00346292` vs TFLite host `0.00453693` (rc=0); diferencia por 1 LSB en dos salidas INT8 TFLM vs TFLite, benigno sigue bajo umbral |
| Latencia de inferencia | `infer_us=387–401` en 60 ventanas `normal` simuladas (mediana ~394 µs; un pico 950 µs); ~0.39 ms |
| Calibración TFLM en placa | 8 749 ventanas benignas de validación + 4 677 de test enviadas por UART0 (`MQTTSTF_CALIB=1`, `src/calibrate_tflm.py`); p95 test: bal_acc 0.9734, FPR 0.05318, recall 1.0; p99: bal_acc 0.9956, FPR 0.00872, recall 1.0 |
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

## 3.2 Plan por fases y puertas (vigente desde 2026-12-30)

| Fase | Trabajo | Estado |
|---|---|---|
| Fase 0 — Auditoría de validez | Métricas threshold-free, saturación del umbral, ablación por grupos, regla simple, fuga clase-captura, stride/solapamiento | ✅ Ejecutada 2026-12-30 (§4.3) |
| Fase 1 — Benchmark difícil | Ventanas parciales por fracción de ataque, mimetismo L0/L1/L2, benigno OOD, evaluaciones a igual FPR y por episodio | 🔄 Protocolo v1 + E0 + E1 captura + **E2 desarrollo** ejecutados (placebo OK, OOD cercano OK, OOD con deriva falla). Pendiente: E2 real sobre testbed, paridad PC↔placa y E3/E4 |
| Fase 2 — Testbed propio | Mosquitto propio, clientes benignos, 3–4 familias controladas, captura/etiquetado por sesión/ventana | ⏳ Pendiente |
| Fase 3 — Selección de modelo | Comparar AE, PCA, Mahalanobis, RF y regla simple en el benchmark difícil | ⏳ Pendiente |
| Fase 4 — Federación con sentido | FL no-IID sobre benchmark difícil, métricas threshold-free, coste de comunicación, calibración local (ideal 2 placas) | ⏳ Pendiente |
| Fase 5 — TinyML completo | Features + inferencia + alerta en ESP32-S3; latencia p50/p95; energía con INA219; FP32 vs INT8 en todo el test | ⏳ Parcial (M4 golden/latencia 394 µs); energía bloqueada |
| Fase 6 — Escritura y revisión | Revisión sistemática, mapa de afirmaciones, tablas, figuras, paquete reproducible | ⏳ Pendiente |

**Puertas de decisión:**
- **Puerta 1 (disparada):** una sola feature (`payload_len_mean`) con regla de umbral simple iguala al AE a igual FPR; además la captura es identificable desde las features. → No se afirma superioridad del AE-MQTT.
- **Puerta 2:** si en el benchmark difícil el AE no supera a PCA/Mahalanobis/regla simple, se aplica Puerta 2: AE funcional sin superioridad demostrada (no se abandona el detector; el benchmark queda como instrumento de validación). (Pendiente de Fase 1/3.)
- **Puerta 3:** si la federación no mejora en el benchmark difícil, se reporta negativo con régimen no saturado. (Pendiente de Fase 4.)
- **Puerta 4:** sin segunda placa ni medición de energía, FL y energía quedan como simulación/estimación teórica. (Activa: 1 placa, sin INA219.)

---

## 4. Pipeline de datos y modelos

- [x] `data/` con MQTTset descargado y procesado — zip 879 MB en `data/raw/mqttset.zip` (ignorado); CSV crudos 3.4 GB; `src/prepare_mqttset.py` generó **62 451 ventanas** (61 274 benignas, 1 177 de ataque) en `data/processed/mqttset_windows.csv` (ignorado)
- [x] **Bug `payload_len` corregido (2026-12-30)**: antes `payload_len = mqtt.len` (longitud restante MQTT, incluía topic/variable header); ahora PUBLISH = `max(mqtt.len - 2 - len(topic_crudo_utf8) - (2 si QoS>0), 0)` y control = 0, según contrato de `features.py`. Cambiaron 62 451 ventanas (`payload_len_mean`, máx. delta 70.02 B); medianas nuevas benigno/malaria/malformed/flood = 1.36/99.52/1.84/2.44, bruteforce/slowite = 0.00. Evidencia: `out/payloadlen_fix_audit.json`, `tests/test_prepare_mqttset.py`; estado previo en tag `pre-payloadlen-fix` (`95bac05`)
- [x] Contrato del sobre MQTT + ventana `W=50` + 12 features (`src/features.py`, `src/sim_envelopes.py`, `src/README.md`) — 12 tests OK; paridad firmware↔Python verificada en placa
- [x] Split anti‑fuga (`src/baseline.py`) — temporal con purge 50 (70/15/15) y agrupado por día/captura; manifiestos `data/processed/splits_*.json`, `out/split_summary.csv` y auditoría `out/split_audit.json`
- [x] Auditoría del purge: **100 ventanas** faltantes = 50 en `train-val` (`legitimate_1w:42601..42650`) + 50 en `val-test` (`legitimate_1w:52018..52067`), **0 ataques**; agrupado sin descartes ni solapamiento
- [x] Modelo principal **AE‑MQTT** (autoencoder denso `12→32→16→8→16→32→12`, solo benigno, salida **linear**) y comparaciones MLP, Random Forest, Mahalanobis, PCA e **Isolation Forest** — `out/baseline_metrics.csv`, `out/baseline_metrics_summary.csv`, `models/AE_MQTT_fp32.keras`, `models/AE_MQTT_scaler.json`; 3 semillas 42/43/44
- [x] Métricas completas: balanced accuracy, macro‑F1, PR‑AUC, FPR, precisión/recall/F1 por clase, TN/FP/FN/TP y recall por familia (`malaria`, `malformed`, `bruteforce`, `slowite`, `flood`)
- [x] Umbrales **p95 y p99** calibrados solo con validación benigna — AE p95→p99: temporal bal_acc 0.9745→0.9951, FPR 0.0509→0.0097, precisión ataque 0.1186→0.4156; grouped bal_acc 0.9754→0.9952, FPR 0.0492→0.0096, precisión 0.8652→0.9706 (cifras regeneradas tras corregir `payload_len`)
- [x] MLP diagnosticado (`out/mlp_debug.json`): train AUC 1.0, val AUC 0.5 en 2/3 semillas; probados `class_weight` 1/10/50/100, 120 épocas y monitores `val_loss`/`val_auc`; no es bug, es falta de representatividad de ataques (49 en train vs malaria/malformed en test). En dato corregido temporal bal_acc 0.6720 / grouped 0.5003
- [x] Ablación (`out/feature_ablation.csv`): una característica sola (p95: `topic_len_mean` 0.9745/0.9745; `payload_len_std` 0.9738/0.9734; `payload_len_mean` 0.9727/0.9721) ya roza al AE y da PR‑AUC 1.0 → **riesgo de atajo**; drop‑one con AE queda 0.9719–0.9775; `retain_ratio` constante 0
- [x] Activación de salida (`out/ae_activation_comparison.csv`): `linear` (temporal bal_acc/macro-F1 0.9745/0.5930; agrupado 0.9754/0.9512) vs `tanh` (0.9751/0.5952; 0.9759/0.9523), diferencia ~0.0006; se mantiene `linear`
- [x] `src/fl_sim.py` (local-only, FedAvg/FedProx con `τ_k` local) — ejecutado: `out/fl_metrics.csv`, `out/fl_convergence.csv`, `out/fl_partition.json`
- [x] Cuantización INT8 → `models/AE_MQTT_int8.tflite` — 9 056 B; métricas FP32 vs INT8 en `out/int8_metrics.csv` y `out/int8_compare.json`
- [x] **Fase 1 — protocolo preregistrado v1 + E0**: criterio congelado antes del testbed (ventanas parciales por fracción de ataque, mimetismo L0/L1/L2, benigno OOD, splits por episodio con purga, recall@FPR 1/5 %, IC bootstrap por episodio, puertas E0-E5). E0: todas las familias de MQTTset mueven ≥1 feature (flood 8/12, malaria 10/12, malformed 10/12, bruteforce 8/12, slowite 8/12); cobertura planificada del testbed: flooding y dispositivo comprometido en AE, suscripción no autorizada parcial (`subscribe_rate`), anomalía de sesión/auth **no observable** → ACL/reglas. Evidencia: `docs/FASE1_PROTOCOLO.md`, `src/e0_matrix.py`, `tests/test_e0_matrix.py`, `out/fase1_e0_attack_feature_matrix.csv`, `out/fase1_e0_summary.json`, `out/fase1_e0_planned_coverage.csv`; 6 tests nuevos, 49 tests OK
- [ ] Ataques propios + captura etiquetada (compuerta 2 ene 12:00) - pendiente: piloto E1-E2 en broker dedicado 1884

### 4.1 Resumen real del Bloque A revisado (media de 3 semillas)

| Split | Modelo | Umbral | Bal. acc | Macro‑F1 | PR‑AUC | FPR | Recall ataque |
|---|---|---|---:|---:|---:|---:|---:|
| temporal | **AE‑MQTT** | p95 | 0.9745 | 0.5930 | 1.0000 | 0.0509 | 1.0000 |
| temporal | **AE‑MQTT** | p99 | 0.9951 | 0.7909 | 1.0000 | 0.0097 | 1.0000 |
| temporal | MLP | 0.5 | 0.6720 | 0.7384 | 0.7951 | 0.0000 | 0.3439 |
| temporal | RandomForest | 0.5 | 0.7857 | 0.8629 | 0.9527 | 0.0000 | 0.5714 |
| temporal | Mahalanobis | p95 | 0.9744 | 0.5924 | 1.0000 | 0.0512 | 1.0000 |
| temporal | PCA | p95 | 0.9753 | 0.5958 | 1.0000 | 0.0494 | 1.0000 |
| temporal | IsolationForest | p95 | 0.9754 | 0.5962 | 0.4200 | 0.0492 | 1.0000 |
| grouped | **AE‑MQTT** | p95 | 0.9754 | 0.9512 | 1.0000 | 0.0492 | 1.0000 |
| grouped | **AE‑MQTT** | p99 | 0.9952 | 0.9901 | 1.0000 | 0.0096 | 1.0000 |
| grouped | MLP | 0.5 | 0.5003 | 0.4324 | 0.2376 | 0.0000 | 0.0006 |
| grouped | RandomForest | 0.5 | 0.9853 | 0.9902 | 1.0000 | 0.0000 | 0.9706 |
| grouped | Mahalanobis | p95 | 0.9730 | 0.9467 | 1.0000 | 0.0540 | 1.0000 |
| grouped | PCA | p95 | 0.9744 | 0.9494 | 1.0000 | 0.0512 | 1.0000 |
| grouped | IsolationForest | p95 | 0.9739 | 0.9484 | 0.9994 | 0.0522 | 1.0000 |

> Cifras regeneradas tras corregir `payload_len` (2026-12-30 ~17:50–18:14). Resultados anteriores preservados en tag `pre-payloadlen-fix` (`95bac05`). Precisión ataque AE: temporal p95 0.1186 / p99 0.4156; agrupado p95 0.8652 / p99 0.9706.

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

### 4.3 Fase 0 — Auditoría de validez y atajos (2026-12-30, datos con `payload_len` corregido)

Scripts nuevos: `src/validity_audit.py`, `src/shortcut_audit.py`, `src/calibrate_tflm.py`; tests: `tests/test_validity_audit.py`, `tests/test_shortcut_audit.py`, `tests/test_prepare_mqttset.py`, `tests/test_calibrate_tflm.py`; **43 tests OK**. Evidencia: `out/validity_*` y `out/shortcut_*` (detalle en `src/README.md`, sección «Fase 0»). La auditoría reentrena los 6 modelos con la misma partición/semillas que `src/baseline.py`; `--reuse-scores` permite reanalizar sin reentrenar. Las cifras de esta sección sustituyen a las del estado `pre-payloadlen-fix` (`95bac05`).

**Métricas threshold-free e igualdad a igual FPR (test, media 3 semillas):**

| Modelo | ROC-AUC temp/group | PR-AUC temp/group | Mejor bal. acc temp/group | Recall @FPR 1 % temp/group | Recall @FPR 5 % temp/group |
|---|---:|---:|---:|---:|---:|
| AE-MQTT | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| RandomForest | 0.9762 / 1.0000 | 0.9527 / 1.0000 | 0.9762 / 1.0000 | 0.9524 / 1.0000 | 0.9524 / 1.0000 |
| Mahalanobis | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| PCA | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| IsolationForest | 0.9945 / 0.9998 | 0.4200 / 0.9994 | 0.9946 / 0.9954 | 0.9312 / 0.9961 | 1.0000 / 1.0000 |
| MLP | 0.8022 / 0.0076 | 0.7951 / 0.2376 | 0.8968 / 0.5015 | 0.7937 / 0.0050 | 0.7937 / 0.0071 |

- **A igual FPR** (umbral sobre benignos de test, tie-aware): AE-MQTT, Mahalanobis y PCA son idénticos: temporal bal. acc 0.9950 (FPR 1 %) / 0.9750 (FPR 5 %); agrupado 0.9951 / 0.9751; recall ataque 1.0. RandomForest agrupado recall 1.0 con FPR realizado 0.0000; temporal recall 0.9524 con FPR 0.0002 (bal. acc 0.9761). Isolation Forest temporal recall 0.9312/1.0 a FPR 1/5 %; agrupado 0.9961/1.0.
- **Saturación del umbral AE-MQTT**: FPR nominal 5.0/1.0 % de validación → real en test 5.09/0.97 % (temporal) y 4.92/0.96 % (agrupado); KS val-test 0.0085 / 0.0130; benignos de validación únicos 0.9997/0.9998 (sin empates masivos).

| Split | Política | FPR real | Recall | Mín. ataque / umbral | Mediana ataque / umbral | Ataques > máx. benigno test | Fracción meseta |
|---|---|---:|---:|---:|---:|---:|---:|
| temporal | p95 | 0.0509 | 1.0 | 1.74e4 | 1.30e6 | 100 % | 2.4e-4 |
| temporal | p99 | 0.0097 | 1.0 | 4.82e3 | 3.30e5 | 100 % | 2.4e-4 |
| grouped | p95 | 0.0492 | 1.0 | 2.53e4 | 1.10e9 | 100 % | ~1e-8 |
| grouped | p99 | 0.0096 | 1.0 | 7.50e3 | 3.20e8 | 100 % | ~1e-8 |

- **Recall por familia (AE)**: 1.0 en todas las familias del split (temporal: malformed 34, bruteforce 29; agrupado: malaria 1089, malformed 34). No hay familia difícil en MQTTset una vez separadas las capturas.

**Ablación por grupos / regla simple (`out/shortcut_group_ablation.csv`, `out/shortcut_simple_rule.csv`, `out/shortcut_two_sided_rule.csv`):**
- Mahalanobis solo-grupo p95 (temp/group): `topic` 0.9707/0.9682; `timing` 0.9748/0.9740; `payload` 0.9753/0.9741; `protocol` degenera (FPR 100 %; `qos_mean` benigno constante 0). AE completo 0.9745/0.9754; `drop_group` queda en 0.9720–0.9747.
- Regla de una cara `payload_len_mean > umbral p95 benigno val` (dirección aprendida en train): temporal bal. acc **0.7193**, FPR 0.117, recall 0.556; agrupado mejor `topic_len_mean` **0.9570**, FPR 0.057, recall 0.971. Ninguna regla de una cara iguala ahora al AE.
- Regla de dos caras `|z|` respecto a train benigno con umbral p99: `payload_len_mean` temporal bal. acc **0.9946**, FPR 0.0109, recall 1.0, ROC/PR-AUC 1.0; agrupado **0.9956**, FPR 0.0087, recall 1.0. `payload_len_std` da 0.9953/0.9949. Iguala o supera al AE p99 (0.9951/0.9952) → **Puerta 1 sigue disparada**.

**Fuga clase-captura (`out/shortcut_capture_leakage.json`):**
- 5 familias de ataque = **5 capturas** (malaria 1089, malformed 34, bruteforce 29, slowite 20, flood 5 ventanas); benigno = 1 captura estacionaria de 8 días.
- **0** ventanas de ataque dentro del rango temporal benigno; separación mínima 73.39 s (flood), resto 1.55e5–2.80e7 s. Ningún cliente de ataque coincide con los 5 clientes benignos.
- **100 %** de las ventanas de ataque tiene ≥1 feature fuera del rango benigno train p0.5–p99.5 (media 7.4–10.0 de 12 features fuera: bruteforce 8.07, flood 7.40, malaria 10.00, malformed 8.94, slowite 8.00).
- RF con CV identifica la **captura** con exactitud 0.99995 y macro-F1 **0.9895** desde las 12 features; identifica el **día benigno** con exactitud 0.131 y macro-F1 0.125 (azar 0.125). Deriva benigna máxima entre días: 0.0474 desviaciones; KS 0.0224.
- Distancia de centroides al centroide benigno (unidades estandarizadas): días benignos 0.022–0.053; capturas de ataque 77.6–27 812.7.

**Solapamiento/stride y fuga por split aleatorio (`out/shortcut_overlap_stride.json`, `out/shortcut_leaky_split_demo.csv`):**
- `stride=50`, `overlap=false`; `time_disjoint_fraction=1.0` (0 % de pares consecutivos con solape temporal). Autocorrelación lag-1 media absoluta en benigno 0.149 (razón de muestras efectivas ~0.74).
- RF con split aleatorio estratificado 70/30 (label+familia): bal. acc 1.0000, macro-F1 1.0000, recall 1.0, FPR 0; con split agrupado: 0.9853 / 0.9902 / 0.9706 / 0. El techo ya estaba saturado, pero el split aleatorio elimina la duda de memorización de captura.

---

### 4.4 Fase 1 — protocolo preregistrado y E0 (2026-12-30)

- **Protocolo:** `docs/FASE1_PROTOCOLO.md` (v1, preregistro) fija: AE-MQTT como modelo central y benchmark como instrumento; testbed propio en Mosquitto dedicado 1884; MQTTset no se rebanará; captura pcap/log/manifiesto; ventanas `W=50` stride 1 con etiqueta `k≥1` y estratos `1, 2-5, 6-10, 11-25, 26-49, 50`; splits por episodio/sesión con purga ≥49 mensajes; ≥30 episodios por celda y ≥3000 ventanas benignas no solapadas en test; recall@FPR 1 % y 5 % con IC bootstrap por episodio; mimetismo L0/L1/L2 fijado a priori; puertas E0-E5.
- **E0 (matriz ataque × feature):** criterio `|Cliff's δ| ≥ 0.33` o `≥5 %` fuera del soporte benigno train p0.5-p99.5. En MQTTset: todas las familias mueven ≥1 feature — flood 8/12 (5 ventanas), malaria 10/12 (1089), malformed 10/12 (34), bruteforce 8/12 (29), slowite 8/12 (20). Esto confirma que las familias actuales son fáciles; no sustituye E0 sobre el testbed.
- **Cobertura planificada del testbed (12 features congeladas):** flooding y dispositivo comprometido → AE; suscripción no autorizada/secuestro → parcial (`subscribe_rate`); anomalía de sesión/auth (`connect`, `disconnect`, `auth_fail`, denegaciones) → **no observable por el AE**, arquitectura híbrida ACL/reglas + log del broker.
- **Artefactos:** `out/fase1_e0_attack_feature_matrix.csv`, `out/fase1_e0_summary.json`, `out/fase1_e0_planned_coverage.csv`; `tests/test_e0_matrix.py` (6 tests); suite completa 49 tests OK.

### 4.5 Fase 1 — E1 piloto de captura (2026-12-30)

- **Mecanismo:** `src/fase1_tap.py` (tap TCP pasivo MQTT 3.1.1, proxy transparente `127.0.0.1:1884` → broker dedicado `127.0.0.1:11884`) y `src/fase1_pilot.py` (levanta Mosquitto dedicado con ACL/passwd efímeros, genera tráfico mixto benigno + flooding desde `dev_c` dentro de su ACL, intenta suscripción no autorizada y autenticación fallida). Enmienda 1 registrada en `docs/FASE1_PROTOCOLO.md`.
- **Resultados (`out/fase1_pilot/pilot_summary.json`):** 557 publishes esperados y **557 capturados** (`event_recovery_frac=1.0`), 1 SUBSCRIBE capturado, 5 CONNECT, errores del tap 0; **509 ventanas W=50 stride 1** (54 benignas, 455 con ataque); `feature_parity_max_abs_diff=0.0` (ventana deslizante vs. `compute_features`); `e1_pilot_capture_ok=true`.
- **Hallazgos de ACL/auth:** la autenticación fallida (`intruder`, pass incorrecta) devuelve CONNACK 5 y el log del broker muestra `disconnected: not authorised` (`broker_log_auth_fail=true`). Un `SUBSCRIBE` de `dev_a` a `lab/dev_c/#` (denegado por ACL) devuelve **SUBACK concedido `[1]`** y Mosquitto **no** escribe denegación en el log (`broker_log_acl_deny=false`), filtrando en silencio. Consecuencia: la capa AE no observa la decisión ACL; solo el intento en el cable (`subscribe_rate`). Se documenta como limitación de captura/ACL y se cubre con reglas/log.
- **Artefactos:** `src/fase1_tap.py`, `src/fase1_pilot.py`, `tests/test_fase1_tap.py` (7 tests), `tests/test_fase1_pilot.py` (4 tests), `out/fase1_pilot/{pilot_summary.json,tap_events.jsonl,manifest.json,pilot_windows.csv,broker_pilot.log}`; suite completa **60 tests OK**.
- **Pendiente E1/E2:** paridad PC↔placa sobre los triggers del piloto y E2 (placebo AUC 0.45–0.55, bloque benigno OOD con FPR ≤2 % a nominal 1 %) antes de capturas largas.

### 4.6 Fase 1 — E2 de desarrollo con episodios simulados (2026-12-30)

- **Scripts:** `src/fase1_episodes.py` (simulador de episodios benignos/ataque con las 12 features congeladas), `src/fase1_e2.py` (entrena AE-MQTT y AE sin `payload_len_mean`, 3 semillas 42/43/44; placebo 40 sorteos por semilla; umbrales p95/p99 de validación benigna).
- **Splits:** train 2880 ventanas/24 clientes; val 640/8; test ID 1440/12; OOD cercano 3200/16; OOD con deriva 3200/16; ataque de sanity 3012/4 clientes (flood/compromised/mimic_l1). Todos los `client_id` con igual longitud para evitar fuga por `topic_len_mean`.
- **Resultado p99 (AE12):** placebo AUC medio **0.5034** (OK 0.45–0.55); FPR OOD cercano **1.32 %** (OK ≤2 %); FPR OOD con deriva **99.05 %** (falla ≤2 %); recall sanity flood 1.0, compromised 1.0, mimic_l1 0.667. AE sin `payload_len_mean`: placebo 0.4949; OOD cercano 1.17 %; OOD con deriva 72.66 %.
- **Lectura:** el harness de placebo no muestra sesgo de etiqueta; el AE es muy sensible a deriva benigna fuerte en las features. El gate E2 **real** (testbed) queda pendiente: hay que definir el bloque OOD realista y política de calibración/adaptación antes de capturas largas. No se afirma superioridad ni se toca el test final.
- **Lección:** la primera corrida dio FPR OOD cercano ~99 % por una fuga artificial del simulador (longitud del `client_id` embebida en el tópico); se igualó la longitud de IDs antes de fijar los resultados y quedó documentado.
- **Evidencia:** `out/fase1_e2/{e2_summary.json,e2_metrics.csv,e2_placebo.csv,e2_split_summary.json}`, tests `tests/test_fase1_episodes.py` (6) y `tests/test_fase1_e2.py` (3); suite completa **69 tests OK**.

### 4.7 Fase 1 — E2 calibración con bloque benigno OOD separado (2026-12-30)

- **Script:** `src/fase1_e2_cal.py` (splits de desarrollo + calibración: 8 clientes OOD cercanos y 8 con deriva, 3200 ventanas; test OOD no visto reutilizado del E2).
- **Resultado (p99):** `val_p99` FPR OOD deriva 99.05 % (AE12) / 72.66 % (AE11); `cal_mix_p99` 7.68 % / 3.02 % (recall compromised 0.29 / 1.0); `cal_shift_p99` 6.05 % (AE12, 4.6–8.9 % por semilla) / 1.72 % medio AE11 (semillas 2.78/1.12/1.25 %, una >2 %); AE11 recall flood 1.0, compromised 1.0, mimic_l1 0.0.
- **Lectura:** quitar `payload_len_mean` mejora la robustez a deriva de payload; la calibración específica casi alcanza el gate en AE11 pero no es consistente. La deriva benigna fuerte sigue siendo limitación real; **no se declara superado el gate E2**.
- **Evidencia:** `out/fase1_e2_cal/{e2_cal_summary.json,e2_cal_summary.csv,e2_cal_metrics.csv}`, `tests/test_fase1_e2_cal.py`; suite **71 tests OK**.

### 4.8 Fase 1 — bloque piloto OOD real en el testbed 1884 (2026-12-30)

- **Script:** `src/fase1_real_ood.py`: 8 clientes `near` + 8 `shift`, ACL/passwd efímeros, 600 publishes/cliente, tap pasivo 1884→11884; sin tocar 1883.
- **Resultado:** 9600/9600 publishes recuperados (recovery 1.0), 0 errores, paridad 0.0; 96 ventanas no solapadas (stride 50) por grupo (192 total; mínimo de 3000 no alcanzado) y 4408 stride 1 por grupo.
- **Deriva real (medias):** near publish_rate 9.59, payload 23.69 B, distinct 2.0, entropy 0.83, qos 0.12, retain 0; shift publish_rate 6.35, payload 66.18 B, distinct 4.0, entropy 1.93, qos 0.46, retain 0.020, inter_arrival_std 191.9 vs 9.8 ms.
- **Lectura:** captura real y deriva verificadas; bloque demasiado corto para el gate E2. Siguiente: captura larga con train/val/cal/test reales y evaluación AE12/AE11/regla `|z|`.
- **Evidencia:** `out/fase1_real_ood/{manifest_real.json,tap_events_real.jsonl,real_ood_windows.csv,real_ood_feature_summary.csv,real_ood_summary.json}`, `tests/test_fase1_real_ood.py`; suite **74 tests OK**.

### 4.9 Fase 1 — captura larga real de train y val en 1884 (2026-12-30)

- **Script:** `src/fase1_real_capture.py` (particiones train/val/test/ood/cal; IDs únicos de 5 caracteres; ACL/passwd efímeros; tap pasivo 1884→11884).
- **train:** 64 clientes near × 2450 publishes = 156800; 389.6 s; recovery 1.0 (156800/156800), 0 errores, paridad 0.0; 3136 ventanas stride 50 (mínimo ≥3000 cumplido) y 153664 stride 1 locales.
- **val:** 16×800 = 12800; 128.6 s; recovery 1.0, 0 errores, paridad 0.0; 256 ventanas stride 50.
- **Medias train:** publish_rate 9.02, inter_arrival_mean 119.8 ms, topic_len 12.0, depth 3.0, distinct_topics 2.08, entropy 0.91, qos 0.16, retain 0, payload 25.17 B, payload_std 3.13. Val: rate 8.85, payload 24.08 B, entropy 0.86, qos 0.19.
- **Estado:** train y val reales capturados; faltan test/ood_near/ood_shift/cal reales antes de entrenar y evaluar. Crudos grandes (`manifest.json`, `tap_events.jsonl`, `broker.log`, `windows_stride1.csv`) quedan locales ignorados.
- **Evidencia:** `out/fase1_real_capture/{train,val}/{summary.json,windows_stride50.csv}`; `.gitignore`; `tests/test_fase1_real_capture.py`; suite **76 tests OK**.

### 4.10 Fase 1 — captura real de test en 1884 (2026-12-30)

- **test:** 64 clientes near (IDs `teNNN`) × 2450 publishes = 156800; 391.0 s; recovery 1.0 (156800/156800), 0 errores, paridad 0.0; 3136 ventanas stride 50 (≥3000) y 153664 stride 1 locales.
- **Medias:** publish_rate 9.09, inter_arrival_mean 118.6 ms, topic_len 12.0, depth 3.0, distinct 2.16, entropy 0.97, qos 0.19, retain 0, payload 24.63 B, payload_std 3.35. Consistente con train/val.
- **Estado:** train, val y test reales capturados; faltan ood_near/ood_shift/cal reales antes de entrenar/evaluar. Test separado por clientes y tiempo; no se usa para calibrar.
- **Evidencia:** `out/fase1_real_capture/test/{summary.json,windows_stride50.csv}`, Enmienda 6, **76 tests OK**.

### 4.11 Fase 1 — captura real de ood_near y ood_shift en 1884 (2026-12-30)

- **ood_near:** 64 clientes near (IDs `onNNN`) × 2450 = 156800; 390.0 s; recovery 1.0, 0 errores, paridad 0.0; 3136 ventanas stride 50 (≥3000). Medias: publish_rate 9.18, payload 24.94 B, distinct 2.02, entropy 0.88, qos 0.17, retain 0, inter_arrival_std 12.9 ms.
- **ood_shift:** 64 clientes shift (IDs `osNNN`) × 2450 = 156800; 630.4 s; recovery 1.0, 0 errores, paridad 0.0; 3136 ventanas stride 50 (≥3000). Medias: publish_rate 7.55, payload 66.33 B, distinct 4.05, entropy 1.95, qos 0.44, retain 0.0248, inter_arrival_std 184.9 ms.
- **Lectura:** ood_near consistente con train/test; ood_shift reproduce deriva benigna fuerte real. Faltan bloques cal_near/cal_shift reales; después entrenar/evaluar AE12/AE11/regla `|z|`.
- **Evidencia:** `out/fase1_real_capture/{ood_near,ood_shift}/{summary.json,windows_stride50.csv}`, Enmienda 7, **76 tests OK**.

### 4.12 Fase 1 — captura real de cal_near y cal_shift en 1884 (2026-12-30)

- **cal_near:** 64 clientes near (IDs `cnNNN`) × 800 = 51200; 128.6 s; recovery 1.0, 0 errores, paridad 0.0; 1024 ventanas stride 50. Medias: publish_rate 9.37, payload 25.77 B, distinct 1.83, entropy 0.71, qos 0.16, retain 0, inter_arrival_std 13.1 ms.
- **cal_shift:** 64 clientes shift (IDs `csNNN`) × 800 = 51200; 206.4 s; recovery 1.0, 0 errores, paridad 0.0; 1024 ventanas stride 50. Medias: publish_rate 8.54, payload 67.61 B, distinct 3.95, entropy 1.92, qos 0.41, retain 0.0259, inter_arrival_std 181.4 ms.
- **Dataset real completo:** train 3136, val 256, test 3136, ood_near 3136, ood_shift 3136, cal_near 1024, cal_shift 1024 ventanas no solapadas; recovery 1.0 y paridad 0.0 en todas. Calibración separada de val/test.
- **Siguiente:** entrenar AE12/AE11 con train benigno real y evaluar en test + OOD (FPR/recall@FPR 1 % y 5 %, regla `|z|`).
- **Evidencia:** `out/fase1_real_capture/{cal_near,cal_shift}/{summary.json,windows_stride50.csv}`, Enmienda 8, **76 tests OK**.

### 4.13 Fase 1 — evaluación real solo-benigno de AE12/AE11/reglas |z| (2026-12-30)

- **Script:** `src/fase1_real_eval.py`; entrena solo con train real benigno (3136 ventanas, semillas 42/43/44, scaler solo train); mide FPR en test/ood_near/ood_shift reales.
- **val_p99 (media 3 semillas):** AE12 FPR test 3.23 %, ood_near 3.98 %, ood_shift 99.54 %; AE11 3.17 %, 4.00 %, 90.26 %; `max|z|` 5.52 %, 4.82 %, 100 %; oráculo payload_mean 1.24 %, 0.06 %, 100 %.
- **cal_mix_p99:** AE12 0 %, 0 %, 0.02 %; AE11 0 %, 0 %, 0.06 %; `max|z|` 0 %, 0 %, 0.06 %; oráculo 0 %, 0 %, 1.18 %. Umbral AE12 66.7–78.4; AE11 18.7–175.1 (alta variabilidad por semilla).
- **Lectura:** la calibración OOD controla el FPR benigno (parte E2) pero con umbral alto; AE12/AE11/`max|z|` rinden casi igual en benigno (sin evidencia de superioridad; Puerta 1 activa).
- **Limitación:** todas las particiones reales son label=0; no hay ataques reales ni placebo, por lo que NO se calcula recall/AUC de ataque y E2 no se declara superado.
- **Evidencia:** `out/fase1_real_eval/{real_eval_metrics.csv,real_eval_summary.csv,real_eval_summary.json,real_eval_score_quantiles.csv}`, `models/fase1_real/*`, tests 80 OK.

### 4.14 Fase 1 — captura real mixta de ataques attack_test (2026-12-30)

- **Diseño congelado a priori:** `src/fase1_real_attacks.py`; 122 clientes IDs nuevos (32 benignos near `abNNN` + 90 atacantes `atNNN`); 30 por familia (flood, compromised, subscribe), 10 por variante L0/L1/L2; concurrentes; 400 publishes base/cliente (flood L2 añade 5 cada 50). 49150 publishes y 800 subscribes planificados.
- **Recuperación:** 49150/49150 publishes (1.0), 800/800 subscribes (1.0), 0 errores, 0 desalineaciones, paridad 0.0; 64.4 s.
- **Ventanas W=50 stride 50:** 976 (276 label 0, 700 label 1). Familias: flood 230, compromised 240, subscribe 230. Variantes: L0 240, L1 240, L2 220. Estratos: 1→70, 2-5→190, 6-10→40, 11-25→0, 26-49→0, 50→400 (vacíos visibles).
- **Evidencia:** `out/fase1_real_attacks/attack_test/{summary.json,windows_stride50.csv}`, Enmienda 10, tests nuevos OK.

### 4.15 Fase 1 — evaluación real con ataques AE12/AE11/reglas |z| (2026-12-30)

- **Script:** `src/fase1_real_attack_eval.py`; entrena solo con train benigno real (3 semillas); evalúa attack_test y bloques benignos; bootstrap IC95 por cliente/episodio (1000).
- **Recall@FPR1 (test benigno 0.99 %):** AE12 71.62 % (IC 62.81–79.72); AE11 sin payload 77.90 % (69.70–85.19); `max|z|` 12 73.57 % (64.54–81.22); oráculo payload 14.00 %.
- **Recall@FPR5:** AE12 89.95 %, AE11 93.05 %, `max|z|` 93.29 %, oráculo 17.00 %.
- **Despliegue:** val_p99 recall 84.76/86.19 % (AE12/AE11) pero FPR ood_shift 99.54/90.26 %; cal_mix_p99 FPR ≤0.06 % pero recall 0.00/0.76 %. Ningún umbral único resuelve ambos.
- **Puerta 2:** AE11 supera a `max|z|` en +4.33 pp (<5) a igual FPR 1 % → AE funcional sin superioridad demostrada; AE12 por debajo de `max|z|`. Puerta 1 activa.
- **Placebo:** pendiente de medir; E2 no se declara superado.
- **Evidencia:** `out/fase1_real_attack_eval/{attack_eval_metrics.csv,attack_eval_summary.csv,attack_eval_summary.json}`, Enmienda 11, 87 tests OK.

### 4.16 Fase 1 - auditoria del atajo subscribe, fusion y CUSUM en desarrollo (2026-12-30)

- **Sin `subscribe` (flood+compromised, 470 ventanas):** recall@FPR1 AE11 **70.07 %**, AE12 **66.74 %**, `max|z|_12` **75.11 %**; la ventaja global de AE11 (+4.33 pp) desaparece y `max|z|` queda +5.04 pp arriba.
- **Regla `subscribe_rate > 0`:** detecta 100 % de la familia `subscribe` (230/230) y 0 % de flood/compromised; FPR 0 % en benignos v1 porque ningun cliente benigno v1 se suscribia. Confirma el atajo del banco.
- **Bootstrap pareado por cliente/episodio (medias de 3 semillas):** global AE11-max|z| +4.33 pp (IC95 -1.48 a +10.65); flood+compromised -5.04 pp (-10.31 a +0.42); L2 +24.09 pp (+8.83 a +39.94), con deltas por semilla -1.36/+21.36/+52.27 pp (senal en L2 pero IC ancho y alta variabilidad).
- **Fusion AE11+max|z| (p-valores en `cal_mix`) y CUSUM piloto (8 ventanas/cliente):** fusion ~0.5 pp por debajo de AE11 (0.776 vs 0.778); CUSUM empeora en capturas cortas (recall 0.595-0.630). Solo desarrollo.
- **Evidencia:** `out/fase1_dev_shortcut_audit/*`, `out/fase1_dev_fusion_cusum/*`, `src/fase1_dev_shortcut_audit.py`, `src/fase1_dev_fusion_cusum.py`, tests OK.

### 4.17 Fase 1 - banco v2 con suscripciones benignas y test final escalonado (2026-12-30)

- **Protocolo v2 congelado antes del test final** (Enmienda 12): AE12 principal, AE11 ablacion predeclarada; suscripciones benignas autorizadas cada 25 publishes; metrica primaria 1 falsa alarma/hora; test final semilla 20261230.
- **Capturas benignas v2:** train 156800/156800 publishes y 6208/6208 subscribes (3200 ventanas), val 12800/12800 y 496/496 (256), cal_near 51200/51200 y 1984/1984 (1024), cal_shift 51200/51200 y 1984/1984 (1024); recovery 1.0, 0 errores, paridad 0.0. `subscribe_rate` benigno medio 0.327-0.365 (antes 0): el atajo queda eliminado.
- **Test final `final_test` (semilla 20261230):** 64 clientes x 2450; 156800/156800 publishes, 6208/6208 subscribes, recovery 1.0, 0 errores, paridad 0.0; 3200 ventanas (2368 benignas; 832 ataque: 416 L2 + 416 L1_sub); estratos 2-5 = 32, 50 = 800, resto 0 (vacios visibles). Exposicion benigna 3.747 h. Una corrida previa accidental con semilla 42 se descarto.
- **Evidencia:** `out/fase1_v2_capture/{train,val,cal_near,cal_shift}/*`, `out/fase1_v2_final_test/final_test/*`, `src/fase1_v2_capture.py`, Enmienda 12, tests OK.

### 4.18 Fase 1 - evaluacion final v2 a igual 1 falsa alarma/hora (2026-12-30)

- **Umbral fijo por metodo con benignos del test final (<=1 FA/h); media de 3 semillas, deteccion por ventana:**

| Metodo | Recall global | Recall L2 | Recall L1_sub | FPR ventana | FA/h |
|---|---|---|---|---|---|
| AE12 | 20.51 % | 5.61 % | 35.42 % | 0.127 % | 0.80 |
| AE11 | 24.52 % | 5.29 % | 43.75 % | 0.127 % | 0.80 |
| max|z|_12 | 38.58 % | 1.92 % | 75.24 % | 0.084 % | 0.53 |
| Fusion AE11+max|z| | 25.40 % | 5.21 % | 45.59 % | 0.113 % | 0.71 |

- **CUSUM (k=1):** recall global AE12 0.16 %, AE11 0.72 %, max|z| 0.00 %, fusion 0.24 %; FPR 0. No util a este umbral en capturas de ~6.4 min.
- **Bootstrap pareado (2000):** global AE11-max|z| **-14.06 pp (-23.44 a -5.29)**; AE12-max|z| **-18.07 pp (-29.29 a -6.49)**; fusion-max|z| **-13.18 pp (-21.76 a -4.89)**; fusion-AE11 +0.88 pp (-0.52 a +2.20). L2: AE11-max|z| +3.37 pp (+1.36 a +6.17); AE12-max|z| +3.69 pp (+0.48 a +8.81); fusion-AE11 -0.08 pp (-0.24 a 0.00). L1_sub: AE11-max|z| -31.49 pp (-42.71 a -20.03).
- **Lectura:** en datos nuevos el AE no supera a `max|z|` en global; `max|z|` gana en global y L1_sub; AE11 solo supera ligeramente en L2 (5.29 % vs 1.92 %), con recall absoluto muy bajo. La fusion no mejora. **Puertas 1 y 2 siguen activas; sin superioridad demostrada.**
- **Evidencia:** `out/fase1_v2_final_eval/{final_eval_metrics.csv,final_eval_summary.csv,final_eval_summary.json,final_paired_delta.csv}`, `src/fase1_v2_final_eval.py`, `tests/test_fase1_v2_final_eval.py`, Enmienda 13, 100 tests OK.

### 4.19 Fase 1 - placebo de etiquetas en test final v2 (2026-12-30)

- **Diseno:** `src/fase1_v2_placebo.py` usa solo los 32 clientes realmente benignos (`final_kind == "benign"`, 1600 ventanas) y excluye las ventanas benignas previas de clientes que luego se comprometen. Etiqueta al azar un cliente benigno como pseudo-atacante, 200 sorteos por modelo/semilla, semillas 42/43/44; no reentrena ni ajusta con el placebo.
- **Resultado:** AUC placebo medio AE12 0.5064 (rango por semilla 0.4936-0.5288), AE11 0.4943 (0.4844-0.5054), `max|z|` 0.5015 (0.4942-0.5054); los tres dentro de 0.45-0.55. El AUC por sorteo es ancho por heterogeneidad de clientes benignos, no por fuga.
- **Lectura:** no hay evidencia de fuga de etiqueta en el harness de evaluacion. Con placebo medido y FPR OOD <=2 % con `cal_mix_p99` (0.00-0.06 %), la parte de validez de E2 queda cubierta; **no implica superioridad del AE** y el coste de recall de `cal_mix_p99` sigue siendo limitacion de despliegue. Puertas 1 y 2 activas.
- **Evidencia:** `out/fase1_v2_placebo/{placebo_per_seed.csv,placebo_draws.csv,placebo_summary.csv,placebo_summary.json}`, `src/fase1_v2_placebo.py`, `tests/test_fase1_v2_placebo.py`, Enmienda 14; 103 tests OK.

### 4.20 Fase 1 - protocolo de tau local por FA/h (2026-12-30)

- **Script:** `src/fase1_tau_protocol.py`; calibra tau solo con `cal_near` (1024 ventanas, 1.543 h), `cal_shift` (1024, 2.018 h) o `cal_mix` (2048, 3.561 h); no carga `final_test` ni `test`/`ood_*` v1. Presupuesto primario 1 FA/h (sensibilidad 0.1/0.5/1/2); umbral tie-aware; `--external-csv` listo para validacion independiente.
- **Resultado 1 FA/h (media 3 semillas):** tau `cal_near` AE12 0.134 / AE11 0.105 / max|z| 3.155; in-sample 0.65/0.65/0 FA/h, pero en `cal_shift` cross-profile **499.2/488.2/507.5 FA/h**. Tau `cal_shift` AE12 105.07 / AE11 179.41 / max|z| 68.38: 0.99 FA/h in-sample en shift y 0 en near. Tau `cal_mix` AE12 102.65 / AE11 178.69 / max|z| 68.32: 0 FA/h en near y 1.49 FA/h en shift (0.84 FA/h agregado en 3.561 h).
- **Lectura:** el umbral local es obligatorio (usar tau de near en shift dispara ~500 FA/h). `cal_mix` cumple el presupuesto agregado pero no garantiza <=1 FA/h por perfil. A 1 FA/h, 3.561 h solo permiten 3 FA; se necesitan >=10 h por sitio para ~10 alarmas esperadas (100 h para 0.1 FA/h). Los tau actuales son preeliminares y demuestran el protocolo, no una garantia de despliegue.
- **Evidencia:** `out/fase1_tau_protocol/*`, `src/fase1_tau_protocol.py`, `tests/test_fase1_tau_protocol.py`, Enmienda 15. **No se toco `final_test`; Puertas 1 y 2 activas.**

### 4.21 Fase 1 - validacion externa del tau con holdout benigno v2 (2026-12-30)

- **Captura:** `holdout_near` (hnNNN) y `holdout_shift` (hsNNN) nuevos, 64 clientes x 2450 publishes cada uno; 156800/156800 publishes y 6208/6208 subscribes por bloque, 0 errores, paridad 0.0; 3200 ventanas por bloque; 4.854 h y 6.658 h; **11.512 h combinadas**.
- **Validacion 1 FA/h con tau `cal_mix` (media 3 semillas):** AE12 102.65 -> holdout_near 0, holdout_shift 2.55 FA/h (17 FA), holdout_mix 1.48 FA/h; AE11 178.69 -> 0, 3.00 FA/h (17-26 FA), 1.74 FA/h; `max|z|` 68.32 -> 0, 9.91 FA/h (66 FA), 5.73 FA/h. **No cumple el presupuesto de 1 FA/h en el bloque independiente.**
- **`cal_shift`:** AE12 1.48 / AE11 1.68 / `max|z|` 5.73 FA/h en holdout_mix; similar a `cal_mix`. **`cal_near`:** se rompe en shift (458.7-475.8 FA/h) y en holdout_mix (266.1-275.2 FA/h).
- **Lectura:** el fallo no era solo falta de horas; nuevos clientes del mismo perfil tienen colas de score mas altas que los 64 clientes de calibracion. Se necesita mas cobertura de clientes y/o umbral por cliente/robusto; `holdout_*` queda quemado como validacion y no se usara para elegir tau. Cualquier ajuste se congela y valida en captura nueva. Sin ataques en este bloque: no hay recall. **Puertas 1 y 2 activas.**
- **Evidencia:** `out/fase1_v2_capture/holdout_{near,shift}/*`, `out/fase1_tau_protocol_external_{near,shift,mix}/*`, Enmienda 16.

### 4.22 Fase 1 - calibracion robusta por cliente y validacion val2 (2026-12-30)

- **Preregistro (Enmienda 17):** umbral cluster bootstrap por cliente (`B=400`, cuantil 0.95, tie-aware) calibrado por perfil (`cal_near`/`cal_shift`) y validado en captura nueva `val2_near`/`val2_shift` (64x2450; semilla 20261230; IDs `vnNNN`/`vsNNN`). Criterio: media de 3 semillas <=1.00 FA/h en ambos bloques emparejados; sin reajuste sobre `val2`.
- **Diagnostico previo (holdout quemado):** umbral por cliente con linea base de 24 ventanas dio 15.82-24.16 FA/h; descartado como metodo.
- **Captura val2 (completada):** `val2_near` 156800/156800 pubs, 6208/6208 subs, 393.381 s, 3200 ventanas, 4.8309 h; `val2_shift` 156800/156800, 6208/6208, 665.358 s, 3200 ventanas, 7.3190 h; recovery 1.0, 0 errores, paridad 0.0, `capture_ok=true`.
- **Validacion 1 FA/h con cluster bootstrap (media 3 semillas):** en `val2_near` AE12 6.486 FA/h (7/67/20 FA; tau 0.1493), AE11 4.002 (11/43/4; tau 0.1228), `max|z|` 0.207 (1/1/1; tau 3.1548). En `val2_shift` AE12 0.638 (5/4/5; tau 159.795), AE11 0.683 (5/5/5; tau 301.207), `max|z|` 0.683 (5/5/5; tau 91.741). **NO cumple el criterio <=1.00 FA/h en ambos bloques emparejados para AE12/AE11**; `max|z|` si cumple en val2 pero con 1 solo FA en near y sin recall. `val2_*` quemado; sin reajuste. **Puertas 1 y 2 activas.**
- **Evidencia:** `out/fase1_v2_capture/val2_{near,shift}/*`, `out/fase1_tau_protocol_val2_{near,shift}/*`, `src/fase1_tau_protocol.py`, `tests/test_fase1_tau_protocol.py`; Enmienda 17.

### 4.23 Fase 1 - calibracion agregada con val2 quemado y validacion val3 (2026-12-31)

- **Preregistro (Enmienda 18):** reutilizar `val2_*` (ya quemado como validacion) como datos de calibracion y mantener el mismo metodo `cluster_bootstrap` (`B=400`, alpha=0.95, tie-aware), sin cambiar modelo ni features: `cal_near`+`val2_near` = 128 clientes, 4224 ventanas, 6.3743 h; `cal_shift`+`val2_shift` = 128 clientes, 4224 ventanas, 9.3367 h. Congelar umbrales antes de capturar y validar sobre bloques nuevos `val3_near` (`wnNNN`) y `val3_shift` (`wsNNN`), 64x2450, semilla 20261230, offsets 110/120; criterio media 3 semillas <=1.00 FA/h en ambos bloques emparejados; sin reajuste sobre `val3`.
- **Umbrales congelados antes de la captura (1 FA/h, `out/fase1_tau_protocol_cal2_{near,shift}/*`):** en near AE12 0.331950 / 0.521242 / 0.130901 (semillas 42/43/44), AE11 0.183980 / 0.127966 / 0.194048, `max|z|` 3.886986 (las 3); en shift AE12 155.194987 / 171.060975 / 174.962229, AE11 380.741561 / 216.037591 / 360.550327, `max|z|` 95.010029 (las 3). `calibration_length_adequate=false` en ambos (6.37 h y 9.34 h, por debajo de 10 h).
- **Captura completada (2026-12-31):** `val3_near` 156800/156800 pubs, 6208/6208 subs, 3200 ventanas, 386.361 s, **4.7590 h**, 0 errores/desalineaciones, paridad 0.0; `val3_shift` 156800/156800 pubs, 6208/6208 subs, 3200 ventanas, 718.663 s, **6.9885 h**, 0 errores/desalineaciones, paridad 0.0; `capture_ok=true` ambos.
- **Resultado 1 FA/h con tau congelado (cluster bootstrap agregado, 3 semillas):** `val3_near` y `val3_shift` -> **0 FA, 0.000 FA/h, 0.000 % FPR en las 3 semillas para AE12, AE11 y `max|z|`**. Criterio media <=1.00 FA/h en ambos bloques: **cumple**. Cota superior exacta de Poisson al 95 % con 0 eventos: 0.630 FA/h (val3_near) y 0.429 FA/h (val3_shift), ambas <1. `calibration_length_adequate=false` (6.37 h / 9.34 h <10 h), tau preliminares; `val3_*` quemado; sin reajuste. Evidencia: `out/fase1_v2_capture/val3_{near,shift}/*`, `out/fase1_tau_protocol_val3_{near,shift}/*`. **No implica superioridad del AE; Puertas 1 y 2 activas; `final_test` intacto.**

### 4.24 Fase 1 - validacion de ataque con tau congelado `attack_val3` (2026-12-31)

- **Preregistro (Enmienda 19, antes de capturar):** bloque nuevo `attack_val3` con `capture_final` (`--final-test`), semilla **20261231**, salida `out/fase1_v2_attack_val3/final_test/`; 64 dispositivos x 2450 publishes (32 benignos, 32 comprometidos tras 1200 publishes: 16 L2 + 16 L1_sub), suscripciones benignas cada 25. Integridad exigida: publishes >=0.999, subscribes >=0.99, 0 errores, 0 desalineaciones, paridad 0.0.
- **Tau congelado:** `out/fase1_tau_protocol_val3_near/tau_thresholds_per_seed.csv`, `cal_source=cal_near`, `target_fa_per_hour=1.0` (AE12 0.331950/0.521242/0.130901; AE11 0.183980/0.127966/0.194048; `max|z|` 3.886986). Sin recalibrar con el bloque de ataque; AE/scaler solo con train/val v2.
- **Metricas preregistradas:** recall global, L2 y L1_sub; FA absolutas, horas benignas, FA/h y FPR; bootstrap pareado por cliente (2000) para deltas AE12/`AE11`-`max|z|`; criterio de control FA/h <=1.00 y superioridad AE +5 pp con IC95 que excluya 0. Sin CUSUM ni fusiones post hoc. `final_test` intacto; bloques quemados; Puertas 1 y 2 activas.
- **Captura completada (2026-12-31):** `attack_val3` 156800/156800 pubs, 6208/6208 subs, 3200 ventanas (2368 benignas, 832 ataque: 416 L2 + 416 L1_sub), 3.6006 h benignas, 385.65 s, 0 errores/desalineaciones, paridad 0.0, `capture_ok=true`; estratos 2-5=32, 50=800, resto 0.
- **Resultado a tau fijo (medias de 3 semillas):** AE12 recall global 6.65 % (sd 10.69), L2 1.92 %, L1_sub 11.38 %, 0 FA, 0.000 FA/h; AE11 10.10 % (sd 7.45), L2 3.21 %, L1_sub 16.99 %, 1 FA en semilla 44, 0.093 FA/h; `max|z|` 14.18 %, L2 0.24 %, L1_sub 28.13 %, 0 FA, 0.000 FA/h. Por semilla global AE12 0.72/0.24/18.99 %, AE11 2.16/16.95/11.18 %, `max|z|` 14.18 % en las tres.
- **Bootstrap pareado (2000, deteccion promediada sobre semillas):** global AE12-`max|z|` **-7.53 pp (IC95 -12.18 a -3.13)**; AE11-`max|z|` **-4.09 pp (-8.05 a -0.32)**; L2 AE12 +1.68 pp (+1.12 a +2.24), AE11 +2.96 pp (+2.24 a +3.69); L1_sub AE12 -16.75 pp (-23.40 a -10.58), AE11 -11.14 pp (-17.07 a -5.21).
- **Criterios:** (a) FA/h <=1.00 en bloque de ataque: **cumple** (0.000/0.093/0.000); (b) superioridad AE +5 pp global con IC95 que excluya 0: **NO cumple** para AE12 ni AE11. `max|z|` gana global y L1_sub; el AE solo supera en L2 con recalls absolutos muy bajos. `attack_val3` quemado; sin reajustes; **Puertas 1 y 2 activas; `final_test` intacto.**
- **Evidencia:** `out/fase1_v2_attack_val3/final_test/*`, `out/fase1_v2_attack_val3_eval/{attack_eval_per_seed.csv,attack_eval_summary.csv,attack_eval_summary.json,attack_paired_delta.csv,attack_paired_delta_seedavg.csv}`, `src/fase1_v2_attack_val3_eval.py`, `tests/test_fase1_v2_attack_val3_eval.py`, Enmienda 19.

### 4.25 Fase 1 - Enmienda 20 y spike TFLM de arquitecturas AE candidatas v3 (2026-12-31)

- **Preregistro (Enmienda 20):** candidatos `dae`, `vae`, `conv1d`, `gru`; entrenamiento solo con `train` benigno v2 (3200 ventanas), early stopping en `val` benigno (256), escalador solo `train`, secuencia `5x12` por subventanas de 10 mensajes; semillas 42/43/44; sin búsqueda de hiperparámetros sobre ataques; `MQTTset` excluido. Controles futuros: `AE12`, `AE11`, `max|z|` y, para secuenciales, AE denso aplanado 60 y `max|z|` sobre 60 celdas.
- **Calibración de τ de candidatos (cuando se entrene):** pool benigno fijo `cal_*+holdout_*+val2_*+val3_*`: near 10624 ventanas, 15.9871 h, 256 clientes; shift 10624 ventanas, 22.9832 h, 256 clientes; cluster bootstrap `B=400`, `alpha=0.95`, objetivo 1 FA/h; umbrales se congelan antes de capturar `val4_near`/`val4_shift`/`attack_val4`.
- **Spike de conversión TFLM (sin entrenar; TensorFlow 2.22.1 / Keras 3.16.0):** `out/fase1_v3_tflm_spike/spike_summary.json`; 512 vectores representativos benignos de `train`. Resultados: `ae12_control` 10552→6192 B, `FULLY_CONNECTED`; `dae` 10556→6192 B, `FULLY_CONNECTED`; `vae` 11520→6904 B, `FULLY_CONNECTED` con 3 salidas int8 `[8,12,8]`; `conv1d` 26844→13128 B, `CONV_2D/FULLY_CONNECTED/RESHAPE` con lote fijo 1 en conversión; **`gru` falla conversión (TensorListReserve/TensorArray) y queda PC-only**. Todos los ops de DAE/VAE/Conv1D están presentes en `micro_ops.h`; `tflm_deployable` solo cubre conversión/ops, no arena ni latencia.
- **Riesgos abiertos:** (1) VAE: orden/semántica de salidas TFLite (`[8,12,8]`) debe fijarse con vector dorado y decidir score ELBO vs reconstrucción antes de firmware; (2) tamaños del spike son estructurales de modelos sin entrenar y no comparables con el AE entrenado (9056 B); (3) Conv1D requiere copiar pesos del modelo dinámico al de lote fijo y verificar paridad; (4) falta construir el control denso 60 y medir arena/latencia en placa.
- **Estado:** solo Enmienda 20 + spike; **no se ha entrenado ni evaluado ningún candidato; no hay afirmación de superioridad; Puertas 1 y 2 activas; `final_test` intacto.** Evidencia: `docs/FASE1_PROTOCOLO.md` (Enmienda 20), `src/fase1_v3_models.py`, `src/fase1_v3_tflm_spike.py`, `tests/test_fase1_v3_tflm_spike.py`, `out/fase1_v3_tflm_spike/*`, `out/fase1_v3_tflm_spike_run.log`; 9 tests del módulo OK; suite completa 121 tests OK.

### 4.26 Fase 1 - entrenamiento v3 y calibracion de tau congelada (Enmienda 21, 2026-12-31)

- **Preregistro (Enmienda 21):** entrenamiento con `src/fase1_v3_train.py` sobre `train` v2 benigno (3200 ventanas; escalador solo train) y `val` (256, solo early stopping), secuencia 5x12 por subventanas de 10 mensajes con paridad agregada 0.0; semillas 42/43/44; Adam 1e-3; `dae` con ruido sigma=0.05, `vae` con loss `MSE + 0.1*KL` y score primario `-ELBO` (z=mu) mas `vae_mse`, `conv1d`/`gru` con MSE 5x12; controles `ae12`, `ae11_nopayload`, `ae_flat60`, `max_abs_z_12`, `max_abs_z_60`. Tau calibrado por perfil sobre `cal_*+holdout_*+val2_*+val3_*` (near 10624 ventanas, 15.9871 h, 256 clientes; shift 10624, 22.9832 h, 256) con `threshold_cluster_bootstrap` B=400, alpha=0.95, tie-aware, objetivo 1 FA/h y sensibilidad 0.1/0.5/2.0.
- **Entrenamiento ejecutado:** `out/fase1_v3_train/models/` 21 modelos `.keras` (7 modelos x 3 semillas); `scalers.json`, `training_summary.csv`, `training_history.csv`, `tau_thresholds_per_seed.csv`, `tau_thresholds_summary.csv`, `tau_primary_1fa_h.csv`, `v3_train_summary.json`. Parametros: `ae12` 2164, `ae11_nopayload` 2099, `dae` 2164, `vae` 2300, `ae_flat60` 5284, `conv1d` 5748, `gru` 11148. `calibration_length_adequate=true` en ambos perfiles (15.99 h y 22.98 h >= 10 h).
- **Capturas nuevas (Enmienda 21, todas `capture_ok=true`, 0 errores, paridad 0.0):** `val4_near` (xn, seed 20261230) 156800/156800 pubs, 6208/6208 subs, 3200 ventanas, 393.0 s, 4.9820 h; `val4_shift` (xs, seed 20261230) 156800/156800, 6208/6208, 3200 ventanas, 637.2 s, 6.8601 h; `attack_val4` (`--final-test`, seed 20270101) 156800/156800, 6208/6208, 3200 ventanas (2368 benignas 3.5663 h + 416 L2 + 416 L1_sub; 64 clientes ftNNN sin solape con train), 391.4 s.
- **Evaluacion ejecutada (`src/fase1_v3_eval.py`, tau congelado sin recalibrar; 1 FA/h):** `val4_near` 4.9820 h, `val4_shift` 6.8601 h, `attack_val4` 3.5663 h benignas; bootstrap pareado por cliente 2000 y multiplicidad Bonferroni (IC99). Resultado por metodo (FA/h val4_near / val4_shift / benigno ataque; recall global; delta global vs `max_abs_z_12`): `ae12` 1.271/0/0.935, 13.54 %; `ae11_nopayload` 0.134/0/2.430, 18.31 %; `max_abs_z_12` 0.401/0/0.841, 37.14 %; `dae` 0.535/0/0.093, 12.70 % (-24.44 pp, IC95 -34.06 a -15.14); `vae_elbo` **0.067/0/0.654, 45.51 %, +8.37 pp (IC95 +4.33 a +12.70; IC99 Bonferroni +3.45 a +14.42)**; `vae_mse` 0.201/0/0.748, 38.38 % (+1.24 pp, IC95 -1.44 a +4.09); `conv1d` 0.134/0/0.280, 20.51 % (-16.63 pp); `gru` 0.602/0/5.142, 30.37 % (-6.77 pp); `ae_flat60` 0.335/0/1.028, 4.21 %; `max_abs_z_60` 0.401/0.097/0.280, 7.93 %.
- **Criterios:** solo `vae_elbo` cumple FA/h <=1.00 en los tres bloques **y** superioridad >=+5 pp global vs `max_abs_z_12` con IC95 e IC99 Bonferroni que excluyen 0, consistente en las 3 semillas (+4.81/+10.70/+9.62 pp). La ganancia se concentra en `L1_sub` (87.82 % vs 72.60 %, +15.22 pp, IC95 +8.81 a +21.80); en `L2` +1.52 pp (IC95 -0.96 a +4.57) no significativa. `vae_mse` empata; `dae`/`conv1d`/`gru` quedan por debajo; `ae12`/`ae11`/`ae_flat60`/`gru` no cumplen FA/h.
- **Lectura y limites:** resultado confirmatorio favorable para `vae_elbo` en el banco controlado nuevo; **no** se generaliza a MQTT real, **no** afirma superioridad de todos los AE y **no** esta desplegado en TinyML (falta INT8 con orden/semantica de salidas, vector dorado, paridad FP32/INT8/TFLM, arena y latencia en ESP32-S3). `val4_*` y `attack_val4` quemados; sin reajuste; `final_test` intacto.
- **Pruebas:** `tests/test_fase1_v3_train.py` y `tests/test_fase1_v3_eval.py` (10 tests OK en conjunto). Evidencia: `docs/FASE1_PROTOCOLO.md` (Enmiendas 21-22), `src/fase1_v3_data.py`, `src/fase1_v3_train.py`, `src/fase1_v3_eval.py`, `out/fase1_v3_train/*`, `out/fase1_v2_capture/val4_{near,shift}/*`, `out/fase1_v3_attack_val4/final_test/*`, `out/fase1_v3_eval/*` (incluye `benign_val4_*_{summary,per_seed}.csv`, `attack_eval_{summary,per_seed}.csv`, `attack_paired_delta*.csv`, `attack_paired_bonferroni.csv`, `v3_eval_summary.json`).

### 4.27 Fase 1 - diagnostico vae_elbo y sonda de scores (Enmienda 23, 2026-12-31)

- **Scripts y evidencia:** `src/fase1_v3_diagnose.py`, `src/fase1_v3_score_probe.py`, `tests/test_fase1_v3_diagnose.py`; salidas `out/fase1_v3_diagnose/*` y `out/fase1_v3_score_probe/*`. `attack_val4` se usa solo como desarrollo (ya quemado confirmatorio).
- **Descomposicion del score:** AUC ELBO vs benigno 0.986 en `L1_sub` y 0.872 en `L2`; MSE 0.986/0.827; KL 0.939/0.776. En L2 los mayores errores de reconstruccion son `distinct_topics` (MSE 2.35), `payload_len_mean` (1.22), `qos_mean` (1.20), `topic_entropy` (0.70). Latentes con KL <0.03 en varias semillas (varias dimensiones inactivas, sin colapso total).
- **Sonda de scores sin reentrenar (1 FA/h en pools benignos fijos):** `vae_elbo` beta 0.1 = 45.51 % global / 3.21 % L2 / 87.82 % L1_sub / 0.654 FA/h ataque; **beta 0.3 = 48.84 % global / 5.29 % L2 / 92.39 % L1_sub / 0.935 FA/h ataque**, `val4_near` 0.067 FA/h y `val4_shift` 0.0; beta 0.4 = 46.15 %; beta >=0.5 cae; `mse` 38.38 %, `kl` 28.93 %; `max_feat`/`top3`/`feat_norm` 29.8-48.96 % global y L2 <=2.72 %.
- **Atajo L2:** todos los bloques benignos `near` tienen `distinct_topics` maximo 3 (0 ventanas >=4); `shift` maximo 5 (64.1-73.4 % >=4). En `attack_val4` (near), las ventanas ataque L2 tienen >=4 topics en 98.80 % y L1_sub en 97.84 %. La regla trivial `distinct_topics >= 4` da 0 FA en 2368 ventanas benignas y recall L2 98.80 % / L1_sub 97.84 %; no seria valida en shift. **L2 tal como se genero sale del soporte benigno near; no se reajustan bloques quemados.**
- **Estado:** `vae_elbo` sigue como mejor candidato en banco controlado; no hay afirmacion nueva; Puertas 1 y 2 activas; `final_test` intacto.

### 4.28 Fase 1 - variantes VAE v3.1 y congelado de candidato (Enmienda 24, 2026-12-31)

- **Entrenamiento:** `src/fase1_v31_train.py`; 5 variantes x 3 semillas = 15 modelos en `out/fase1_v31_train/models/`; mismo train (3200) y val (256) benignos, escalador solo train, tau en pools benignos fijos. Variantes: `vae_b03_l8`, `vae_b05_l8`, `vae_b03_l4`, `vae_b03_l16`, `vae_b01_l16`.
- **Desarrollo en `attack_val4` quemado (media 3 semillas):** `vae_b03_l4` 47.92 % global (L2 4.25 %, L1_sub 91.59 %, 1.028 FA/h >1); `vae_b01_l16` 42.19 % (1.309 FA/h); `vae_b03_l8` 38.06 % (0.841); `vae_b05_l8` 33.61 % (0.467); `vae_b03_l16` 33.21 % (0.467). Ninguna variante reentrenada supera al VAE v3 original con score beta 0.3 (48.84 %, 0.935 FA/h).
- **Candidato congelado:** `vae_elbo_b03` = `out/fase1_v3_train/models/vae_seed{42,43,44}.keras` (beta entrenado 0.1, latente 8) + score `MSE + 0.3*KL` con z=mu; `src/fase1_v31_freeze.py`; `out/fase1_v31_freeze/tau_selected_per_seed.csv` (near 1.8584/2.1257/1.8605; shift 1286.24/688.12/733.00). **No confirmatorio:** elegido con `attack_val4` quemado; requiere captura nueva.

### 4.29 Fase 1 - auditoria externa MQTTEEB-D (Enmienda 25, 2026-12-31)

- **Dataset:** MQTTEEB-D (Mendeley Data `10.17632/jfttfjn6tr.1`, CC BY 4.0), `data/raw/mqtteeb_d/MQTTEEB-D_cleaned_data.csv`: 222,813 filas, 13 columnas; etiquetas malformed 105,528; DoS 41,802; bruteforce 27,377; slowite 20,090; legitimate 17,557; flood 10,213. `tcp_time_delta` iguala al timestamp absoluto (~1.0).
- **Contrato de 12 features:** solo `qos_mean` presente; `inter_arrival_mean_ms`/`inter_arrival_std_ms` derivables de timestamps; faltan 9 (`publish_rate`, `subscribe_rate`, `topic_len_mean`, `topic_depth_mean`, `distinct_topics`, `topic_entropy`, `retain_ratio`, `payload_len_mean`, `payload_len_std`). Sin `client_id`, `topic`, tipo PUBLISH/SUBSCRIBE ni retain fiables; `tcp_len` incluye cabeceras y `mqtt_msg` es un entero.
- **Veredicto:** zero-shot y recalibracion de tau **no validos** con imputacion; se requiere captura externa con tap MQTT y el sobre de 7 campos, o un adaptador nuevo con reentrenamiento/preregistro. Evidencia: `src/fase1_v3_external_audit.py`, `out/fase1_v3_external_audit/mqtteeb_d_audit.json`, `feature_map.csv`. **No es una validacion externa del modelo.**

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
| 2026-12-31 (Fase 1 - Enmienda 33 hibrido CUSUM Mahalanobis + regla ACL) | Preregistro e implementacion: umbral near 206.8743 / shift 190111.7815 calibrado en pools benignos fijos (cluster bootstrap B=400 alpha=0.95); en `attack_val5` CUSUM 0 FA / 32.69 % global / 0 % L2 / 65.38 % L1_sub; regla ACL 0 FA / 50 % global / 0 % L2 / 100 % L1_sub; hibrido OR igual a regla; no confirmatorio; 160 tests OK | `src/fase1_v33_hybrid_cusum.py`, `tests/test_fase1_v33_hybrid_cusum.py`, `out/fase1_v33_hybrid_cusum/*`, `out/fase1_v33_hybrid_cusum_run.log`, `out/fase1_v33_final_tests.log`, `docs/FASE1_PROTOCOLO.md` (Enmienda 33); este commit |
| 2026-12-31 (Fase 1 - Enmienda 32 cribado de modelos y features v2) | Cribado exploratorio: CUSUM Mahalanobis k=1 con umbral max train 62.2232 da 0 FA en `val5_near` (3200) y 58.65 % global / 24.76 % L2 / 92.55 % L1_sub en `attack_val5`; resto de familias ~51-52 % global y L2 ~3.5-4.6 %; features v2 estaticas no mejoran (52.0 % global); novedad de topics da 100 % por `lambda=0` del generador; no confirmatorio; 154 tests OK | `src/fase1_v32_model_screen.py`, `src/fase1_v32_features_v2.py`, `tests/test_fase1_v32_model_screen.py`, `tests/test_fase1_v32_features_v2.py`, `out/fase1_v32_model_screen/*`, `out/fase1_v32_features_v2/*`, `out/fase1_v32_final_tests.log`, `docs/FASE1_PROTOCOLO.md` (Enmienda 32); este commit |
| 2026-12-31 (Fase 1 - Enmiendas 30-31 cierre Puertas 1 y 2) | `final_test` v2: `vae_elbo_b03` 47.40 % global, FA/h 0.979 (semilla 44 1.334); `mahalanobis_12` 51.20 % (delta AE-Mah -3.81 pp, IC95 -7.05 a -0.44); `distinct_topics` 99.04 % y `topic_entropy` 97.12 % con 0 FA/h (reglas simples; L2/L1_sub con `distinct_topics>=4`); Puerta 1 disparada; Puerta 2 positiva no cumple; cierre negativo `sin_superioridad`; 146 tests OK | `src/fase1_v31_doors_eval.py`, `tests/test_fase1_v31_doors_eval.py`, `out/fase1_v31_doors_eval/*`, `out/fase1_v31_doors_eval_run.log`, `docs/FASE1_PROTOCOLO.md` (Enmiendas 30-31); este commit |
| 2026-12-31 (Fase 1 - Enmienda 29 cierre L2 + placa v3.1) | L2 cerrado negativo: `pi3` near 26.56-32.81 %/shift 100 %, techo `alpha/pi3` ~0.46-0.56 % near, 13/14 detecciones L2 con `distinct_topics>=4`, `lambda` benigno 0.000 %, no se preregistra H-L2; placa: tau 1.88351548 en pools Enmienda 20, `val6_near` 3 FA/4.870 h = 0.616 FA/h, `val6_shift` 0/6.223 h = 0 FA/h, paridad placa-host Pearson 0.99999, ventana real `qn000` 1.126710 vs 1.1267100, `infer_us` mediana 461 us (456-1084); 143 tests OK | `src/fase1_v3_l2_audit.py`, `tests/test_fase1_v3_l2_audit.py`, `out/fase1_v3_l2_audit/*`, `src/fase1_v31_board_calib.py`, `out/fase1_v31_board_calib/*`, `out/fase1_v2_capture/val6_{near,shift}/*`, `out/fase1_v31_board_{traffic,replay}.log`, `firmware/main/main.c`, `docs/FASE1_PROTOCOLO.md` (Enmienda 29); este commit |
al6_near 3 FA/4.870 h = 0.616 FA/h, 
al6_shift 0/6.223 h = 0 FA/h, paridad placa-host Pearson 0.99999, ventana real qn000 1.126710 vs 1.1267100, infer_us mediana 461 us (456-1084); 143 tests OK | src/fase1_v3_l2_audit.py, 	ests/test_fase1_v3_l2_audit.py, out/fase1_v3_l2_audit/*, src/fase1_v31_board_calib.py, out/fase1_v31_board_calib/*, out/fase1_v2_capture/val6_{near,shift}/*, out/fase1_v31_board_{traffic,replay}.log, 
irmware/main/main.c, docs/FASE1_PROTOCOLO.md (Enmienda 29); este commit |
| 2026-12-31 (Fase 1 - v3.1 confirmatorio val5 + INT8) | Enmiendas 26-28: capturas nuevas `val5_near`/`val5_shift` (gn/gs, seed 20261230) y `attack_val5` (ga, seed 20270102, L2 con 3 topics); 156800/156800 pubs, 6208/6208 subs, 3200 ventanas, 0 errores, paridad 0.0; a 1 FA/h `vae_elbo_b03` FA/h 0.402/0/0.088, recall global 47.60 % vs `max_abs_z_12` 33.77 % (**+13.82 pp IC95 +7.57 a +20.35**, consistente 3 semillas), L2 1.12 % sin mejora (-1.04 pp), L1_sub 94.07 %; INT8 `models/VAE_v3_int8.tflite` 9944 B, 3 salidas con orden verificado, score FP32 1.1661 vs INT8 1.1691; **flasheado en ESP32-S3 COM3**: TFLM VAE arena 2484/8192 B, salidas mu=0 recon=1 logvar=2, golden placa 1.16913939 vs host 1.16913938; falta `infer_us` con trafico y tau calibrada en placa | `src/fase1_v31_eval.py`, `src/fase1_v31_int8.py`, `src/fase1_v2_capture.py` (`--l2-topics`), `src/fase1_real_capture.py` (prefijos val5), `out/fase1_v2_capture/val5_*/*`, `out/fase1_v3_attack_val5/final_test/*`, `out/fase1_v31_eval/*`, `out/fase1_v31_int8/*`, Enmiendas 26-28; este commit |
| 2026-12-31 (Fase 1 - v3.1 diagnóstico + candidato + auditoría externa) | Enmiendas 23-25: diagnóstico `vae_elbo` y sonda de scores (`MSE+0.3KL` 48.84 % global, 0.935 FA/h en `attack_val4` quemado); atajo L2 `distinct_topics>=4` (0 FA, 98.8 % L2 en near; shift benigno hasta 5 topics); 5 variantes x 3 semillas v3.1 no superan al VAE v3 original; candidato congelado `vae_elbo_b03`; auditoría MQTTEEB-D (222,813 filas, 9/12 features faltantes, zero-shot/tau no válidos); sin validación externa | `src/fase1_v3_diagnose.py`, `src/fase1_v3_score_probe.py`, `src/fase1_v31_train.py`, `src/fase1_v31_freeze.py`, `src/fase1_v3_external_audit.py`, `tests/test_fase1_v3_diagnose.py`, `tests/test_fase1_v31_dev.py`, `out/fase1_v3_diagnose/*`, `out/fase1_v3_score_probe/*`, `out/fase1_v31_train/*`, `out/fase1_v31_freeze/*`, `out/fase1_v3_external_audit/*`, Enmiendas 23-25; este commit |
| 2026-12-31 (Fase 1 - v3 entrenamiento + val4/attack_val4) | Enmiendas 21-22: entrenamiento v3 (21 modelos), tau congelado en pools benignos (15.99/22.98 h), capturas nuevas val4_near/val4_shift/attack_val4 (156800/156800 pubs, 6208/6208 subs cada una, paridad 0.0) y evaluacion 1 FA/h; solo `vae_elbo` cumple FA/h y superioridad global +8.37 pp vs `max_abs_z_12` (IC95 +4.33 a +12.70; IC99 Bonferroni +3.45 a +14.42; L1_sub +15.22 pp, L2 +1.52 pp no significativo); pendiente INT8/paridad/arena/latencia del VAE | `src/fase1_v3_{data,train,eval}.py`, `tests/test_fase1_v3_{train,eval}.py`, `out/fase1_v3_train/*`, `out/fase1_v3_eval/*`, `out/fase1_v2_capture/val4_{near,shift}/*`, `out/fase1_v3_attack_val4/final_test/*`, Enmiendas 21-22; este commit |
| 2026-12-31 (Fase 1 - Enmienda 20 + spike TFLM v3) | Preregistradas 4 arquitecturas AE candidatas (`dae`, `vae`, `conv1d`, `gru`) con datos v2 benignos, calibración τ en pool benigno fijo y criterios de superioridad; spike de conversión TFLM sin entrenar: DAE 6192 B `FULLY_CONNECTED`, VAE 6904 B `FULLY_CONNECTED` (3 salidas), Conv1D 13128 B `CONV_2D/FULLY_CONNECTED/RESHAPE` (lote fijo 1), GRU falla conversión y queda PC-only; sin entrenamiento ni evaluación; Puertas 1/2 activas | `docs/FASE1_PROTOCOLO.md` Enmienda 20, `src/fase1_v3_models.py`, `src/fase1_v3_tflm_spike.py`, `tests/test_fase1_v3_tflm_spike.py`, `out/fase1_v3_tflm_spike/*`; 9 tests del módulo OK; suite completa 121 tests OK; este commit |
| 2026-12-31 (Fase 1 - Enmienda 19 attack_val3) | Captura `attack_val3` semilla 20261231 (64x2450; 156800/156800 pubs, 6208/6208 subs, 3200 ventanas, 832 ataque L2/L1_sub, 3.6006 h benignas, recovery 1.0, 0 errores, paridad 0.0) y evaluacion con tau congelado de Enmienda 18: FA/h 0.000/0.093/0.000 (AE12/AE11/max\|z\|); recall global 6.65/10.10/14.18 %, L2 1.92/3.21/0.24 %, L1_sub 11.38/16.99/28.13 %; bootstrap global AE12-max\|z\| -7.53 pp (-12.18 a -3.13), AE11-max\|z\| -4.09 pp (-8.05 a -0.32). Control FA/h cumple, superioridad AE **no cumple**; `attack_val3` quemado; Puertas 1 y 2 activas | `src/fase1_v2_attack_val3_eval.py`, `tests/test_fase1_v2_attack_val3_eval.py`, `out/fase1_v2_attack_val3/final_test/*`, `out/fase1_v2_attack_val3_eval/*`, Enmienda 19; este commit |
| 2026-12-31 (Fase 1 - Enmienda 18 val3) | Calibracion agregada `cal_*+val2_*` (128 clientes, 4224 ventanas; 6.3743/9.3367 h; cluster bootstrap B=400, alpha=0.95) congelada y validada en `val3_near`/`val3_shift` nuevos (64x2450; 156800/156800 pubs, 6208/6208 subs, 3200 ventanas, 4.7590/6.9885 h, recovery 1.0, 0 errores, paridad 0.0): 0 FA en 3 semillas para AE12/AE11/max\|z\| (0.000 FA/h; cotas Poisson 95 % 0.630/0.429 FA/h); criterio <=1.00 FA/h **cumple**; `calibration_length_adequate=false` (6.37/9.34 h <10 h); `val3_*` quemado; sin reajuste | `src/fase1_tau_protocol.py` (`--pool-val2-calibration`), `src/fase1_real_capture.py` (prefijos val3), `tests/test_fase1_tau_protocol.py`, `out/fase1_v2_capture/val3_{near,shift}/*`, `out/fase1_tau_protocol_val3_{near,shift}/*`, Enmienda 18; este commit |
| 2026-12-30 (Fase 1 - holdout externo tau) | Captura holdout_near/holdout_shift v2 (64x2450 cada uno; 156800 pubs + 6208 subs por bloque; 3200 ventanas; 4.854/6.658 h; recovery 1.0; paridad 0.0). Validacion 1 FA/h con cal_mix: AE12 1.48 FA/h, AE11 1.74, max|z| 5.73 en holdout_mix (shift 2.55/3.00/9.91); cal_near se rompe en shift (~459-476 FA/h). No cumple 1 FA/h; holdout quemado; sin recall | `src/fase1_real_capture.py` (prefijos holdout), `out/fase1_v2_capture/holdout_*`, `out/fase1_tau_protocol_external_{near,shift,mix}/*`, Enmienda 16; tests OK; este commit |
| 2026-12-31 (Fase 1 - Enmienda 17 val2) | Calibracion robusta por cliente (cluster bootstrap, B=400, alpha=0.95) congelada y validada en capturas nuevas `val2_near`/`val2_shift` (156800/156800 pubs, 6208/6208 subs, 3200 ventanas, 4.8309/7.3190 h, recovery 1.0, paridad 0.0). A 1 FA/h: `val2_near` AE12 6.486 FA/h (7/67/20 FA), AE11 4.002 (11/43/4), max\|z\| 0.207 (1/1/1); `val2_shift` AE12 0.638 (5/4/5), AE11 0.683 (5/5/5), max\|z\| 0.683 (5/5/5). **Criterio <=1 FA/h en ambos bloques emparejados NO se cumple para AE12/AE11**; max\|z\| si cumple en val2 (1 FA en near, sin recall). `val2_*` quemado; sin reajuste; Puertas 1 y 2 activas | `src/fase1_tau_protocol.py`, `tests/test_fase1_tau_protocol.py`, `out/fase1_v2_capture/val2_{near,shift}/*`, `out/fase1_tau_protocol_val2_{near,shift}/*`, Enmienda 17; este commit |
| 2026-12-30 (Fase 1 - tau por FA/h) | Protocolo de tau local por presupuesto de FA/h sobre cal_near/cal_shift/cal_mix (1.543/2.018/3.561 h; 3 semillas; sin final_test). A 1 FA/h, tau cal_near 0.134/0.105/3.155 y en shift cross-profile 499.2/488.2/507.5 FA/h; tau cal_shift 105.07/179.41/68.38 con 0.99 FA/h in-sample y 0 en near; tau cal_mix 102.65/178.69/68.32 con 0 FA/h en near y 1.49 en shift. Limite: <10 h de calibracion por sitio; --external-csv preparado | `src/fase1_tau_protocol.py`, `tests/test_fase1_tau_protocol.py`, `out/fase1_tau_protocol/*`, Enmienda 15; tests OK; este commit |
| 2026-12-30 (Fase 1 - placebo v2) | Placebo de etiquetas sobre 32 clientes benignos del `final_test` (1600 ventanas; excluye ventanas benignas de clientes que luego se comprometen); 200 sorteos/modelo/semilla, 3 semillas. AUC placebo medio AE12 0.5064, AE11 0.4943, max\|z\| 0.5015; los tres en 0.45-0.55. No hay fuga de etiqueta; E2 en su parte de validez queda cubierta, sin superioridad del AE y con el coste de recall de `cal_mix_p99` como limitacion | `src/fase1_v2_placebo.py`, `tests/test_fase1_v2_placebo.py`, `out/fase1_v2_placebo/*`, Enmienda 14; 103 tests OK; este commit |
| 2026-12-30 (Fase 1 - v2 final) | Auditoria atajo subscribe (AE11 sin subscribe 70.07 % vs max|z| 75.11 %); banco v2 con suscripciones benignas; final_test semilla 20261230 (156800/156800 pubs, 6208/6208 subs, 3200 ventanas, 832 ataque L2/L1_sub); a <=1 FA/h AE12/AE11/fusion/max|z| recall global 20.51/24.52/25.40/38.58 %, L2 5.61/5.29/5.21/1.92 %, L1_sub 35.42/43.75/45.59/75.24 %; fusion no mejora; puertas 1 y 2 activas | `src/fase1_v2_capture.py`, `src/fase1_v2_final_eval.py`, `src/fase1_dev_shortcut_audit.py`, `src/fase1_dev_fusion_cusum.py`, `out/fase1_v2_capture/*`, `out/fase1_v2_final_test/final_test/*`, `out/fase1_v2_final_eval/*`, Enmiendas 12-13; 100 tests OK; este commit |
| 2026-12-30 (Fase 1 - ataques reales) | attack_test 122 clientes concurrentes: 49150/49150 pubs, 800/800 subs, 700 ventanas ataque; AE11 recall@FPR1 77.90 % vs max|z| 73.57 % (+4.33 pp <5, Puerta 2); cal_mix_p99 colapsa recall a <=0.76 % | `src/fase1_real_attacks.py`, `src/fase1_real_attack_eval.py`, tests, `out/fase1_real_attacks/attack_test/*`, `out/fase1_real_attack_eval/*`, Enmiendas 10-11; 87 tests OK; este commit |
| 2026-12-30 (Fase 1 - eval real benigna) | AE12/AE11/|z| solo con train real benigno; val_p99 FPR shift 99.54/90.26/100 %; cal_mix_p99 FPR <=0.06 % test/ood_near/ood_shift; sin ataques reales no hay recall/AUC | `src/fase1_real_eval.py`, `tests/test_fase1_real_eval.py`, `out/fase1_real_eval/*`, `models/fase1_real/*`, Enmienda 9; 80 tests OK; este commit |
| 2026-12-30 (Fase 1 - cal real) | cal_near y cal_shift 64×800: 51200/51200 cada uno, recovery 1.0, paridad 0.0, 1024 ventanas no solapadas por bloque; dataset real completo | `out/fase1_real_capture/{cal_near,cal_shift}/*`, `docs/FASE1_PROTOCOLO.md` (Enmienda 8); 76 tests OK; este commit |
| 2026-12-30 (Fase 1 - OOD real) | ood_near y ood_shift 64×2450: 156800/156800 cada uno, recovery 1.0, paridad 0.0, 3136 ventanas no solapadas cada bloque; shift reproduce deriva fuerte | `out/fase1_real_capture/{ood_near,ood_shift}/*`, `docs/FASE1_PROTOCOLO.md` (Enmienda 7); 76 tests OK; este commit |
| 2026-12-30 (Fase 1 - test real) | Test real 64×2450: 156800/156800, 3136 ventanas no solapadas, recovery 1.0, paridad 0.0 | `out/fase1_real_capture/test/*`, `docs/FASE1_PROTOCOLO.md` (Enmienda 6); 76 tests OK; este commit |
| 2026-12-30 (Fase 1 - captura real) | Train real 64×2450: 156800/156800, 3136 ventanas no solapadas, recovery 1.0, paridad 0.0; val 16×800: 256 ventanas, recovery 1.0 | `src/fase1_real_capture.py`, `tests/test_fase1_real_capture.py`, `out/fase1_real_capture/{train,val}/*`, `docs/FASE1_PROTOCOLO.md` (Enmienda 5); 76 tests OK; este commit |
| 2026-12-30 (Fase 1 - OOD real) | Bloque piloto OOD real en 1884: 9600/9600 publishes, recovery 1.0, paridad 0.0; 96 ventanas no solapadas por grupo (insuficiente para gate); deriva real reproducida | `src/fase1_real_ood.py`, `tests/test_fase1_real_ood.py`, `out/fase1_real_ood/*`, `docs/FASE1_PROTOCOLO.md` (Enmienda 4); 74 tests OK; este commit |
| 2026-12-30 (Fase 1 - E2 cal) | Calibración con bloque OOD separado: cal_mix FPR deriva 7.68 %/3.02 %; cal_shift 6.05 % (AE12)/1.72 % medio (AE11, semillas 1.12–2.78 %); gate E2 real sigue pendiente | `src/fase1_e2_cal.py`, `tests/test_fase1_e2_cal.py`, `out/fase1_e2_cal/*`, `docs/FASE1_PROTOCOLO.md` (Enmienda 3); 71 tests OK; este commit |
| 2026-12-30 (Fase 1 - E2 dev) | Simulador de episodios + E2 de desarrollo: placebo AUC 0.5034 (AE12)/0.4949 (AE11); OOD cercano FPR 1.32 %/1.17 %; OOD deriva FPR 99.05 %/72.66 %; sanity flood/compromised 1.0, mimic_l1 parcial | `src/fase1_episodes.py`, `src/fase1_e2.py`, `tests/test_fase1_episodes.py`, `tests/test_fase1_e2.py`, `out/fase1_e2/*`, `docs/FASE1_PROTOCOLO.md` (Enmienda 2); 69 tests OK; este commit |
| 2026-12-30 (Fase 1 - E1 piloto) | Tap TCP pasivo MQTT + broker Mosquitto dedicado 1884; piloto mixto benigno/flooding con suscripción no autorizada y auth fallida: 557/557 eventos recuperados, paridad de features 0.0, 509 ventanas; auth_fail visible en log, SUBSCRIBE denegado devuelve SUBACK concedido y no se registra en log (hallazgo ACL silenciosa) | `src/fase1_tap.py`, `src/fase1_pilot.py`, `tests/test_fase1_tap.py`, `tests/test_fase1_pilot.py`, `out/fase1_pilot/*`, `docs/FASE1_PROTOCOLO.md` (Enmienda 1); 60 tests OK; este commit |
| 2026-12-30 (Fase 1) | Consenso metodológico con revisión externa (Claude/ChatGPT): AE-MQTT sigue como modelo central, benchmark como instrumento; protocolo preregistrado v1 y E0 ejecutado (todas las familias mueven ≥1 feature; anomalía de sesión/auth fuera del AE → ACL/reglas). Siguiente: piloto E1-E2 en broker dedicado 1884 | `docs/FASE1_PROTOCOLO.md`, `src/e0_matrix.py`, `tests/test_e0_matrix.py`, `out/fase1_e0_attack_feature_matrix.csv`, `out/fase1_e0_summary.json`, `out/fase1_e0_planned_coverage.csv`; 49 tests OK; este commit |
| 2026-12-30 18:55 | Calibrado el umbral p95 del firmware con scores TFLM reales en placa: modo `APP_TFLM_CALIB` por UART0 en build separado, 8 749 ventanas benignas de validación + 4 677 de test enviadas; p95 TFLM placa `0.00382812615` (antes TFLite `0.0045425161`); test p95 bal_acc 0.9734 / FPR 0.05318 / recall 1.0, p99 bal_acc 0.9956 / FPR 0.00872 / recall 1.0; build normal recompilado sin modo calibración y verificado en COM3 (`thr=0.003828`) | `src/calibrate_tflm.py`, `tests/test_calibrate_tflm.py`, `firmware/main/main.c`, `firmware/main/CMakeLists.txt`, `out/tflm_calibration.json`, `out/tflm_calibration_scores_val.csv`, `out/tflm_calibration_scores_test.csv`, `out/tflm_metrics.csv`; 43 tests OK; este commit |
| 2026-12-30 18:45 | Corregido bug `payload_len` (antes `mqtt.len` incluía topic/header; ahora payload de aplicación), regenerados 62 451 ventanas, baseline, Fase 0, INT8, TFLM en placa y `out/validity_*`/`out/shortcut_*`. **Puerta 1 se mantiene**: regla de dos caras `|z|` con `payload_len_mean` p99 iguala/supera al AE (0.9946/0.9956 vs 0.9951/0.9952) y captura identificable (macro-F1 0.9895 vs día benigno 0.125); ninguna regla de una cara iguala tras el arreglo. M4 regenerado: golden TFLM 0.00346292 vs TFLite 0.00453693 (1 LSB), `infer_us` 391–405 (mediana ~394 µs) | `src/prepare_mqttset.py`, `tests/test_prepare_mqttset.py`, `src/validity_audit.py`, `src/shortcut_audit.py`, `out/payloadlen_fix_audit.json`, `out/baseline_metrics.csv`, `out/validity_*`, `out/shortcut_*`, `out/int8_metrics.csv`, `out/int8_compare.json`, `firmware/main/inference.cc`, `firmware/main/main.c`; 40 tests OK; este commit |
| 2026-12-30 17:11 | Fase 0 completada: auditoría de validez (threshold-free, igual FPR, saturación, por familia) y de atajos (ablación por grupos, regla simple, fuga clase-captura, stride, split aleatorio). **Puerta 1 disparada** (cifras sustituidas por la fila 18:45 tras corregir `payload_len`): `payload_len_mean` con umbral simple iguala al AE (bal. acc 0.9739/0.9747 vs 0.9752/0.9753); captura identificable macro-F1 0.9893 vs día benigno 0.1247. Siguiente: Fase 1 benchmark difícil | `src/validity_audit.py`, `src/shortcut_audit.py`, `tests/test_validity_audit.py`, `tests/test_shortcut_audit.py`, `out/validity_*`, `out/shortcut_*`, `src/README.md`; 31 tests OK; commit `95bac05` |
| 2026-12-30 16:29 | M4 completado: AE-MQTT INT8 (9 056 B), TFLM en ESP32-S3, golden en placa `0.00026063`, arena 2 108/8 192 B, inferencia 394 µs; simulación FL no-IID K_FL=5/3 con FedAvg/FedProx/local-only (3 semillas) (golden previo, sustituido en fila 18:45) | `src/quantize.py`, `src/export_tflm.py`, `firmware/main/inference.cc`, `firmware/main/model_data.c`, `out/int8_*.csv/json`, `out/fl_*.csv/json`; build+flash+monitor OK; commit `c853f8e` |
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

---

## 8. Bloqueos / riesgos (2026-12-30)

- **Artefacto de captura en MQTTset (riesgo confirmado, Puerta 1):** las métricas del Bloque A no se sostienen como evidencia de superioridad del AE. Con `payload_len` corregido, la regla de dos caras `|z|` con `payload_len_mean` p99 iguala/supera al AE (bal. acc 0.9946 temporal / 0.9956 agrupado vs 0.9951/0.9952); cada familia atacante es una captura con distinta hora, cliente y huella de 12 features; el RF identifica la captura con macro-F1 0.9895. El AE satura: ataque mínimo ≥ 4.8e3× el umbral p99 (mediana ≥ 3.2e8×) y 100 % de ataques por encima del máximo benigno de test.
- **Sesgo de prevalencia y familias:** el split temporal deja solo malformed/bruteforce en test; el agrupado solo malaria/malformed. Cualquier afirmación por familia está limitada a 2 familias por split.
- **Autocorrelación benigna:** razón de muestras efectivas ~0.71 (lag-1 0.167); los 61 274 ventanas benignas no son independientes.
- **Hardware:** solo 1 ESP32-S3 (COM3); sin segunda placa ni INA219/Arduino UNO → Fases 4/5 (FL real, energía) quedan como simulación/estimación (Puerta 4 activa).
- **Docker:** daemon detenido; la FL se simuló con procesos Python locales y así debe declararse.
- **Riesgos Fase 1:** (1) anomalía de sesión/auth y suscripciones no observables por las 12 features → fuera del AE, se cubren con ACL/reglas; (2) el testbed controlado puede sesgarse por el generador → benigno/ataque concurrentes, atacante con misma librería/IDs, mimetismo fijado a priori y placebo; (3) aún no se ejecuta el piloto E1-E2 ni existe captura del testbed. (4) Mosquitto devuelve SUBACK concedido en suscripciones denegadas por ACL y no lo registra con `log_type all`: la denegación silenciosa no es observable por el AE; solo el intento en el cable (`subscribe_rate`).
