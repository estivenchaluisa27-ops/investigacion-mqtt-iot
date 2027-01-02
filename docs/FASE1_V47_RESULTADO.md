# Enmienda 47 — Resultado del estudio FL (PRELIMINAR)

**Estado: PRELIMINAR** (datos ya vistos; diseno derivado de `conf42_ben_a/b/c`; no confirmatorio). AE solo, sin regla de topicos.

## Verificaciones de conteo

- semillas: 10
- semillas_lista: [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]
- particiones: ['iid_rr_K5', 'noniid_K3', 'noniid_K5']
- metodos: ['fedavg', 'fedavg_local_scaler', 'local']
- nan_valor: 0
- filas_por_semilla_particion_metodo_metric: {'min': 90, 'max': 128}
- ataque_clientes: 90
- benigno_clientes: 128
- tau_k_filas: 310

## Particion iid_rr_K5

### Metodos (medias sobre semillas)

| Metodo | Cobertura primaria (80 clientes) media ± sd | FA/h agrupada (`conf42_ben_b`) media ± sd |
|---|---|---|
| fedavg | 36.96 % ± 6.41 % | 1.041 ± 0.073 |
| local | 36.06 % ± 2.39 % | 1.099 ± 0.078 |

### Primario: Delta = FedAvg - local (iid_rr_K5)

- Veredicto: **equivalentes**
- Delta cobertura primaria: **+0.90 pp** (IC95 -1.13 a +3.21; 80 clientes, 8 celdas, B=10000, semilla 20270101)
- Delta FA/h (ponderado por horas): **-0.058 FA/h** (IC95 -0.157 a +0.018; 128 clientes benignos, 79.26 h)
- Delta FA/h sin ponderar: -0.057 FA/h

Delta por semilla:

| Semilla | Delta cob (pp) | Delta FA/h |
|---|---|---|
| 42 | -8.44 | -0.013 |
| 43 | +2.19 | -0.139 |
| 44 | +0.68 | -0.101 |
| 45 | +6.98 | -0.000 |
| 46 | +1.39 | -0.076 |
| 47 | +2.81 | +0.050 |
| 48 | +3.41 | -0.114 |
| 49 | +2.08 | +0.139 |
| 50 | +3.12 | -0.214 |
| 51 | -5.24 | -0.114 |

Delta por celda (familia|variante):

| Celda | n | Delta cob (pp) |
|---|---|---|
| compromised|L0 | 10 | +0.07 |
| compromised|L1 | 10 | -2.11 |
| flood|L0 | 10 | +1.53 |
| flood|L1 | 10 | +6.12 |
| flood|L2 | 10 | +0.90 |
| subscribe|L0 | 10 | +0.67 |
| subscribe|L1 | 10 | +0.00 |
| subscribe|L2 | 10 | +0.00 |

Control nulo `compromised|L2` (fuera de cobertura primaria; Delta cob):

- compromised|L2: n=10, Delta = +0.00 pp

### tau_k (0.8 FA/h tie-aware en C_k) y p95 descriptivo

| Metodo | Semilla | Nodo | tau 0.8 FA/h | p95 | Alarmas soportadas |
|---|---|---|---|---|---|
| local | 42 | 0 | 1.41358 | 0.317475 | 12 |
| local | 42 | 1 | 1.96201 | 0.370679 | 13 |
| local | 42 | 2 | 1.39322 | 0.420635 | 12 |
| local | 42 | 3 | 1.25352 | 0.335593 | 12 |
| local | 42 | 4 | 1.77966 | 0.429435 | 11 |
| local | 43 | 0 | 1.15113 | 0.315942 | 12 |
| local | 43 | 1 | 1.69637 | 0.267129 | 13 |
| local | 43 | 2 | 1.60967 | 0.325972 | 12 |
| local | 43 | 3 | 1.48926 | 0.641635 | 12 |
| local | 43 | 4 | 1.40603 | 0.499694 | 11 |
| local | 44 | 0 | 1.18864 | 0.331906 | 12 |
| local | 44 | 1 | 2.10689 | 0.4251 | 13 |
| local | 44 | 2 | 1.56064 | 0.411223 | 12 |
| local | 44 | 3 | 0.943802 | 0.464099 | 12 |
| local | 44 | 4 | 1.7222 | 0.523656 | 11 |
| local | 45 | 0 | 1.27816 | 0.245533 | 12 |
| local | 45 | 1 | 1.7435 | 0.34319 | 13 |
| local | 45 | 2 | 2.89646 | 0.525446 | 12 |
| local | 45 | 3 | 1.29803 | 0.50339 | 12 |
| local | 45 | 4 | 2.31209 | 0.435811 | 11 |
| local | 46 | 0 | 1.1815 | 0.456976 | 12 |
| local | 46 | 1 | 1.95304 | 0.480194 | 13 |
| local | 46 | 2 | 1.23735 | 0.526804 | 12 |
| local | 46 | 3 | 1.58487 | 0.703581 | 12 |
| local | 46 | 4 | 1.56474 | 0.512015 | 11 |
| local | 47 | 0 | 1.09448 | 0.361951 | 12 |
| local | 47 | 1 | 1.60315 | 0.285544 | 13 |
| local | 47 | 2 | 0.983369 | 0.344746 | 12 |
| local | 47 | 3 | 1.52057 | 0.507847 | 12 |
| local | 47 | 4 | 1.37952 | 0.359923 | 11 |
| local | 48 | 0 | 1.33949 | 0.248558 | 12 |
| local | 48 | 1 | 1.86667 | 0.292981 | 13 |
| local | 48 | 2 | 1.7029 | 0.230271 | 12 |
| local | 48 | 3 | 1.09887 | 0.421172 | 12 |
| local | 48 | 4 | 1.51102 | 0.364063 | 11 |
| local | 49 | 0 | 1.32409 | 0.378624 | 12 |
| local | 49 | 1 | 1.85087 | 0.355739 | 13 |
| local | 49 | 2 | 1.38455 | 0.440015 | 12 |
| local | 49 | 3 | 1.15972 | 0.463945 | 12 |
| local | 49 | 4 | 1.6858 | 0.418586 | 11 |
| local | 50 | 0 | 1.36963 | 0.321267 | 12 |
| local | 50 | 1 | 2.67126 | 0.314635 | 13 |
| local | 50 | 2 | 3.96308 | 0.403596 | 12 |
| local | 50 | 3 | 1.57626 | 0.73728 | 12 |
| local | 50 | 4 | 1.7001 | 0.44234 | 11 |
| local | 51 | 0 | 1.4546 | 0.348303 | 12 |
| local | 51 | 1 | 2.27136 | 0.272803 | 13 |
| local | 51 | 2 | 1.67879 | 0.36437 | 12 |
| local | 51 | 3 | 1.34049 | 0.450599 | 12 |
| local | 51 | 4 | 2.14498 | 0.462723 | 11 |

FedAvg (resumen por nodo, media ± sd de tau sobre semillas):

| Nodo | tau 0.8 FA/h media ± sd | p95 medio | Alarmas soportadas |
|---|---|---|---|
| 0 | 1.42763 ± 0.322 | 0.376467 | 12 |
| 1 | 1.58017 ± 0.389 | 0.329382 | 13 |
| 2 | 1.58742 ± 0.479 | 0.395397 | 12 |
| 3 | 1.17271 ± 0.246 | 0.398299 | 12 |
| 4 | 1.65859 ± 0.435 | 0.361557 | 11 |

## Particion noniid_K3

### Metodos (medias sobre semillas)

| Metodo | Cobertura primaria (80 clientes) media ± sd | FA/h agrupada (`conf42_ben_b`) media ± sd |
|---|---|---|
| fedavg | 38.57 % ± 3.49 % | 1.040 ± 0.074 |
| local | 54.28 % ± 3.80 % | 0.939 ± 0.104 |

### Primario: Delta = FedAvg - local (noniid_K3)

- Veredicto: **local_relevante**
- Delta cobertura primaria: **-15.71 pp** (IC95 -19.51 a -12.23; 80 clientes, 8 celdas, B=10000, semilla 20270101)
- Delta FA/h (ponderado por horas): **+0.101 FA/h** (IC95 -0.020 a +0.219; 128 clientes benignos, 79.26 h)
- Delta FA/h sin ponderar: +0.074 FA/h

Delta por semilla:

| Semilla | Delta cob (pp) | Delta FA/h |
|---|---|---|
| 42 | -20.91 | +0.177 |
| 43 | -19.16 | +0.151 |
| 44 | -26.43 | +0.278 |
| 45 | -20.16 | +0.063 |
| 46 | -12.51 | +0.139 |
| 47 | -12.25 | +0.214 |
| 48 | -16.07 | -0.139 |
| 49 | -13.45 | +0.101 |
| 50 | -7.54 | +0.038 |
| 51 | -8.61 | -0.013 |

Delta por celda (familia|variante):

| Celda | n | Delta cob (pp) |
|---|---|---|
| compromised|L0 | 10 | -12.03 |
| compromised|L1 | 10 | +0.00 |
| flood|L0 | 10 | -4.71 |
| flood|L1 | 10 | -25.64 |
| flood|L2 | 10 | -5.89 |
| subscribe|L0 | 10 | -20.56 |
| subscribe|L1 | 10 | -38.97 |
| subscribe|L2 | 10 | -17.88 |

Control nulo `compromised|L2` (fuera de cobertura primaria; Delta cob):

- compromised|L2: n=10, Delta = +0.00 pp

### tau_k (0.8 FA/h tie-aware en C_k) y p95 descriptivo

| Metodo | Semilla | Nodo | tau 0.8 FA/h | p95 | Alarmas soportadas |
|---|---|---|---|---|---|
| local | 42 | 0 | 1.00346 | 0.133396 | 24 |
| local | 42 | 1 | 0.839996 | 0.196245 | 25 |
| local | 42 | 2 | 1.14817 | 0.282139 | 10 |
| local | 43 | 0 | 0.649814 | 0.105685 | 24 |
| local | 43 | 1 | 0.953971 | 0.0965629 | 25 |
| local | 43 | 2 | 0.834073 | 0.329049 | 10 |
| local | 44 | 0 | 0.579249 | 0.0568804 | 24 |
| local | 44 | 1 | 0.490564 | 0.0768465 | 25 |
| local | 44 | 2 | 0.586665 | 0.141543 | 10 |
| local | 45 | 0 | 1.088 | 0.121304 | 24 |
| local | 45 | 1 | 0.619529 | 0.0553299 | 25 |
| local | 45 | 2 | 1.02465 | 0.182795 | 10 |
| local | 46 | 0 | 0.987007 | 0.118732 | 24 |
| local | 46 | 1 | 0.652932 | 0.088754 | 25 |
| local | 46 | 2 | 1.11812 | 0.265941 | 10 |
| local | 47 | 0 | 1.26255 | 0.124985 | 24 |
| local | 47 | 1 | 0.654864 | 0.109895 | 25 |
| local | 47 | 2 | 1.47141 | 0.275599 | 10 |
| local | 48 | 0 | 1.23339 | 0.162086 | 24 |
| local | 48 | 1 | 1.0308 | 0.189535 | 25 |
| local | 48 | 2 | 1.12072 | 0.23239 | 10 |
| local | 49 | 0 | 1.00614 | 0.0968887 | 24 |
| local | 49 | 1 | 0.789196 | 0.117002 | 25 |
| local | 49 | 2 | 1.29035 | 0.403447 | 10 |
| local | 50 | 0 | 1.80364 | 0.129925 | 24 |
| local | 50 | 1 | 0.843931 | 0.102908 | 25 |
| local | 50 | 2 | 0.996529 | 0.235079 | 10 |
| local | 51 | 0 | 0.991622 | 0.0759726 | 24 |
| local | 51 | 1 | 0.732302 | 0.0610638 | 25 |
| local | 51 | 2 | 2.32682 | 0.327292 | 10 |

FedAvg (resumen por nodo, media ± sd de tau sobre semillas):

| Nodo | tau 0.8 FA/h media ± sd | p95 medio | Alarmas soportadas |
|---|---|---|---|
| 0 | 1.43687 ± 0.426 | 0.353755 | 24 |
| 1 | 2.86632 ± 1.32 | 0.352256 | 25 |
| 2 | 2.04532 ± 0.861 | 0.549464 | 10 |

## Particion noniid_K5

### Metodos (medias sobre semillas)

| Metodo | Cobertura primaria (80 clientes) media ± sd | FA/h agrupada (`conf42_ben_b`) media ± sd |
|---|---|---|
| fedavg | 38.17 % ± 4.46 % | 1.141 ± 0.100 |
| fedavg_local_scaler | 44.78 % ± 2.49 % | 1.028 ± 0.064 |
| local | 48.22 % ± 1.82 % | 0.966 ± 0.062 |

### Primario: Delta = FedAvg - local (noniid_K5)

- Veredicto: **local_relevante**
- Delta cobertura primaria: **-10.04 pp** (IC95 -13.73 a -6.51; 80 clientes, 8 celdas, B=10000, semilla 20270101)
- Delta FA/h (ponderado por horas): **+0.174 FA/h** (IC95 +0.047 a +0.295; 128 clientes benignos, 79.26 h)
- Delta FA/h sin ponderar: +0.156 FA/h

Delta por semilla:

| Semilla | Delta cob (pp) | Delta FA/h |
|---|---|---|
| 42 | -17.67 | +0.139 |
| 43 | -3.50 | +0.214 |
| 44 | -15.09 | +0.278 |
| 45 | -12.47 | +0.126 |
| 46 | -3.81 | +0.252 |
| 47 | -8.70 | +0.088 |
| 48 | -10.76 | +0.404 |
| 49 | -13.84 | +0.013 |
| 50 | -8.18 | +0.177 |
| 51 | -6.41 | +0.050 |

Delta por celda (familia|variante):

| Celda | n | Delta cob (pp) |
|---|---|---|
| compromised|L0 | 10 | -4.12 |
| compromised|L1 | 10 | -1.00 |
| flood|L0 | 10 | -4.44 |
| flood|L1 | 10 | -11.21 |
| flood|L2 | 10 | -1.92 |
| subscribe|L0 | 10 | -29.44 |
| subscribe|L1 | 10 | -24.97 |
| subscribe|L2 | 10 | -3.22 |

### Secundario brazo escalador local (FedAvg con escalador local): Delta = FedAvg - local (noniid_K5)

- Veredicto: **no_concluyente_o_compromiso**
- Delta cobertura primaria: **-3.44 pp** (IC95 -5.23 a -1.71; 80 clientes, 8 celdas, B=10000, semilla 20270101)
- Delta FA/h (ponderado por horas): **+0.062 FA/h** (IC95 -0.000 a +0.122; 128 clientes benignos, 79.26 h)
- Delta FA/h sin ponderar: +0.049 FA/h

Delta por semilla:

| Semilla | Delta cob (pp) | Delta FA/h |
|---|---|---|
| 42 | -3.58 | +0.126 |
| 43 | -4.36 | +0.101 |
| 44 | -5.32 | -0.013 |
| 45 | -3.44 | +0.139 |
| 46 | -2.33 | -0.038 |
| 47 | -3.57 | -0.013 |
| 48 | +2.20 | +0.227 |
| 49 | -6.43 | +0.000 |
| 50 | -2.24 | +0.114 |
| 51 | -5.35 | -0.025 |

Delta por celda (familia|variante):

| Celda | n | Delta cob (pp) |
|---|---|---|
| compromised|L0 | 10 | -1.14 |
| compromised|L1 | 10 | +0.65 |
| compromised|L2 | 10 | +0.00 |
| flood|L0 | 10 | +1.25 |
| flood|L1 | 10 | -6.89 |
| flood|L2 | 10 | +0.20 |
| subscribe|L0 | 10 | -2.67 |
| subscribe|L1 | 10 | -17.36 |
| subscribe|L2 | 10 | -1.57 |

Control nulo `compromised|L2` (fuera de cobertura primaria; Delta cob):

- compromised|L2: n=10, Delta = +0.00 pp

### tau_k (0.8 FA/h tie-aware en C_k) y p95 descriptivo

| Metodo | Semilla | Nodo | tau 0.8 FA/h | p95 | Alarmas soportadas |
|---|---|---|---|---|---|
| local | 42 | 0 | 1.30038 | 0.220319 | 13 |
| local | 42 | 1 | 1.20449 | 0.266039 | 17 |
| local | 42 | 2 | 2.69386 | 0.461364 | 12 |
| local | 42 | 3 | 1.34839 | 0.448538 | 7 |
| local | 42 | 4 | 1.5273 | 0.300549 | 10 |
| local | 43 | 0 | 1.27922 | 0.24394 | 13 |
| local | 43 | 1 | 1.68463 | 0.187741 | 17 |
| local | 43 | 2 | 3.76818 | 0.499389 | 12 |
| local | 43 | 3 | 2.42278 | 0.653657 | 7 |
| local | 43 | 4 | 1.59698 | 0.409842 | 10 |
| local | 44 | 0 | 1.26799 | 0.249875 | 13 |
| local | 44 | 1 | 1.45765 | 0.350607 | 17 |
| local | 44 | 2 | 2.96692 | 0.677022 | 12 |
| local | 44 | 3 | 2.45623 | 0.387313 | 7 |
| local | 44 | 4 | 1.87321 | 0.395141 | 10 |
| local | 45 | 0 | 1.47849 | 0.202889 | 13 |
| local | 45 | 1 | 1.84353 | 0.246085 | 17 |
| local | 45 | 2 | 5.7882 | 0.890611 | 12 |
| local | 45 | 3 | 1.3755 | 0.368267 | 7 |
| local | 45 | 4 | 1.22524 | 0.400268 | 10 |
| local | 46 | 0 | 2.07967 | 0.249669 | 13 |
| local | 46 | 1 | 1.39436 | 0.373735 | 17 |
| local | 46 | 2 | 3.48164 | 0.548693 | 12 |
| local | 46 | 3 | 1.37741 | 0.438563 | 7 |
| local | 46 | 4 | 1.14352 | 0.328048 | 10 |
| local | 47 | 0 | 1.99606 | 0.207787 | 13 |
| local | 47 | 1 | 1.25193 | 0.370668 | 17 |
| local | 47 | 2 | 3.3425 | 0.450153 | 12 |
| local | 47 | 3 | 3.43672 | 0.413503 | 7 |
| local | 47 | 4 | 1.82717 | 0.499741 | 10 |
| local | 48 | 0 | 1.97771 | 0.253304 | 13 |
| local | 48 | 1 | 1.53133 | 0.271737 | 17 |
| local | 48 | 2 | 3.47548 | 0.435779 | 12 |
| local | 48 | 3 | 2.81267 | 0.337803 | 7 |
| local | 48 | 4 | 1.64153 | 0.37695 | 10 |
| local | 49 | 0 | 1.21651 | 0.353507 | 13 |
| local | 49 | 1 | 1.44265 | 0.339518 | 17 |
| local | 49 | 2 | 2.77832 | 0.525531 | 12 |
| local | 49 | 3 | 1.76815 | 0.495327 | 7 |
| local | 49 | 4 | 1.81825 | 0.280687 | 10 |
| local | 50 | 0 | 2.24064 | 0.229022 | 13 |
| local | 50 | 1 | 1.77576 | 0.217516 | 17 |
| local | 50 | 2 | 3.39201 | 0.646165 | 12 |
| local | 50 | 3 | 3.2153 | 0.726425 | 7 |
| local | 50 | 4 | 1.62679 | 0.325145 | 10 |
| local | 51 | 0 | 1.12918 | 0.207773 | 13 |
| local | 51 | 1 | 1.15305 | 0.0957001 | 17 |
| local | 51 | 2 | 3.53822 | 0.415457 | 12 |
| local | 51 | 3 | 3.08724 | 0.57873 | 7 |
| local | 51 | 4 | 1.53411 | 0.196404 | 10 |

FedAvg (resumen por nodo, media ± sd de tau sobre semillas):

| Nodo | tau 0.8 FA/h media ± sd | p95 medio | Alarmas soportadas |
|---|---|---|---|
| 0 | 1.72305 ± 0.353 | 0.618584 | 13 |
| 1 | 4.14632 ± 1.26 | 0.503544 | 17 |
| 2 | 2.22521 ± 0.423 | 1.01822 | 12 |
| 3 | 2.48685 ± 0.768 | 0.825369 | 7 |
| 4 | 4.12837 ± 1.37 | 0.852747 | 10 |

## Reglas y limitaciones

- Veredicto (Delta = FedAvg - local): FedAvg relevante si Delta cob >= +5 pp, IC95 inf > 0 y IC95 sup Delta FA/h <= +0.25; local relevante si Delta cob <= -5 pp, IC95 sup < 0 e IC95 inf Delta FA/h >= -0.25; equivalentes si IC95 cob dentro de [-5, +5] pp y IC95 FA/h dentro de [-0.25, +0.25]; resto no concluyente o compromiso.
- IC95: B=10 000, semilla 20270101. Cobertura: bootstrap estratificado por celda (8 celdas x 10 clientes). FA/h: bootstrap de clientes benignos ponderado por horas.
- El IC95 solo remuestrea clientes de prueba; no propaga la variabilidad entre semillas (se muestra Delta por semilla). El ruido entre semillas en FA/h es comparable al margen de 0.25 FA/h.
- `compromised|L2` es control nulo por diseno: fuera de la cobertura primaria, reportado aparte. p95 solo descriptivo.
- Datos ya vistos -> preliminar, no confirmatorio. Sin point-adjust.
