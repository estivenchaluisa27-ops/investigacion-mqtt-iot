# Revisión de literatura — 4 temas × 25 artículos

**Fecha de cierre de búsqueda y verificación:** 2026-12-10
**Versión:** v2 (fichas ampliadas con introducción, resumen ampliado, conexión con el tema, enlace y acceso).
**Total:** 100 artículos, 100 fichas de 15 campos, 100 entradas BibTeX, 57 PDF de acceso abierto enlazados.

## 1. Alcance

| Tema | Descripción | Archivos |
|---|---|---|
| 1 | Detección de anomalías y ataques en MQTT e IoT con machine learning y datasets públicos (TON_IoT, BoT-IoT, MQTT-IoT-IDS2020) | `fichas_tema1.md`, `referencias_tema1.bib`, `datos/tema1.json` |
| 2 | Evaluación de QoS/QoE de 5G en Quito mediante mediciones con smartphone y KPIs de red | `fichas_tema2.md`, `referencias_tema2.bib`, `datos/tema2.json` |
| 3 | Ambient IoT (backscatter, energía ambiental, LoRa/NB-IoT, 3GPP) para agricultura y horticultura de la sierra | `fichas_tema3.md`, `referencias_tema3.bib`, `datos/tema3.json` |
| 4 | Surrogates neuronales (FNO, DeepONet, GNN, PINN) de transferencia de calor e intercambiadores, con datos CFD/OpenFOAM | `fichas_tema4.md`, `referencias_tema4.bib`, `datos/tema4.json` |

## 2. Metodología de búsqueda

- **Fuentes primarias:** OpenAlex (metadatos y abstracts), Crossref (validación de DOI), catálogos de editoras (IEEE Xplore, Elsevier, MDPI, Nature, PLOS, AIP, Taylor & Francis, Springer, ACM) y repositorios de acceso abierto (arXiv, Zenodo, SciELO cuando aplica).
- **Criterios de inclusión:** artículo revisado por pares o preprint con DOI persistente; pertinencia directa al tema; publicación 2018–2026; abstract disponible; idioma inglés o español.
- **Criterios de exclusión:** Sci-Hub y cualquier espejo no oficial; blogs, notas de prensa, páginas comerciales y material sin DOI; duplicados.
- **Verificación:** cada DOI se resolvió contra la API de OpenAlex (`/works/doi:<DOI>`). Se conservó el registro devuelto (título, autores, año, revista, editorial, citas y abstract) en `datos/temaN.json` como evidencia primaria. Una ficha solo se redactó si el DOI resolvía.
- **Redacción de fichas:** los campos Objetivo, Metodología, Datos y Conclusión son paráfrasis del abstract del artículo. Cuando el abstract no informa un dato (p. ej. tamaño de muestra o versión del solver), la ficha lo declara como «No especificado en el resumen» en lugar de inferirlo.

## 3. Estructura de cada ficha (v2)

Cada ficha contiene:

1. Seis campos solicitados: Autores, Fecha, Objetivo, Metodología, Datos, Conclusión.
2. Fuente y DOI.
3. **Introducción del artículo:** síntesis del planteamiento (problema, motivación y brecha), 60–110 palabras. No es una reproducción textual por derechos de autor.
4. **Resumen ampliado:** 150–220 palabras con método, datos, resultados y límites, suficiente para entender el artículo sin abrirlo.
5. **Conexión con el tema:** 60–110 palabras que indican qué aporta la pieza y para qué se usaría en el objetivo del tema.
6. **Enlace:** DOI resoluble + página del editor/repositorio + PDF cuando existe.
7. **Acceso:** abierto (estado y licencia) o cerrado.
8. **Formato de la fuente:** formato de citación del medio (IEEE, Elsevier, MDPI/ACS, Springer, T&F/Chicago, ACM, Vancouver, AIP, APS, AAAS, Wiley…) y los artefactos con que se construye: clase LaTeX, `biblatex`/`.bst`, CSL y tipo de entrada BibTeX.

Las fichas **no incluyen citas en APA ni en IEEE**: solo identifican qué formato usa el medio de cada artículo y con qué se construye.

Al final de cada archivo hay dos tablas: la tabla resumen de 25 filas (N, Año, Primer autor, Título, Revista, DOI) y la tabla **Formatos de los 25 artículos** (N, Estilo del medio, Clase LaTeX, Biblio/CSL), una fila por artículo.

### Formatos de las fuentes y su construcción

El estilo de citación no está declarado en el abstract: se deriva de la editorial registrada en OpenAlex y de la guía de estilo publicada por esa editorial. Las 100 fichas llevan el formato de su medio; las 4 tablas de formato suman 100 filas.

| Editorial | Estilo del medio | Clase LaTeX | Biblio | CSL |
|---|---|---|---|---|
| IEEE y sociedades | IEEE (numérico) | `IEEEtran` | biblatex `ieee` / `IEEEtran.bst` | `ieee.csl` |
| Elsevier | Elsevier (numérico; algunas revistas usan Harvard) | `elsarticle` | biblatex `numeric` / `elsarticle-num.bst` | `elsevier-harvard.csl` |
| MDPI | ACS (numérico) | `mdpi` | biblatex `chem-acs` / `mdpi.bst` | `mdpi.csl` |
| Springer Nature | autor-año / Vancouver | `sn-jnl` | biblatex `authoryear` / `sn-mathphys.bst` | `springer-basic-author-date.csl` |
| Taylor & Francis | Chicago autor-año | `interactclas` | biblatex `chicago-authoryear` / `tfcad.bst` | `chicago-author-date.csl` |
| ACM | ACM Reference Format (numérico) | `acmart` | biblatex `acm` / `ACM-Reference-Format.bst` | `acm-sig-proceedings.csl` |
| PLOS | Vancouver/ICMJE (numérico) | `plos2015` | biblatex `vancouver` / `vancouver.bst` | `vancouver.csl` |
| AIP | AIP (numérico) | `aipproc` | biblatex `numeric` / `aipnum4-1.bst` | aproximado (sin CSL oficial) |
| APS | APS/REVTeX (numérico) | `revtex4-2` | biblatex `phys` / `apsrev4-2.bst` | aproximado (sin CSL oficial) |
| AAAS (Science) | Science (numérico) | `scifile` | `science.bst` | `science.csl` |
| Wiley | APA-like (autor-año) | `wiley-article` | biblatex `apa` / `apalike.bst` | `apa.csl` |
| De Gruyter | autor-año | `article` (estándar) | biblatex `authoryear` | aproximado (sin CSL oficial) |
| SBMO/JMic | numérico | `article` (estándar) | biblatex `numeric` / `plain.bst` | aproximado (sin CSL oficial) |
| Repositorios (NTNU, Caltech, CERN, Linköping) y sin editorial | sin guía de estilo propia | `article` (estándar) | genérico `numeric` | no aplica |

Cada artefacto sirve para lo mismo en distinto entorno: la **clase LaTeX** fija el aspecto del documento (márgenes, tipografía, numeración); `biblatex`/`biber` o `natbib`/`bibtex` con un archivo `.bst` generan la lista de referencias y las llamadas en el texto; el **CSL** es el equivalente para gestores como Zotero, Mendeley, Word o Pandoc. El **tipo de entrada** (`@article`, `@inproceedings`) lo tomamos del `.bib` real de cada tema, no de una suposición.

Reparto real del corpus: 37 IEEE, 22 Elsevier, 14 MDPI, 4 T&F, 4 AIP, 3 Springer Nature, 2 ACM, 2 Vancouver/PLOS, 1 cada uno de Wiley, APS, AAAS, De Gruyter y SBMO, 4 de repositorio y 3 sin editorial. Los 7 casos sin guía propia (4 repositorios + 3 sin editorial) quedan marcados como tales en la ficha.

### Idioma

Los campos de prosa (Objetivo, Metodología, Datos, Conclusión, Introducción del artículo, Resumen ampliado y Conexión con el tema) están **redactados en español**: 700 campos analizados, 697 sin contaminación léxica y 3 con anglicismos técnicos de uso corriente («ensemble», «state-of-the-art»). El control está en `idioma.mjs`.

Se conservan en su idioma original, por norma de citación, el título del artículo (encabezado de cada ficha) y el nombre de la revista: traducirlos impediría localizar el artículo.

### Acceso a texto completo (verificado en OpenAlex)

| Tema | OA | Con PDF directo | Cerrados |
|---|---:|---:|---:|
| 1 | 22/25 | 16 | 3 |
| 2 | 23/25 | 16 | 2 |
| 3 | 17/25 | 17 | 8 |
| 4 | 20/25 | 8 | 5 |
| **Total** | **82/100** | **57** | **18** |

Los 18 artículos cerrados se identifican en su campo `Acceso` y solo son accesibles por suscripción institucional (biblioteca UCE/EPN o compra); no se enlaza ninguna copia no autorizada.

## 4. Limitaciones declaradas

1. **Tema 2 (5G en Quito):** la literatura específicamente quiteña es escasa. Solo **3 de los 25 títulos** son estudios ecuatorianos/quiteños y **6 fichas** mencionan Quito en algún campo; el resto son estudios internacionales de medición con smartphone y modelado de KPIs/QoE que aportan el método replicable. No se presenta ningún estudio internacional como si hubiera medido en Quito. En el tema 3, **3 de 25 títulos** corresponden a Ecuador, Guayaquil o el contexto andino.
2. **Cobertura de "Datos":** varios abstracts no reportan el dataset, el número de muestras ni la partición. Esos campos quedan marcados explícitamente; no se completaron por inferencia.
3. **Acceso:** se verificó la existencia y los metadatos de los 100 DOI, no el texto completo de cada artículo. Las paráfrasis provienen de los abstracts depositados en OpenAlex.
4. **Antigüedad:** se incluyen trabajos de 2018 en adelante por ser fundacionales en backscatter y operadores neuronales; los temas aplicados priorizan 2023–2026.
5. **Introducción del artículo:** no se reproduce el texto íntegro de la introducción por derechos de autor. Se entrega una síntesis fiel del planteamiento (problema, motivación y brecha) más un resumen ampliado. Para los 57 artículos con PDF de acceso abierto, el campo `Enlace` permite leer la introducción completa legalmente.
6. **Base de la ampliación:** los campos nuevos se redactaron sobre el abstract íntegro depositado en OpenAlex, no sobre el texto completo. Cuando el abstract no aporta cifras de rendimiento, número de muestras, malla o rangos de operación, el campo lo declara («No especificado en el resumen») en lugar de completarlo. El detalle de qué falta en cada ficha está en el propio texto.
7. **Enlaces:** los DOI son resolubles y se verificaron contra OpenAlex. Las URL de PDF corresponden a repositorios de acceso abierto informados por OpenAlex (arXiv, TechRxiv, Zenodo, repositorios institucionales); no se enlaza ninguna copia no autorizada.

## 5. Reproducibilidad

- `fetch_openalex.mjs`: descarga y normaliza los 100 registros (incluye reconstrucción del abstract desde `abstract_inverted_index`).
- `retry_tema1.mjs`: reintento con backoff para fallos transitorios de red.
- `fetch_oa.mjs`: consulta el campo `open_access` de OpenAlex para los 100 DOI y genera `datos/oa_temaN.json` (estado, landing, PDF, licencia).
- `combinar.mjs`: fusiona registro bibliográfico + abstract íntegro + datos de acceso en `datos/fichas_temaN.json` (fuente de la ampliación v2).
- `indice.mjs` → `indice_doi.csv`: índice plano de los 100 registros (tema, n, DOI, título, año, autores, revista, citas).
- `verificar.mjs`: control de la entrega v1 (conteo de fichas, numeración 1..25, campos no vacíos, igualdad de conjuntos DOI ficha↔JSON, títulos coincidentes, 25 entradas BibTeX con DOI y sin claves duplicadas).
- `verificar_v2.mjs`: control de la ampliación. Exige, por tema: 25 fichas; los 10 campos previos idénticos a `fichas_temaN.v1.md`; los 5 campos nuevos presentes en las 25; mínimos de longitud (intro 60 palabras/350 caracteres, resumen 150/900, conexión 60/350, una línea por campo); 25 filas de tabla. Devuelve `PASS`/`FAIL` por tema y global.
- `auditar.mjs`: auditoría independiente de cobertura (15 campos × 25 fichas), numeración y correspondencia entre PDF ofrecidos por OpenAlex y PDF enlazados en las fichas.
- `normalizar_http.mjs`: convierte `http://arxiv.org` a `https://arxiv.org` (8 URLs).
- `PLANTILLA_V2.md`: especificación de la ampliación.
- `fichas_temaN.v1.md`: copia congelada de la entrega v1, base de la comparación campo a campo.
- `fetch_openalex.ps1`: versión inicial en PowerShell, conservada solo como registro histórico; no se usa porque `ConvertFrom-Json` falla con el JSON de OpenAlex.

> Nota técnica: PowerShell 5.1 no puede parsear el JSON de OpenAlex porque `ConvertFrom-Json` rechaza claves que difieren solo en mayúsculas (`To`/`to` en `abstract_inverted_index`). Por eso el pipeline se implementó en Node.js.

## 6. Verificación de integridad (ejecutada 2026-12-10)

### 6.1 Entrega v1 — `node verificar.mjs`

```
tema | fichas | bib | campos_vacios | titulos_mal | estado
1    | 25/25   | 25/25 | 0 | 0 | PASS
2    | 25/25   | 25/25 | 0 | 0 | PASS
3    | 25/25   | 25/25 | 0 | 0 | PASS
4    | 25/25   | 25/25 | 0 | 0 | PASS

RESULTADO GLOBAL: PASS (4/4 temas, 100 fichas, 100 entradas bib)
```

### 6.2 Ampliación v2 — `node verificar_v2.mjs`

```
tema 1: fichas=25/25 campos_previos_ok=250 alterados=0 min_intro=564 min_resumen=985 min_conexion=423 tabla=25 => PASS
tema 2: fichas=25/25 campos_previos_ok=250 alterados=0 min_intro=543 min_resumen=973 min_conexion=449 tabla=25 => PASS
tema 3: fichas=25/25 campos_previos_ok=250 alterados=0 min_intro=456 min_resumen=924 min_conexion=382 tabla=25 => PASS
tema 4: fichas=25/25 campos_previos_ok=250 alterados=0 min_intro=635 min_resumen=943 min_conexion=550 tabla=25 => PASS

V2 GLOBAL: PASS (100 fichas ampliadas, campos previos intactos)
```

### 6.3 Auditoría de cobertura — `node auditar.mjs`

```
T1: fichas=25 seq=true tabla=25 pdf_oa=16 pdf_fichas=16 15/15 campos x25
T2: fichas=25 seq=true tabla=25 pdf_oa=16 pdf_fichas=16 15/15 campos x25
T3: fichas=25 seq=true tabla=25 pdf_oa=17 pdf_fichas=17 15/15 campos x25
T4: fichas=25 seq=true tabla=25 pdf_oa=8  pdf_fichas=8  15/15 campos x25
TOTAL pdf_enlazados=57
```

Controles que imponen los verificadores: exactamente 25 fichas por tema con numeración 1..25 sin huecos; los 8 campos de la v1 no vacíos e idénticos a la copia congelada (800 comparaciones, 0 alteraciones); los campos nuevos en 25/25 fichas con longitudes mínimas superadas en todos los temas; el conjunto de DOI de las fichas idéntico al del JSON (sin ajenos, sin duplicados, sin faltantes); ausencia total de citas APA/IEEE; 25 entradas BibTeX con `doi`, claves únicas y llaves balanceadas; 57 PDF enlazados = 57 PDF con acceso abierto; 0 URLs en `http://`.

## 7. Inventario de archivos (48 archivos)

| Archivo | KB | Líneas |
|---|---:|---:|
| `fichas_tema1.md` | 102,5 | 434 |
| `fichas_tema2.md` | 105,7 | 434 |
| `fichas_tema3.md` | 101,5 | 434 |
| `fichas_tema4.md` | 110,5 | 434 |
| `fichas_tema1.v1.md` | 44,2 | 305 |
| `fichas_tema2.v1.md` | 50,2 | 305 |
| `fichas_tema3.v1.md` | 51,0 | 305 |
| `fichas_tema4.v1.md` | 50,5 | 305 |
| `referencias_tema1.bib` | 8,3 | 175 |
| `referencias_tema2.bib` | 9,7 | 175 |
| `referencias_tema3.bib` | 9,3 | 175 |
| `referencias_tema4.bib` | 9,1 | 178 |
| `datos/tema1.json` | 48,1 | 456 |
| `datos/tema2.json` | 48,5 | 494 |
| `datos/tema3.json` | 45,1 | 492 |
| `datos/tema4.json` | 53,3 | 467 |
| `datos/fichas_tema1.json` | 49,8 | 556 |
| `datos/fichas_tema2.json` | 49,9 | 594 |
| `datos/fichas_tema3.json` | 46,3 | 592 |
| `datos/fichas_tema4.json` | 54,7 | 567 |
| `datos/oa_tema1.json` | 8,7 | 302 |
| `datos/oa_tema2.json` | 8,5 | 302 |
| `datos/oa_tema3.json` | 8,2 | 302 |
| `datos/oa_tema4.json` | 8,0 | 302 |
| `indice_doi.csv` | 25,7 | 101 |
| `INFORME.md` | 17,9 | 188 |
| `PLANTILLA_V2.md` | 3,1 | 36 |
| `fetch_openalex.mjs` | 4,4 | 147 |
| `fetch_oa.mjs` | 1,8 | 39 |
| `combinar.mjs` | 1,0 | 19 |
| `indice.mjs` | 0,7 | 13 |
| `verificar.mjs` | 4,9 | 93 |
| `verificar_v2.mjs` | 4,0 | 72 |
| `auditar.mjs` | 1,3 | 23 |
| `normalizar_http.mjs` | 0,6 | 14 |
| `inventario.mjs` | 1,2 | 15 |
| `estilizar.py` | 6,9 | 168 |
| `sincronizar_docx.py` | 2,1 | 58 |
| `tabla_docx.py` | 2,7 | 78 |
| `formatos.mjs` | 6,4 | 97 |
| `extraer_docx.ps1` | 0,9 | 17 |
| `validar_docx.mjs` | 3,3 | 70 |
| `auditar_bold.mjs` | 1,5 | 26 |
| `idioma.mjs` | 2,8 | 46 |
| `quitar_citas.mjs` | 0,8 | 20 |
| `quitar_citas_docx.py` | 0,8 | 24 |
| `retry_tema1.mjs` | 1,8 | 41 |
| `fetch_openalex.ps1` | 4,8 | 152 |

`inventario.mjs` comprueba que este listado coincide con el disco (excluye `.venv/` y `word/`, que se detallan abajo).

## 8. Entregables Word (`word/`)

| Archivo | KB | Páginas | Contenido |
|---|---:|---:|---|
| `fichas_tema1.docx` | 73,7 | 26 | 25 fichas · 14 campos · 2 tablas |
| `fichas_tema2.docx` | 75,6 | 27 | ídem |
| `fichas_tema3.docx` | 74,2 | 26 | ídem |
| `fichas_tema4.docx` | 77,5 | 28 | ídem |
| `fichas_tema1.pdf` | 352,1 | 26 | conversión de Word |
| `fichas_tema2.pdf` | 355,4 | 27 | ídem |
| `fichas_tema3.pdf` | 350,8 | 26 | ídem |
| `fichas_tema4.pdf` | 364,8 | 28 | ídem |

Cada documento contiene: título del tema, dos párrafos de método, 25 fichas (encabezado `N. Título` + 14 campos con la etiqueta en negrita), la tabla resumen de 26 filas (N, Año, Primer autor, Título, Revista, DOI) y la tabla **Formatos de los 25 artículos** (26 filas × 4 columnas). Formato: Times New Roman, cuerpo 11 pt justificado, campos 10 pt, márgenes de 2,5 cm, encabezado con el título del tema **a partir de la página 2** (la portada no lo repite, `titlePg`) y pie con número de página desde la portada; las tablas usan anchos fijos, no parten filas entre páginas y repiten la fila de encabezado.

### Verificación de los .docx

```
T1: fichas=25 titulos_ok=25/25 campos_ok=350/350 tabla_formatos=25/25 filas_docx=26 tablas=2 headings=28 => PASS
T2: fichas=25 titulos_ok=25/25 campos_ok=350/350 tabla_formatos=25/25 filas_docx=26 tablas=2 headings=28 => PASS
T3: fichas=25 titulos_ok=25/25 campos_ok=350/350 tabla_formatos=25/25 filas_docx=26 tablas=2 headings=28 => PASS
T4: fichas=25 titulos_ok=25/25 campos_ok=350/350 tabla_formatos=25/25 filas_docx=26 tablas=2 headings=28 => PASS
DOCX GLOBAL: PASS (contenido identico al md en los 4 temas)
```

`validar_docx.mjs` extrae el `document.xml` de cada `.docx` y exige que los 25 títulos, los 350 valores de campo y las 25 filas de la tabla de formatos aparezcan textualmente idénticos a los del `.md` (normalizando solo espacios y comillas tipográficas). `auditar_bold.mjs` comprueba que las 350 etiquetas estén en negrita y que no haya negritas indebidas (solo las 10 de los dos encabezados de tabla). Flujo reproducible: `extraer_docx.ps1` → `node validar_docx.mjs` → `node auditar_bold.mjs`.

### Limitaciones del generador (word-mcp)

- `create_custom_style` responde «created successfully» pero **no escribe el estilo** en `styles.xml`; `add_paragraph(style: "Campo")` cae entonces al estilo por defecto sin avisar del todo.
- `format_text` **reemplaza el run objetivo y descarta el formato de fuente**, así que no sirve para fijar tipografía; sí conserva el texto.
- Por eso la tipografía final se aplica con `estilizar.py` (python-docx 1.2.0, entorno `.venv`), que fija estilos, márgenes, encabezado, pie y tabla **sin modificar una sola palabra**. Los `.docx` de `word/` son los ya estilizados y validados.
- Los asteriscos de los títulos originales se conservan tal cual vienen del `.md` (el `.md` usa `*Título*` como marca de cursiva).
