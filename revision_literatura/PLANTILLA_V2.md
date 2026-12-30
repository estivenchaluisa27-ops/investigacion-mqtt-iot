# Plantilla v2 — ampliación de fichas (enlaces + introducción + resumen + conexión)

## Regla de oro
Solo se puede afirmar lo que está en el abstract del JSON. No se inventan cifras, muestras, bandas, cultivos ni resultados. Si el abstract no lo dice, se escribe «No especificado en el resumen».

## Qué se añade a cada ficha
Se insertan **cinco campos nuevos** entre `- **Conclusión:**` y `- **Revista/Fuente:**`, en este orden exacto. **Cada campo va en una sola línea**, sin saltos internos:

```
- **Introducción del artículo:** <60–110 palabras>
- **Resumen ampliado:** <150–220 palabras>
- **Conexión con el tema:** <60–110 palabras>
- **Enlace:** https://doi.org/<doi> · Página: <oa.landing> · PDF: <oa.pdf>
- **Acceso:** <Abierto (status, licencia) | Cerrado (suscripción)>
```

### 1. Introducción del artículo (síntesis, no copia)
Reconstruye el **planteamiento**: qué problema aborda, por qué importa y qué brecha declara el artículo. Es una síntesis en español, no un extracto literal ni una traducción palabra por palabra. Debe leerse como la introducción del artículo condensada.

### 2. Resumen ampliado
Debe permitir entender el artículo sin abrirlo: qué hicieron (método), con qué datos/caso, qué encontraron (resultados concretos del abstract) y qué límite o condición declaran. Paráfrasis fiel; se pueden citar cifras del abstract entre comillas si son exactas.

### 3. Conexión con el tema
No vale «es relevante para el tema». Debe responder: **qué aporta esta pieza** (dataset, métrica, arquitectura, protocolo, hallazgo, método de validación) y **para qué se usaría** en el objetivo del tema. Cada ficha debe tener una conexión distinta y concreta.

### 4. Enlace y acceso
- `Enlace` empieza siempre por `https://doi.org/` + el DOI exacto del JSON.
- Si `oa.landing` existe y no es el propio DOI, se añade `· Página: <url>`.
- Si `oa.pdf` existe, se añade `· PDF: <url>`. Si no existe, no se inventa.
- `Acceso`: si `oa.is_oa` es true → `Abierto (<status>, <licencia o "licencia no indicada">)`. Si es false → `Cerrado (suscripción institucional)`.

## Prohibiciones
- No modificar Autores, Fecha, Objetivo, Metodología, Datos, Conclusión, Revista/Fuente, DOI, APA ni IEEE.
- No alterar la numeración ni el orden de las fichas.
- No tocar los JSON ni los `.bib`.
- No copiar bloques literales del abstract en inglés; la ficha va en español.
- No afirmar acceso abierto si `oa.is_oa` es false, ni adjuntar un PDF que no esté en `oa.pdf`.
- No usar tablas nuevas ni cambiar el encabezado del archivo.

## Verificación propia antes de reportar
1. `Select-String '^## \d+\.'` → 25.
2. Contar `- **Introducción del artículo:**`, `- **Resumen ampliado:**`, `- **Conexión con el tema:**`, `- **Enlace:**`, `- **Acceso:**` → 25 cada uno.
3. Comprobar que cada `Enlace` contiene el DOI de su ficha.
4. Medir longitudes: introducción ≥ 350 caracteres, resumen ≥ 900, conexión ≥ 350. Reportar mínimo y máximo.
5. Confirmar que ningún campo previo cambió: comparar con `git diff` no aplica (no hay git); basta con no editarlos.
