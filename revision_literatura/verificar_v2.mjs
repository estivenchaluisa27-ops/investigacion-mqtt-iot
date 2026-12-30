import fs from "node:fs";
import path from "node:path";

const dir = import.meta.dirname;
const VIEJOS = ["Autores", "Fecha", "Objetivo", "Metodología", "Datos", "Conclusión", "Revista/Fuente", "DOI"];
const NUEVOS = ["Introducción del artículo", "Resumen ampliado", "Conexión con el tema", "Enlace", "Acceso"];
const MIN = { "Introducción del artículo": 350, "Resumen ampliado": 900, "Conexión con el tema": 350, "Enlace": 10, "Acceso": 8 };

function parseFichas(md) {
  const corte = md.indexOf("## Tabla resumen");
  const cuerpo = corte >= 0 ? md.slice(0, corte) : md;
  const out = new Map();
  for (const bloque of cuerpo.split(/^## /m).slice(1)) {
    const m = bloque.match(/^(\d+)\.\s/);
    if (!m) continue;
    const campos = {};
    for (const linea of bloque.split(/\r?\n/)) {
      const c = linea.match(/^- \*\*(.+?):\*\*\s*(.*)$/);
      if (c) campos[c[1]] = c[2].trim();
    }
    out.set(parseInt(m[1], 10), campos);
  }
  return out;
}

let fail = 0;
for (const t of [1, 2, 3, 4]) {
  const probs = [];
  const v1 = parseFichas(fs.readFileSync(path.join(dir, `fichas_tema${t}.v1.md`), "utf8"));
  const v2 = parseFichas(fs.readFileSync(path.join(dir, `fichas_tema${t}.md`), "utf8"));
  const oa = JSON.parse(fs.readFileSync(path.join(dir, "datos", `oa_tema${t}.json`), "utf8"));
  const oaMap = new Map(oa.map(o => [o.doi.toLowerCase(), o]));

  if (v2.size !== 25) probs.push(`fichas v2=${v2.size}`);
  let noCambiados = 0, cambiados = 0;
  let minIntro = Infinity, minRes = Infinity, minConex = Infinity;

  for (const [n, c] of v2) {
    const prev = v1.get(n);
    if (!prev) { probs.push(`ficha ${n} sin v1`); continue; }
    for (const k of VIEJOS) {
      if (k === "Revista/Fuente" || k === "DOI" || k === "APA" || k === "IEEE" || k === "Autores" || k === "Fecha" || k === "Objetivo" || k === "Metodología" || k === "Datos" || k === "Conclusión") {
        const a = prev[k] ?? "", b = c[k] ?? "";
        if (a !== b) { cambiados++; probs.push(`ficha ${n}: campo '${k}' alterado`); }
        else noCambiados++;
      }
    }
    for (const k of NUEVOS) {
      const val = c[k];
      if (!val) { probs.push(`ficha ${n}: falta '${k}'`); continue; }
      if (val.length < MIN[k]) probs.push(`ficha ${n}: '${k}' corto (${val.length}<${MIN[k]})`);
    }
    if (c["Introducción del artículo"]) minIntro = Math.min(minIntro, c["Introducción del artículo"].length);
    if (c["Resumen ampliado"]) minRes = Math.min(minRes, c["Resumen ampliado"].length);
    if (c["Conexión con el tema"]) minConex = Math.min(minConex, c["Conexión con el tema"].length);

    const doi = (c["DOI"] || "").replace(/^https?:\/\/(dx\.)?doi\.org\//i, "").trim();
    const enlace = c["Enlace"] || "";
    if (!enlace.toLowerCase().includes(doi.toLowerCase()) && doi) probs.push(`ficha ${n}: Enlace no contiene su DOI`);
    if (!/^https:\/\//.test(enlace)) probs.push(`ficha ${n}: Enlace no es https`);

    const o = oaMap.get(doi.toLowerCase());
    if (o) {
      if (o.pdf && !enlace.includes(o.pdf)) probs.push(`ficha ${n}: falta PDF OA en Enlace`);
      const acc = c["Acceso"] || "";
      if (o.is_oa && !/abierto/i.test(acc)) probs.push(`ficha ${n}: Acceso debería decir Abierto (${o.oa_status})`);
      if (!o.is_oa && !/cerrado/i.test(acc)) probs.push(`ficha ${n}: Acceso debería decir Cerrado`);
    } else probs.push(`ficha ${n}: DOI no está en oa_tema${t}.json`);
  }

  // tabla resumen intacta (solo la primera tabla: se corta antes de la tabla de formatos)
  const mdCompleto = fs.readFileSync(path.join(dir, `fichas_tema${t}.md`), "utf8");
  const mdResumen = mdCompleto.split(/^## Formatos de los 25 artículos/m)[0];
  const tab = (mdResumen.match(/^\| \d+ \|/gm) || []).length;
  if (tab !== 25) probs.push(`filas tabla resumen=${tab}`);

  const estado = probs.length === 0 ? "PASS" : "FAIL";
  if (probs.length) fail++;
  console.log(`tema ${t}: fichas=${v2.size}/25 campos_previos_ok=${noCambiados} alterados=${cambiados} min_intro=${minIntro} min_resumen=${minRes} min_conexion=${minConex} tabla=${tab} => ${estado}`);
  for (const p of probs.slice(0, 12)) console.log(`   - ${p}`);
}
console.log(fail === 0 ? "\nV2 GLOBAL: PASS (100 fichas ampliadas, campos previos intactos)" : `\nV2 GLOBAL: FAIL en ${fail} tema(s)`);
process.exit(fail ? 1 : 0);
