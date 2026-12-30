import fs from "node:fs";
import path from "node:path";

const dir = import.meta.dirname;
const CAMPOS = ["Autores", "Fecha", "Objetivo", "Metodología", "Datos", "Conclusión", "Revista/Fuente", "DOI"];
const norm = s => (s || "").toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "").replace(/[^a-z0-9]+/g, " ").trim();
const doiKey = s => (s || "").toLowerCase().replace(/^https?:\/\/(dx\.)?doi\.org\//, "").trim();

let fail = 0;
const rows = [];

for (const t of [1, 2, 3, 4]) {
  const jsonPath = path.join(dir, "datos", `tema${t}.json`);
  const mdPath = path.join(dir, `fichas_tema${t}.md`);
  const bibPath = path.join(dir, `referencias_tema${t}.bib`);
  const problemas = [];

  const data = JSON.parse(fs.readFileSync(jsonPath, "utf8"));
  const esperados = new Map(data.map(r => [doiKey(r.doi_pedido), r]));

  if (!fs.existsSync(mdPath)) { problemas.push("falta fichas_tema" + t + ".md"); rows.push({ t, fichas: 0, bib: 0, problemas }); fail++; continue; }
  if (!fs.existsSync(bibPath)) problemas.push("falta referencias_tema" + t + ".bib");

  const md = fs.readFileSync(mdPath, "utf8");
  const corte = md.indexOf("## Tabla resumen");
  const cuerpo = corte >= 0 ? md.slice(0, corte) : md;
  if (corte < 0) problemas.push("sin sección '## Tabla resumen'");

  const partes = cuerpo.split(/^## /m).slice(1);
  const fichas = partes.filter(p => /^\d+\.\s/.test(p));
  if (fichas.length !== 25) problemas.push(`fichas=${fichas.length} (esperado 25)`);

  const nums = fichas.map(p => parseInt(p.match(/^(\d+)\./)[1], 10)).sort((a, b) => a - b);
  const numsOk = nums.length === 25 && nums.every((v, i) => v === i + 1);
  if (!numsOk) problemas.push("numeración no es 1..25");

  const doisVistos = new Set();
  let camposVacios = 0;
  let titulosMal = 0;

  for (const f of fichas) {
    const num = parseInt(f.match(/^(\d+)\./)[1], 10);
    const tituloLinea = f.split("\n")[0].replace(/^\d+\.\s*/, "").trim();
    const lineaDOI = f.match(/^- \*\*DOI:\*\*\s*(\S+)/m);
    const doi = lineaDOI ? doiKey(lineaDOI[1]) : "";
    if (!doi) { problemas.push(`ficha ${num}: sin DOI`); continue; }
    if (!esperados.has(doi)) problemas.push(`ficha ${num}: DOI ajeno ${doi}`);
    if (doisVistos.has(doi)) problemas.push(`ficha ${num}: DOI duplicado ${doi}`);
    doisVistos.add(doi);

    const orig = esperados.get(doi);
    if (orig) {
      const a = norm(tituloLinea), b = norm(orig.titulo);
      if (!(a.includes(b) || b.includes(a))) { titulosMal++; problemas.push(`ficha ${num}: título no coincide con JSON`); }
    }

    for (const c of CAMPOS) {
      const re = new RegExp(`^- \\*\\*${c.replace(/[/]/g, "\\/")}:\\*\\*\\s*(.+)$`, "m");
      const m = f.match(re);
      if (!m || !m[1].trim() || /^No especificado en el resumen\.?$/i.test(m[1].trim()) && c !== "Datos") {
        if (!m || !m[1].trim()) { camposVacios++; problemas.push(`ficha ${num}: campo ${c} vacío`); }
      }
    }
  }

  const faltantes = [...esperados.keys()].filter(d => !doisVistos.has(d));
  if (faltantes.length) problemas.push(`DOIs del JSON sin ficha: ${faltantes.length}`);
  if (doisVistos.size !== 25) problemas.push(`DOIs únicos en fichas=${doisVistos.size}`);

  let bib = 0, bibSinDoi = 0, claves = new Set(), clavesDup = 0;
  if (fs.existsSync(bibPath)) {
    const txt = fs.readFileSync(bibPath, "utf8");
    const entradas = txt.split(/^@/m).slice(1);
    bib = entradas.length;
    for (const e of entradas) {
      const k = e.match(/^\w+\{([^,]+),/);
      if (k) { if (claves.has(k[1])) clavesDup++; claves.add(k[1]); }
      if (!/doi\s*=\s*\{/i.test(e)) bibSinDoi++;
    }
    if (bib !== 25) problemas.push(`entradas bib=${bib} (esperado 25)`);
    if (bibSinDoi) problemas.push(`entradas bib sin doi=${bibSinDoi}`);
    if (clavesDup) problemas.push(`claves bib duplicadas=${clavesDup}`);
  }

  // sin citas APA/IEEE (se retiraron a peticion del usuario)
  let citas = 0;
  for (const f of fichas) {
    if (/^- \*\*(APA|IEEE):\*\*/m.test(f)) citas++;
  }
  if (citas) problemas.push(`fichas con citas APA/IEEE=${citas}`);

  const ok = problemas.length === 0;
  if (!ok) fail++;
  rows.push({ t, fichas: fichas.length, bib, camposVacios, titulosMal, problemas });
}

console.log("tema | fichas | bib | campos_vacios | titulos_mal | estado");
for (const r of rows) {
  console.log(`${r.t}    | ${r.fichas}/25   | ${r.bib}/25 | ${r.camposVacios ?? "-"} | ${r.titulosMal ?? "-"} | ${r.problemas.length === 0 ? "PASS" : "FAIL"}`);
  for (const p of r.problemas) console.log(`   - ${p}`);
}
console.log(fail === 0 ? "\nRESULTADO GLOBAL: PASS (4/4 temas, 100 fichas, 100 entradas bib)" : `\nRESULTADO GLOBAL: FAIL en ${fail} tema(s)`);
process.exit(fail === 0 ? 0 : 1);
