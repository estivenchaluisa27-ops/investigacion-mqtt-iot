import fs from "node:fs";
import path from "node:path";

const dir = import.meta.dirname;
const campos = ["Autores","Fecha","Objetivo","Metodología","Datos","Conclusión","Revista/Fuente","DOI","Introducción del artículo","Resumen ampliado","Conexión con el tema","Enlace","Acceso","Formato de la fuente"];

const norm = s => s
  .replace(/[\u00AB\u00BB]/g, '"')
  .replace(/[\u201C\u201D]/g, '"')
  .replace(/[\u2018\u2019]/g, "'")
  .replace(/[\u2013\u2014]/g, "-")
  .replace(/\s+/g, " ")
  .trim();

function parseMd(file) {
  const md = fs.readFileSync(file, "utf8").replace(/\r\n/g, "\n");
  const lines = md.split("\n");
  const fichas = [];
  let cur = null;
  for (const line of lines) {
    const h2 = line.match(/^## (\d+)\. (.+)$/);
    if (h2) { cur = { n: +h2[1], titulo: h2[2].trim(), campos: {} }; fichas.push(cur); continue; }
    const f = line.match(/^- \*\*(.+?):\*\* ?(.*)$/);
    if (f && cur) cur.campos[f[1]] = f[2].trim();
  }
  return fichas;
}

function parseDocx(xmlPath) {
  const xml = fs.readFileSync(xmlPath, "utf8");
  const paras = [];
  const re = /<w:p[ >][\s\S]*?<\/w:p>/g;
  let m;
  while ((m = re.exec(xml)) !== null) {
    const inner = m[0];
    let text = "";
    const tre = /<w:t(?:\s[^>]*)?>([\s\S]*?)<\/w:t>/g;
    let t;
    while ((t = tre.exec(inner)) !== null) text += t[1];
    text = text.replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&amp;/g, "&").replace(/&quot;/g, '"').replace(/&apos;/g, "'");
    paras.push(text);
  }
  return paras;
}

const temas = [1, 2, 3, 4];

// tabla "Formatos de los 25 artículos" del md -> filas normalizadas
function tablaFormatosMd(mdFile) {
  const lineas = fs.readFileSync(mdFile, "utf8").replace(/\r\n/g, "\n").split("\n");
  const ini = lineas.findIndex(l => l.trim() === "## Formatos de los 25 artículos");
  if (ini < 0) return [];
  const filas = [];
  for (let i = ini + 1; i < lineas.length; i++) {
    const l = lineas[i];
    if (l.startsWith("## ")) break;
    if (!l.startsWith("|")) continue;
    const celdas = l.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map(c => norm(c));
    if (celdas.every(c => /^:?-{2,}:?$/.test(c))) continue;
    if (celdas[0] === "N") continue;
    filas.push(celdas);
  }
  return filas;
}

// tablas del docx -> matrices de texto
function tablasDocx(xmlFile) {
  const xml = fs.readFileSync(xmlFile, "utf8");
  return [...xml.matchAll(/<w:tbl>[\s\S]*?<\/w:tbl>/g)].map(m => {
    const filas = [...m[0].matchAll(/<w:tr[ >][\s\S]*?<\/w:tr>/g)].map(f => {
      return [...f[0].matchAll(/<w:tc>[\s\S]*?<\/w:tc>/g)].map(c => {
        const txt = [...c[0].matchAll(/<w:t(?:\s[^>]*)?>([\s\S]*?)<\/w:t>/g)].map(x => x[1]).join("");
        return norm(txt.replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&amp;/g, "&").replace(/&quot;/g, '"').replace(/&apos;/g, "'"));
      });
    });
    return filas;
  });
}

let globalOk = true;
for (const t of temas) {
  const mdFile = path.join(dir, `fichas_tema${t}.md`);
  const xmlFile = path.join(dir, "word", "_x", `t${t}`, "word", "document.xml");
  if (!fs.existsSync(xmlFile)) { console.log(`T${t}: SIN DOCX EXTRAIDO (${xmlFile})`); globalOk = false; continue; }
  const fichas = parseMd(mdFile);
  const paras = parseDocx(xmlFile).map(norm);
  const joined = paras.join("\n");
  let okTit = 0, okCampo = 0, faltan = [];
  for (const f of fichas) {
    const tit = `${f.n}. ${f.titulo}`;
    if (paras.includes(norm(tit))) okTit++; else faltan.push(`T${t} ficha ${f.n} titulo`);
    for (const c of campos) {
      const val = f.campos[c];
      if (val === undefined) { faltan.push(`T${t} ficha ${f.n} campo ausente en md: ${c}`); continue; }
      const objetivo = norm(`${c}: ${val}`);
      if (joined.includes(objetivo)) okCampo++;
      else if (joined.includes(norm(val)) && norm(val).length > 40) okCampo++;
      else faltan.push(`T${t} ficha ${f.n} campo ${c}`);
    }
  }
  const tablas = (fs.readFileSync(xmlFile, "utf8").match(/<w:tbl>/g) || []).length;
  const heads = (fs.readFileSync(xmlFile, "utf8").match(/w:val="Heading(\d)"/g) || []).length;

  // comparar fila a fila la tabla de formatos (25 articulos)
  const esperado = tablaFormatosMd(mdFile);
  const mats = tablasDocx(xmlFile);
  const tformatos = mats[mats.length - 1] || [];
  let okFilas = 0;
  const difFila = [];
  for (const fila of esperado) {
    const hallada = tformatos.some(f => f[0] === fila[0] && norm(f.join(" ")) === norm(fila.join(" ")));
    if (hallada) okFilas++; else difFila.push(fila[0]);
  }
  const tablaOk = esperado.length === 25 && okFilas === 25 && tformatos.length === 26;

  const pass = okTit === fichas.length && okCampo === fichas.length * campos.length &&
    faltan.length === 0 && tablas === 2 && tablaOk;
  if (!pass) globalOk = false;
  console.log(`T${t}: fichas=${fichas.length} titulos_ok=${okTit}/${fichas.length} campos_ok=${okCampo}/${fichas.length * campos.length} tabla_formatos=${okFilas}/${esperado.length} filas_docx=${tformatos.length} tablas=${tablas} headings=${heads} => ${pass ? "PASS" : "FAIL"}`);
  if (difFila.length) console.log("   FILAS DISTINTAS: " + difFila.slice(0, 8).join(","));
  if (faltan.length) console.log("   FALTAN: " + faltan.slice(0, 12).join(" | ") + (faltan.length > 12 ? ` ...(+${faltan.length - 12})` : ""));
}
console.log(globalOk ? "DOCX GLOBAL: PASS (contenido identico al md en los 4 temas)" : "DOCX GLOBAL: FAIL");
