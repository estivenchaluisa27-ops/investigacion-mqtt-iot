import fs from "node:fs";
import path from "node:path";

const dir = import.meta.dirname;

// editorial (OpenAlex host_organization) -> estilo del medio y artefactos con que se construye.
// El estilo NO viene declarado en el abstract: se deriva de la editorial y de su guia
// de estilo publicada. Donde no existe guia propia se declara en el propio campo.
const MAPA = [
  { re: /^Institute of Electrical and Electronics Engineers|^IEEE /i,
    estilo: "IEEE (numérico)", corto: "IEEE (numérico)", familia: "numérica", clase: "IEEEtran", biblatex: "ieee", bst: "IEEEtran", csl: "ieee.csl" },
  { re: /^Elsevier/i,
    estilo: "Elsevier (numérico; algunas revistas usan Harvard)", corto: "Elsevier (numérico/Harvard)", familia: "numérica", clase: "elsarticle", biblatex: "numeric", bst: "elsarticle-num", csl: "elsevier-harvard.csl" },
  { re: /^Multidisciplinary Digital Publishing Institute/i,
    estilo: "MDPI (numérico, base ACS)", corto: "MDPI/ACS (numérico)", familia: "numérica", clase: "mdpi", biblatex: "chem-acs", bst: "mdpi", csl: "mdpi.csl" },
  { re: /^Nature Portfolio|^Springer Nature/i,
    estilo: "Springer Nature (autor-año; Vancouver en títulos biomédicos)", corto: "Springer Nature (autor-año)", familia: "autor-año", clase: "sn-jnl", biblatex: "authoryear", bst: "sn-mathphys", csl: "springer-basic-author-date.csl" },
  { re: /^Taylor & Francis/i,
    estilo: "Taylor & Francis (Chicago autor-año)", corto: "Taylor & Francis (Chicago)", familia: "autor-año", clase: "interactclas", biblatex: "chicago-authoryear", bst: "tfcad", csl: "chicago-author-date.csl" },
  { re: /^Association for Computing Machinery/i,
    estilo: "ACM Reference Format (numérico)", corto: "ACM Reference Format", familia: "numérica", clase: "acmart", biblatex: "acm", bst: "ACM-Reference-Format", csl: "acm-sig-proceedings.csl" },
  { re: /^Public Library of Science/i,
    estilo: "Vancouver/ICMJE (numérico)", corto: "Vancouver/ICMJE", familia: "numérica", clase: "plos2015", biblatex: "vancouver", bst: "vancouver", csl: "vancouver.csl" },
  { re: /^American Institute of Physics/i,
    estilo: "AIP (numérico)", corto: "AIP (numérico)", familia: "numérica", clase: "aipproc", biblatex: "numeric", bst: "aipnum4-1", csl: "aproximado (sin CSL oficial)" },
  { re: /^American Physical Society/i,
    estilo: "APS/REVTeX (numérico)", corto: "APS/REVTeX", familia: "numérica", clase: "revtex4-2", biblatex: "phys", bst: "apsrev4-2", csl: "aproximado (sin CSL oficial)" },
  { re: /^American Association for the Advancement of Science/i,
    estilo: "Science/AAAS (numérico)", corto: "Science/AAAS", familia: "numérica", clase: "scifile", biblatex: "numeric", bst: "science", csl: "science.csl" },
  { re: /^Wiley/i,
    estilo: "Wiley (autor-año, base APA)", corto: "Wiley (APA-like)", familia: "autor-año", clase: "wiley-article", biblatex: "apa", bst: "apalike", csl: "apa.csl" },
  { re: /^De Gruyter/i,
    estilo: "De Gruyter (autor-año)", corto: "De Gruyter (autor-año)", familia: "autor-año", clase: "article (estándar)", biblatex: "authoryear", bst: "authoryear", csl: "aproximado (sin CSL oficial)" },
  { re: /^Sociedad Brasileira de Telecomunicacoes/i,
    estilo: "SBMO/JMic (numérico)", corto: "SBMO/JMic (numérico)", familia: "numérica", clase: "article (estándar)", biblatex: "numeric", bst: "plain", csl: "aproximado (sin CSL oficial)" },
  { re: /^Norwegian University of Science and Technology|^California Institute of Technology|^European Organization for Nuclear Research|^Link.ping University/i,
    estilo: "repositorio institucional (sin guía de estilo propia)", corto: "repositorio (sin guía propia)", familia: "repositorio", clase: "article (estándar)", biblatex: "numeric", bst: "plain", csl: "no aplica" },
];

const clasificar = (ed) => {
  const e = (ed || "").trim();
  if (!e) return { estilo: "sin editorial declarada en OpenAlex", corto: "sin editorial declarada", familia: "n/d", clase: "article (estándar)", biblatex: "numeric", bst: "plain", csl: "no aplica" };
  for (const m of MAPA) if (m.re.test(e)) return m;
  return { estilo: "estilo del medio (sin guía identificada)", corto: "sin guía identificada", familia: "n/d", clase: "article (estándar)", biblatex: "numeric", bst: "plain", csl: "no aplica" };
};

function tiposBib(archivo) {
  const txt = fs.readFileSync(archivo, "utf8");
  const out = new Map();
  const re = /@(\w+)\{([^,]+),([\s\S]*?)\n\}/g;
  let m;
  while ((m = re.exec(txt)) !== null) {
    const tipo = m[1].toLowerCase();
    const doi = (m[3].match(/doi\s*=\s*\{([^}]+)\}/i) || [])[1] || "";
    const clave = doi.toLowerCase().replace(/^https?:\/\/(dx\.)?doi\.org\//, "").trim();
    if (clave) out.set(clave, tipo);
  }
  return out;
}

const dist = {};
for (const t of [1, 2, 3, 4]) {
  const datos = JSON.parse(fs.readFileSync(path.join(dir, "datos", `tema${t}.json`), "utf8"));
  const tipos = tiposBib(path.join(dir, `referencias_tema${t}.bib`));
  const mdPath = path.join(dir, `fichas_tema${t}.md`);
  let md = fs.readFileSync(mdPath, "utf8").replace(/\r\n/g, "\n");

  // 1. quitar el bloque de tabla de formatos si ya existia (idempotente)
  md = md.replace(/\n## Formatos de los 25 artículos[\s\S]*$/, "\n");

  const lineas = md.split("\n");
  const salida = [];
  const filas = [];
  let n = 0, insertados = 0;

  for (const l of lineas) {
    const h2 = l.match(/^## (\d+)\. /);
    if (h2) n = +h2[1];
    if (/^- \*\*Formato de la fuente:\*\*/.test(l)) continue;
    salida.push(l);
    if (/^- \*\*Acceso:\*\*/.test(l)) {
      const r = datos.find(x => x.n === n) || {};
      const cl = clasificar(r.editorial);
      const doi = (r.doi || "").replace(/^https?:\/\/(dx\.)?doi\.org\//, "").toLowerCase();
      const tipo = tipos.get(doi) || "article";
      salida.push(`- **Formato de la fuente:** Editorial ${r.editorial || "no indicada"} · estilo ${cl.estilo} · familia ${cl.familia} · clase LaTeX ${cl.clase} · biblatex ${cl.biblatex} · BibTeX ${cl.bst} · CSL ${cl.csl} · entrada @${tipo}`);
      filas.push({ n, estilo: cl.corto || cl.estilo, clase: cl.clase, biblio: `biblatex ${cl.biblatex} · ${cl.bst}.bst · ${cl.csl}` });
      insertados++;
      const k = `${cl.estilo} | ${cl.clase}`;
      dist[k] = (dist[k] || 0) + 1;
    }
  }

  // 2. tabla de formatos, una fila por articulo
  const tabla = ["", "## Formatos de los 25 artículos", "",
    "Una fila por artículo: estilo de citación del medio y artefactos con que se construye. Los casos marcados como aproximados no tienen CSL oficial.",
    "",
    "| N | Estilo del medio | Clase LaTeX | Biblio / CSL |",
    "|---|---|---|---|",
    ...filas.sort((a, b) => a.n - b.n).map(f => `| ${f.n} | ${f.estilo} | ${f.clase} | ${f.biblio} |`),
    ""];
  fs.writeFileSync(mdPath, salida.join("\n").replace(/\s+$/, "") + "\n" + tabla.join("\n"), "utf8");
  console.log(`tema ${t}: campo en ${insertados} fichas, tabla con ${filas.length} filas`);
}

console.log("\nDistribucion de estilos:");
for (const [k, v] of Object.entries(dist).sort((a, b) => b[1] - a[1])) console.log(`  ${v}\t${k}`);
