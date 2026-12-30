import fs from "node:fs";
import path from "node:path";
const dir = import.meta.dirname;
const campos = ["Autores","Fecha","Objetivo","Metodología","Datos","Conclusión","Revista/Fuente","DOI","Introducción del artículo","Resumen ampliado","Conexión con el tema","Enlace","Acceso","Formato de la fuente"];
let totalPdf = 0;
for (const t of [1,2,3,4]) {
  const md = fs.readFileSync(path.join(dir, `fichas_tema${t}.md`), "utf8");
  const heads = md.match(/^## \d+\./gm) || [];
  const nums = heads.map(x => parseInt(x.replace(/^## /, ""), 10));
  const seq = nums.length === 25 && nums.every((n,i) => n === i+1);
  const counts = {};
  for (const c of campos) {
    const esc = c.replace(/[/]/g, "\\/");
    counts[c] = (md.match(new RegExp(`^- \\*\\*${esc}:\\*\\*`, "gm")) || []).length;
  }
  const oa = JSON.parse(fs.readFileSync(path.join(dir, "datos", `oa_tema${t}.json`), "utf8"));
  const pdfEnOa = oa.filter(o => o.pdf).length;
  const pdfEnFichas = (md.match(/· PDF: https:\/\//g) || []).length;
  totalPdf += pdfEnFichas;
  const faltan = campos.filter(c => counts[c] !== 25).map(c => `${c}:${counts[c]}`);
  const mdResumen = md.split(/^## Formatos de los 25 artículos/m)[0];
  console.log(`T${t}: fichas=${heads.length} seq=${seq} tabla=${(mdResumen.match(/^\| \d+ \|/gm)||[]).length} tabla_formatos=${(md.match(/^\| \d+ \|/gm)||[]).length - (mdResumen.match(/^\| \d+ \|/gm)||[]).length} pdf_oa=${pdfEnOa} pdf_fichas=${pdfEnFichas} ${faltan.length ? "FALTAN " + faltan.join(",") : `${campos.length}/${campos.length} campos x25`}`);
}
console.log(`TOTAL pdf_enlazados=${totalPdf}`);
