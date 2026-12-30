import fs from "node:fs";
import path from "node:path";
const dir = import.meta.dirname;

const CAMPOS = ["Objetivo","Metodología","Datos","Conclusión","Introducción del artículo","Resumen ampliado","Conexión con el tema"];
// stopwords inequívocas: no son términos técnicos ni siglas
const EN = new Set("the of and with which from that this these those are was were is be been being for by as at on in to it its their they we our has have had not but or than then thus such can may also between within using used based however therefore more most both each other into during over under while where when who whom whose".split(" "));
const ES = new Set("el la los las un una unos unas de del al y o que en con por para se su sus es son fue fueron ha han hay como más pero entre durante sobre este esta estos estas aquel aquella ello ellos según donde cuando mientras también así puede pueden debe deben ser está están no ni lo le les".split(" "));

const norm = s => s.toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g,"").replace(/[^a-z0-9ñ\s]/g," ").replace(/\s+/g," ").trim();

let totalCampos = 0, enEspanol = 0, sospechosos = [];
const porTema = {};
for (const t of [1,2,3,4]) {
  const md = fs.readFileSync(path.join(dir, `fichas_tema${t}.md`), "utf8").replace(/\r\n/g,"\n");
  const fichas = [];
  let cur = null;
  for (const line of md.split("\n")) {
    const h2 = line.match(/^## (\d+)\. (.+)$/);
    if (h2) { cur = { n:+h2[1], campos:{} }; fichas.push(cur); continue; }
    const f = line.match(/^- \*\*(.+?):\*\* ?(.*)$/);
    if (f && cur) cur.campos[f[1]] = f[2];
  }
  let tOk = 0, tTot = 0;
  for (const f of fichas) {
    for (const c of CAMPOS) {
      const v = f.campos[c];
      if (!v) continue;
      totalCampos++; tTot++;
      const toks = norm(v).split(" ").filter(Boolean);
      let en = 0, es = 0;
      const hits = [];
      for (const w of toks) { if (EN.has(w)) { en++; hits.push(w); } else if (ES.has(w)) es++; }
      // ratio: palabras inglesas por cada 100 tokens
      const ratio = toks.length ? (en / toks.length) * 100 : 0;
      const ok = en <= 2 && ratio < 3;   // tolera 2 conectores sueltos
      if (ok) { enEspanol++; tOk++; } else {
        sospechosos.push({ t, n:f.n, campo:c, en, es, ratio:+ratio.toFixed(1), muestra:hits.slice(0,6).join(","), texto:v.slice(0,90) });
      }
    }
  }
  porTema[t] = { campos:tTot, espanol:tOk };
}
console.log("Campos analizados:", totalCampos, "| en espanol:", enEspanol, "| sospechosos:", sospechosos.length);
for (const [t,v] of Object.entries(porTema)) console.log(`  T${t}: ${v.espanol}/${v.campos} en espanol`);
if (sospechosos.length) {
  console.log("\nSospechosos (en>2 o ratio>=3):");
  for (const s of sospechosos.slice(0,20)) console.log(`  T${s.t} ficha ${s.n} ${s.campo}: en=${s.en} es=${s.es} ratio=${s.ratio}% [${s.muestra}] "${s.texto}"`);
}
