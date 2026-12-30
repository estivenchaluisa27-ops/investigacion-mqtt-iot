import fs from "node:fs";
import path from "node:path";
const dir = import.meta.dirname;
const ET = ["Autores","Fecha","Objetivo","Metodología","Datos","Conclusión","Revista/Fuente","DOI","Introducción del artículo","Resumen ampliado","Conexión con el tema","Enlace","Acceso","Formato de la fuente"];
const dec = s => s.replace(/&lt;/g,"<").replace(/&gt;/g,">").replace(/&amp;/g,"&").replace(/&quot;/g,'"').replace(/&apos;/g,"'");
for (const t of [1,2,3,4]) {
  const xml = fs.readFileSync(path.join(dir,"word","_x",`t${t}`,"word","document.xml"),"utf8");
  const paras = [...xml.matchAll(/<w:p[ >][\s\S]*?<\/w:p>/g)].map(m=>m[0]);
  let boldEt = 0, boldExtra = [], pCampo = 0, totalBold = 0;
  for (const p of paras) {
    const runs = [...p.matchAll(/<w:r[ >][\s\S]*?<\/w:r>/g)].map(m=>m[0]);
    const full = dec(runs.map(r=>[...r.matchAll(/<w:t(?:\s[^>]*)?>([\s\S]*?)<\/w:t>/g)].map(x=>x[1]).join("")).join(""));
    if (/w:pStyle w:val="Campo"/.test(p)) pCampo++;
    for (const r of runs) {
      const isB = /<w:b\/>/.test(r);
      if (!isB) continue;
      totalBold++;
      const txt = dec([...r.matchAll(/<w:t(?:\s[^>]*)?>([\s\S]*?)<\/w:t>/g)].map(x=>x[1]).join(""));
      if (!txt) continue;
      if (ET.some(e => txt === e + ":")) boldEt++;
      else boldExtra.push(txt.slice(0,70));
    }
  }
  console.log(`T${t}: parrafos_campo=${pCampo} runs_negrita_con_texto=${totalBold} etiquetas_ok=${boldEt} extra=${boldExtra.length}`);
  if (boldExtra.length) console.log("   extra: " + boldExtra.slice(0,8).map(s=>JSON.stringify(s)).join(" | "));
}
