import fs from "node:fs";
import path from "node:path";

const dir = import.meta.dirname;
let total = 0;
for (const t of [1, 2, 3, 4]) {
  const f = path.join(dir, `fichas_tema${t}.md`);
  const lineas = fs.readFileSync(f, "utf8").replace(/\r\n/g, "\n").split("\n");
  const quedan = lineas.filter(l => !/^- \*\*(APA|IEEE):\*\*/.test(l));
  const quitadas = lineas.length - quedan.length;
  // compactar lineas en blanco duplicadas que deje el borrado
  const out = [];
  for (const l of quedan) {
    if (l.trim() === "" && out.length && out[out.length - 1].trim() === "") continue;
    out.push(l);
  }
  fs.writeFileSync(f, out.join("\n"), "utf8");
  console.log(`tema ${t}: lineas APA/IEEE eliminadas=${quitadas}`);
  total += quitadas;
}
console.log(`total eliminadas=${total} (esperado 200)`);
