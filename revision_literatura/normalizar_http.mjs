import fs from "node:fs";
import path from "node:path";
const dir = import.meta.dirname;
let cambios = 0;
for (const t of [1, 2, 3, 4]) {
  const f = path.join(dir, `fichas_tema${t}.md`);
  let md = fs.readFileSync(f, "utf8");
  const antes = (md.match(/http:\/\//g) || []).length;
  md = md.replace(/http:\/\/arxiv\.org/g, "https://arxiv.org");
  const despues = (md.match(/http:\/\//g) || []).length;
  if (antes !== despues) { fs.writeFileSync(f, md, "utf8"); cambios += antes - despues; }
  console.log(`tema ${t}: http_antes=${antes} http_despues=${despues}`);
}
console.log(`URLs normalizadas a https: ${cambios}`);
