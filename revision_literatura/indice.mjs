import fs from "node:fs";
import path from "node:path";
const dir = import.meta.dirname;
const esc = v => `"${String(v ?? "").replace(/"/g, '""').replace(/\r?\n/g, " ")}"`;
const filas = [["tema", "n", "doi", "titulo", "anio", "autores", "revista", "citas"].join(",")];
for (const t of [1, 2, 3, 4]) {
  const d = JSON.parse(fs.readFileSync(path.join(dir, "datos", `tema${t}.json`), "utf8"));
  for (const r of d) {
    filas.push([t, r.n, esc(r.doi_pedido), esc(r.titulo), r.anio, esc(r.autores.join("; ")), esc(r.revista), r.citas].join(","));
  }
}
fs.writeFileSync(path.join(dir, "indice_doi.csv"), "\uFEFF" + filas.join("\r\n"), "utf8");
console.log("filas:", filas.length - 1);
