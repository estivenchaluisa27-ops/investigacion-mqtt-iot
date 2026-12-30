import fs from "node:fs";
import path from "node:path";
const base = path.join(import.meta.dirname, "datos");
for (const t of [1, 2, 3, 4]) {
  const recs = JSON.parse(fs.readFileSync(path.join(base, `tema${t}.json`), "utf8"));
  const oa = JSON.parse(fs.readFileSync(path.join(base, `oa_tema${t}.json`), "utf8"));
  const map = new Map(oa.map(o => [o.doi, o]));
  const out = recs.map(r => {
    const o = map.get(r.doi_pedido) || {};
    return {
      n: r.n, doi: r.doi_pedido, titulo: r.titulo, autores: r.autores, anio: r.anio,
      revista: r.revista, citas: r.citas, abstract: r.abstract,
      oa: { is_oa: o.is_oa, status: o.oa_status, landing: o.landing, pdf: o.pdf, license: o.license }
    };
  });
  fs.writeFileSync(path.join(base, `fichas_tema${t}.json`), JSON.stringify(out, null, 1), "utf8");
  const cortos = out.filter(x => (x.abstract || "").length < 500).length;
  console.log(`tema ${t}: 25 combinados, abstracts<500chars=${cortos}, sin abstract=${out.filter(x => !x.abstract).length}`);
}
