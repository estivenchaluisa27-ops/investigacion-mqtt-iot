import fs from "node:fs";
import path from "node:path";
const base = path.join(import.meta.dirname, "datos");
const file = path.join(base, "tema1.json");
const out = JSON.parse(fs.readFileSync(file, "utf8"));
const sleep = ms => new Promise(r => setTimeout(r, ms));
function abstractFromInv(inv) {
  if (!inv) return "";
  const pairs = [];
  for (const [word, positions] of Object.entries(inv)) for (const p of positions) pairs.push([p, word]);
  pairs.sort((a, b) => a[0] - b[0]);
  return pairs.map(x => x[1]).join(" ");
}
for (const rec of out) {
  if (rec.abstract && rec.abstract.length >= 80 && !rec.error) continue;
  for (let attempt = 1; attempt <= 4; attempt++) {
    try {
      const url = `https://api.openalex.org/works/doi:${rec.doi_pedido}?mailto=research@example.org`;
      const res = await fetch(url);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const w = await res.json();
      rec.titulo = w.title || "";
      rec.autores = (w.authorships || []).map(a => a.author?.display_name).filter(Boolean);
      rec.anio = w.publication_year || 0;
      rec.revista = w.primary_location?.source?.display_name || "";
      rec.editorial = w.primary_location?.source?.host_organization_name || "";
      rec.doi = w.doi || "";
      rec.citas = w.cited_by_count || 0;
      rec.abstract = abstractFromInv(w.abstract_inverted_index);
      rec.error = "";
      console.log(`ok n=${rec.n} ${rec.titulo.slice(0, 60)}`);
      break;
    } catch (e) {
      rec.error = String(e.message || e);
      console.log(`retry n=${rec.n} intento ${attempt}: ${rec.error}`);
      await sleep(1000 * attempt);
    }
  }
}
fs.writeFileSync(file, JSON.stringify(out, null, 1), "utf8");
console.log("pendientes:", out.filter(r => !r.abstract || r.abstract.length < 80).length);
