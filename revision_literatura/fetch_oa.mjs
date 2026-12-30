import fs from "node:fs";
import path from "node:path";

const base = path.join(import.meta.dirname, "datos");
const sleep = ms => new Promise(r => setTimeout(r, ms));

for (const t of [1, 2, 3, 4]) {
  const recs = JSON.parse(fs.readFileSync(path.join(base, `tema${t}.json`), "utf8"));
  const out = [];
  for (const r of recs) {
    const doi = r.doi_pedido;
    const item = { n: r.n, doi, is_oa: false, oa_status: "closed", oa_url: "", landing: "", pdf: "", license: "", host: "", error: "" };
    try {
      const sel = "doi,open_access,best_oa_location,primary_location";
      const url = `https://api.openalex.org/works/doi:${doi}?select=${sel}&mailto=research@example.org`;
      const res = await fetch(url);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const w = await res.json();
      const oa = w.open_access || {};
      const best = w.best_oa_location || {};
      const prim = w.primary_location || {};
      item.is_oa = !!oa.is_oa;
      item.oa_status = oa.oa_status || "closed";
      item.oa_url = oa.oa_url || "";
      item.landing = best.landing_page_url || prim.landing_page_url || "";
      item.pdf = best.pdf_url || "";
      item.license = best.license || "";
      item.host = best.source?.display_name || prim.source?.display_name || "";
    } catch (e) {
      item.error = String(e.message || e);
    }
    out.push(item);
    await sleep(110);
  }
  fs.writeFileSync(path.join(base, `oa_tema${t}.json`), JSON.stringify(out, null, 1), "utf8");
  const oa = out.filter(x => x.is_oa).length;
  const pdf = out.filter(x => x.pdf).length;
  const stats = {};
  for (const x of out) stats[x.oa_status] = (stats[x.oa_status] || 0) + 1;
  console.log(`tema ${t}: OA=${oa}/25, con PDF=${pdf}/25, estados=${JSON.stringify(stats)}, errores=${out.filter(x => x.error).length}`);
}
