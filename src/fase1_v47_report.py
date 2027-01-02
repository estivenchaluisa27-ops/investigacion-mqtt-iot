"""Enmienda 47: reporte tabular del estudio FL (PRELIMINAR).

Lee `out/fase1_v47_fl/results.json`, `per_seed_rows.csv` y `tau_k.csv` y
escribe `docs/FASE1_V47_RESULTADO.md` con:
- verificaciones de conteo (semillas, clientes, NaN);
- cobertura primaria y FA/h por particion y metodo (media de semillas y sd);
- Delta FedAvg - local con IC95, veredicto, Delta por semilla y por celda;
- brazo secundario (FedAvg con escalador local, solo K=5 no-IID);
- tau_k p95 descriptivo y alarmas soportadas.
No entrena ni puntua nada.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "fase1_v47_fl"
DOC = ROOT / "docs" / "FASE1_V47_RESULTADO.md"
PRIMARY_CELLS = ("flood|L0", "flood|L1", "flood|L2",
                 "compromised|L0", "compromised|L1",
                 "subscribe|L0", "subscribe|L1", "subscribe|L2")
NULL_CELL = "compromised|L2"


def fmt(x, nd=4):
    if x is None:
        return "-"
    return f"{x:.{nd}f}"


def pct(x, nd=2):
    return f"{100.0 * x:.{nd}f} %"


def main() -> None:
    res = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    ps = pd.read_csv(OUT / "per_seed_rows.csv")
    tau = pd.read_csv(OUT / "tau_k.csv")
    lines: list[str] = []
    add = lines.append

    add("# Enmienda 47 — Resultado del estudio FL (PRELIMINAR)")
    add("")
    add("**Estado: PRELIMINAR** (datos ya vistos; diseno derivado de "
        "`conf42_ben_a/b/c`; no confirmatorio). AE solo, sin regla de topicos.")
    add("")
    add("## Verificaciones de conteo")
    add("")
    seeds = sorted(int(s) for s in ps["seed"].unique())
    checks = {
        "semillas": len(seeds),
        "semillas_lista": seeds,
        "particiones": sorted(ps["partition"].unique().tolist()),
        "metodos": sorted(ps["method"].unique().tolist()),
        "nan_valor": int(ps["value"].isna().sum()),
        "filas_por_semilla_particion_metodo_metric": (
            ps.groupby(["partition", "seed", "method", "metric"])["value"]
            .size().agg(["min", "max"]).to_dict()),
        "ataque_clientes": int(ps[ps["metric"] == "coverage"]["client_id"].nunique()),
        "benigno_clientes": int(ps[ps["metric"] == "fa_rate"]["client_id"].nunique()),
        "tau_k_filas": int(len(tau)),
    }
    for k, v in checks.items():
        add(f"- {k}: {v}")
    add("")

    for pname in sorted(res["partitions"].keys()):
        entry = res["partitions"][pname]
        add(f"## Particion {pname}")
        add("")
        add("### Metodos (medias sobre semillas)")
        add("")
        add("| Metodo | Cobertura primaria (80 clientes) media ± sd | FA/h agrupada (`conf42_ben_b`) media ± sd |")
        add("|---|---|---|")
        for m, v in entry["methods"].items():
            cs = list(v["coverage_primary_by_seed"].values())
            fs = list(v["fah_pooled_by_seed"].values())
            add(f"| {m} | {pct(np.mean(cs))} ± {pct(np.std(cs, ddof=1))} | "
                f"{fmt(np.mean(fs), 3)} ± {fmt(np.std(fs, ddof=1), 3)} |")
        add("")
        for label, key in (("Primario", "primary"),
                           ("Secundario brazo escalador local (FedAvg con escalador local)",
                            "secondary_local_scaler")):
            if key not in entry:
                continue
            d = entry[key]
            c = d["coverage_primary"]
            f = d["fah_primary"]
            add(f"### {label}: Delta = FedAvg - local ({pname})")
            add("")
            add(f"- Veredicto: **{d['verdict']}**")
            add(f"- Delta cobertura primaria: **{c['estimate']:+.2f} pp** "
                f"(IC95 {c['ci_lo']:+.2f} a {c['ci_hi']:+.2f}; "
                f"{c['n_clients']} clientes, {c['n_cells']} celdas, B={c['bootstrap']}, "
                f"semilla {c['seed']})")
            add(f"- Delta FA/h (ponderado por horas): **{f['estimate']:+.3f} FA/h** "
                f"(IC95 {f['ci_lo']:+.3f} a {f['ci_hi']:+.3f}; {f['n_clients']} clientes "
                f"benignos, {f['hours']:.2f} h)")
            add(f"- Delta FA/h sin ponderar: {d['delta_fah_unweighted_mean']:+.3f} FA/h")
            add("")
            add("Delta por semilla:")
            add("")
            add("| Semilla | Delta cob (pp) | Delta FA/h |")
            add("|---|---|---|")
            for s in sorted(d["delta_coverage_by_seed"].keys(), key=int):
                add(f"| {s} | {d['delta_coverage_by_seed'][s]:+.2f} | "
                    f"{d['delta_fah_by_seed'][s]:+.3f} |")
            add("")
            add("Delta por celda (familia|variante):")
            add("")
            add("| Celda | n | Delta cob (pp) |")
            add("|---|---|---|")
            for cell, v in d["delta_coverage_by_cell"].items():
                if key == "primary" and cell == NULL_CELL:
                    continue
                add(f"| {cell} | {v['n']} | {v['mean_delta']:+.2f} |")
            add("")
        if "secondary_by_cell" in entry:
            add("Control nulo `compromised|L2` (fuera de cobertura primaria; Delta cob):")
            add("")
            for cell, v in entry["secondary_by_cell"].items():
                if cell == NULL_CELL:
                    add(f"- {cell}: n={v['n']}, Delta = {v['mean']:+.2f} pp")
            add("")
        tk = tau[tau["partition"] == pname]
        add("### tau_k (0.8 FA/h tie-aware en C_k) y p95 descriptivo")
        add("")
        add("| Metodo | Semilla | Nodo | tau 0.8 FA/h | p95 | Alarmas soportadas |")
        add("|---|---|---|---|---|---|")
        for r in tk[tk["method"] == "local"].sort_values(["seed", "node"]).itertuples():
            add(f"| {r.method} | {r.seed} | {r.node} | {r.tau_tie_0p8:.6g} | "
                f"{r.tau_p95:.6g} | {r.alarms_supported} |")
        add("")
        tkf = tk[tk["method"] == "fedavg"]
        add("FedAvg (resumen por nodo, media ± sd de tau sobre semillas):")
        add("")
        add("| Nodo | tau 0.8 FA/h media ± sd | p95 medio | Alarmas soportadas |")
        add("|---|---|---|---|")
        for k, g in tkf.groupby("node"):
            add(f"| {k} | {g['tau_tie_0p8'].mean():.6g} ± {g['tau_tie_0p8'].std(ddof=1):.3g} | "
                f"{g['tau_p95'].mean():.6g} | {int(round(g['alarms_supported'].mean()))} |")
        add("")

    add("## Reglas y limitaciones")
    add("")
    add("- Veredicto (Delta = FedAvg - local): FedAvg relevante si Delta cob >= +5 pp, "
        "IC95 inf > 0 y IC95 sup Delta FA/h <= +0.25; local relevante si Delta cob <= -5 pp, "
        "IC95 sup < 0 e IC95 inf Delta FA/h >= -0.25; equivalentes si IC95 cob dentro de "
        "[-5, +5] pp y IC95 FA/h dentro de [-0.25, +0.25]; resto no concluyente o compromiso.")
    add("- IC95: B=10 000, semilla 20270101. Cobertura: bootstrap estratificado por celda "
        "(8 celdas x 10 clientes). FA/h: bootstrap de clientes benignos ponderado por horas.")
    add("- El IC95 solo remuestrea clientes de prueba; no propaga la variabilidad entre "
        "semillas (se muestra Delta por semilla). El ruido entre semillas en FA/h es "
        "comparable al margen de 0.25 FA/h.")
    add("- `compromised|L2` es control nulo por diseno: fuera de la cobertura primaria, "
        "reportado aparte. p95 solo descriptivo.")
    add("- Datos ya vistos -> preliminar, no confirmatorio. Sin point-adjust.")
    DOC.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("escrito:", DOC)


if __name__ == "__main__":
    main()
