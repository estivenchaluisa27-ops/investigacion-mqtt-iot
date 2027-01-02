"""Enmienda 49: calculo de energia INA219 con reposo restado (listo para usar).

Entradas:
- --ina-csv: muestras del INA219 con columnas: time_s,current_ma,voltage_v
  (o time,current_mA,voltage_V) en la misma base de tiempo que --markers-csv.
- --markers-csv: eventos del firmware con columnas event,rep,time_s, donde
  event es ENERGY_IDLE_START, ENERGY_IDLE_END, ENERGY_WORK_START,
  ENERGY_WORK_END; n_inferencias se toma de --n (por defecto 1000) o de la
  columna n de ENERGY_WORK_START si existe.
- --out-json: salida con energia por repeticion y resumen.

Formula (reposo restado):
  P_idle = mean(I_idle * V_idle) en la ventana IDLE de cada repeticion
  P_work = mean(I_work * V_work) en la ventana WORK de cada repeticion
  E_net_rep = (P_work - P_idle) * duracion_work
  E_net_por_inferencia = E_net_rep / n
Las ventanas WORK excluyen el marcador UART de inicio/fin; el consumo de
impresion de marcadores queda en IDLE/WORK fuera de los limites capturados.
Sin INA219 conectado no hay CSV y la energia queda [[POR MEDIR]].
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def compute(ina_csv: Path, markers_csv: Path, n_default: int = 1000) -> dict:
    ina = pd.read_csv(ina_csv)
    col_map = {c.lower(): c for c in ina.columns}
    tcol = col_map.get("time_s") or col_map.get("time")
    icol = col_map.get("current_ma") or col_map.get("current_ma")
    vcol = col_map.get("voltage_v") or col_map.get("voltage_v")
    if icol is None:
        for c in ina.columns:
            if "current" in c.lower():
                icol = c
                break
    if vcol is None:
        for c in ina.columns:
            if "volt" in c.lower():
                vcol = c
                break
    if tcol is None or icol is None or vcol is None:
        raise ValueError(f"columnas INA219 no reconocidas: {list(ina.columns)}")
    ina = ina[[tcol, icol, vcol]].rename(
        columns={tcol: "time_s", icol: "current_ma", vcol: "voltage_v"}).sort_values("time_s")
    mk = pd.read_csv(markers_csv)
    mk.columns = [c.strip().lower() for c in mk.columns]
    if "event" not in mk or "rep" not in mk or "time_s" not in mk:
        raise ValueError("markers csv requiere event,rep,time_s")
    mk["event"] = mk["event"].astype(str).str.strip()
    mk["rep"] = mk["rep"].astype(int)
    reps = sorted(set(mk["rep"]))
    out_rows = []
    for rep in reps:
        r = mk[mk["rep"] == rep]
        ev = {e: float(r.loc[r["event"] == e, "time_s"].iloc[0])
              for e in ("ENERGY_IDLE_START", "ENERGY_IDLE_END",
                        "ENERGY_WORK_START", "ENERGY_WORK_END")
              if (r["event"] == e).any()}
        if len(ev) != 4:
            continue
        n = n_default
        if "n" in r.columns:
            vals = r.loc[r["event"] == "ENERGY_WORK_START", "n"].dropna()
            if len(vals):
                n = int(float(vals.iloc[0]))
        idle = ina[(ina["time_s"] >= ev["ENERGY_IDLE_START"]) & (ina["time_s"] <= ev["ENERGY_IDLE_END"])]
        work = ina[(ina["time_s"] >= ev["ENERGY_WORK_START"]) & (ina["time_s"] <= ev["ENERGY_WORK_END"])]
        if len(idle) == 0 or len(work) == 0:
            raise ValueError(f"rep {rep}: sin muestras INA219 en ventanas")
        p_idle = float((idle["current_ma"] * idle["voltage_v"] / 1000.0).mean())  # W
        p_work = float((work["current_ma"] * work["voltage_v"] / 1000.0).mean())
        dur = ev["ENERGY_WORK_END"] - ev["ENERGY_WORK_START"]
        e_net = (p_work - p_idle) * dur
        out_rows.append({
            "rep": int(rep), "n_inferences": int(n),
            "idle_windows": int(len(idle)), "work_windows": int(len(work)),
            "p_idle_w": p_idle, "p_work_w": p_work,
            "p_net_w": p_work - p_idle,
            "work_duration_s": dur,
            "e_net_rep_j": e_net,
            "e_net_per_inference_j": e_net / n if n else None,
            "e_net_per_inference_uj": (e_net / n * 1e6) if n else None,
        })
    if not out_rows:
        raise ValueError("ninguna repeticion completa IDLE/WORK")
    df = pd.DataFrame(out_rows)
    return {
        "source": {"ina_csv": str(ina_csv), "markers_csv": str(markers_csv)},
        "method": "P_work y P_idle promediados por ventana; E_net=(P_work-P_idle)*t_work; reposo restado; entrega UART fuera de las ventanas",
        "reps": out_rows,
        "summary": {
            "n_reps": int(len(df)),
            "p_idle_w_mean": float(df["p_idle_w"].mean()),
            "p_work_w_mean": float(df["p_work_w"].mean()),
            "e_net_per_inference_uj_mean": float(df["e_net_per_inference_uj"].mean()),
            "e_net_per_inference_uj_sd": float(df["e_net_per_inference_uj"].std(ddof=1)) if len(df) > 1 else 0.0,
            "n_inferences_per_rep": [int(v) for v in df["n_inferences"]],
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ina-csv", type=Path)
    ap.add_argument("--markers-csv", type=Path)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out-json", type=Path, default=Path("out/fase1_v49_board/energy_ina.json"))
    args = ap.parse_args()
    if not args.ina_csv or not args.markers_csv:
        payload = {"status": "[[POR MEDIR]] sin INA219 conectado",
                   "usage": "pasar --ina-csv y --markers-csv con marcas ENERGY_* sincronizadas"}
        args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(payload, ensure_ascii=False))
        return 0
    res = compute(args.ina_csv, args.markers_csv, args.n)
    args.out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res["summary"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
