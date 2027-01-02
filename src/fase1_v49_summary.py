"""Enmienda 49: resumen JSON/tabla de FP32 (paridad) y coste INT8."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOARD = ROOT / "out" / "fase1_v49_board"
FW32 = ROOT / "out" / "fase1_v49_fp32"
FW8 = ROOT / "out" / "fase1_v48_int8"


def main() -> int:
    out = {"configs": {}, "notes": {
        "int8_status": "sin paridad, solo referencia de coste",
        "latency_scope": "solo infer_score_scaled; sin extraccion de features ni escalado raw",
        "energy_status": "[[POR MEDIR]] sin INA219 conectado; firmware y marcadores listos",
        "board": "ESP32-S3 N16R8 COM3, ESP-IDF v6.1.1, TFLM AE12",
    }}
    for model in ("fedavg_s45", "local_s42_n0"):
        fp = json.loads((FW32 / f"{model}_fp32_parity.json").read_text(encoding="utf-8"))
        out["configs"][f"{model}_host_fp32_parity"] = {
            "tflite_bytes": fp["tflite_bytes"], "tau": fp["tau"],
            "parity_b": fp["parity_b"], "pass": fp["parity_b"]["pass"],
        }
        i8 = json.loads((FW8 / f"{model}_parity.json").read_text(encoding="utf-8"))
        out["configs"][f"{model}_int8_previous"] = {
            "status": "sin paridad, solo referencia de coste",
            "parity_b": i8["parity_b"], "pass_previous": i8["parity_b"]["pass"],
        }
        for dtype in ("fp32", "int8"):
            cfg = BOARD / f"{model}_{dtype}"
            m = json.loads((cfg / "metrics.json").read_text(encoding="utf-8"))
            entry = {
                "status": m["status"],
                "flash_app_bin_bytes": m["flash"].get("app_bin_bytes"),
                "flash_partition_free_bytes": m["flash"].get("partition_free_bytes"),
                "tflite_bytes": m["flash"].get("tflite_bytes"),
                "arena_used_bytes": m["resource"]["arena_used_bytes"],
                "arena_reserved_bytes": m["resource"]["arena_reserved_bytes"],
                "heap_free_pre_bytes": m["resource"]["heap_free_pre_bytes"],
                "heap_free_post_bytes": m["resource"]["heap_free_post_bytes"],
                "heap_init_delta_bytes": m["resource"]["heap_init_delta_bytes"],
                "sram_heap_peak_used_bytes": m["resource"]["sram_heap_peak_used_bytes"],
                "sram_model_arena_plus_heap_bytes": m["resource"]["sram_model_arena_plus_heap_bytes"],
                "stack_hwm_bytes_reported": m["resource"]["stack_hwm_bytes_reported"],
                "wifi": m["resource"]["wifi"],
                "latency_n": m["latency"]["n_total"],
                "latency_p50_us": m["latency"]["p50_us"],
                "latency_p95_us": m["latency"]["p95_us"],
                "latency_mean_us": m["latency"]["mean_us"],
                "energy_reps": len(m["energy_markers"]["reps"]),
                "energy_work_n": [e.get("duration_us") for e in m["energy_markers"]["reps"]],
                "golden_rc": m["resource"]["golden"].get("rc"),
                "golden_score": m["resource"]["golden"].get("score"),
                "golden_expected": m["resource"]["golden"].get("expected"),
            }
            if dtype == "fp32":
                bp = json.loads((cfg / "board_parity.json").read_text(encoding="utf-8"))
                entry["board_parity"] = bp
            else:
                entry["board_parity"] = "no medida: INT8 sin paridad, solo referencia de coste"
            out["configs"][f"{model}_{dtype}_board"] = entry
    (BOARD / "summary.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    for k, v in out["configs"].items():
        if k.endswith("_board"):
            print(k, v["flash_app_bin_bytes"], v["arena_used_bytes"],
                  v["sram_heap_peak_used_bytes"], v["latency_p50_us"],
                  v["latency_p95_us"], v["latency_n"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
