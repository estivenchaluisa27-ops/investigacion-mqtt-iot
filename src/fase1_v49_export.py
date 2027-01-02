"""Enmienda 49: exporta modelo TFLite (FP32 o INT8) + config a firmware AE12."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FW = ROOT / "firmware" / "main"
DEPLOY = ROOT / "out" / "fase1_v48_deploy"
FW32 = ROOT / "out" / "fase1_v49_fp32"
FW8 = ROOT / "out" / "fase1_v48_int8"
BOARD = ROOT / "out" / "fase1_v49_board"
SYMBOL = "g_ae_mqtt_int8_tflite"


def _flt(v: float) -> str:
    s = f"{float(v):.9g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s + "f"


def _fmt_array(vals) -> str:
    return ", ".join(_flt(v) for v in vals)


def generate(model: str, dtype: str) -> Path:
    cfg = BOARD / f"{model}_{dtype}"
    cfg.mkdir(parents=True, exist_ok=True)
    sc = json.loads((DEPLOY / "scalers" / f"{model}_scaler.json").read_text(encoding="utf-8"))
    mean, scale = sc["mean_array"], sc["scale_array"]
    if dtype == "fp32":
        tflite_path = FW32 / f"{model}_fp32.tflite"
        par = json.loads((FW32 / f"{model}_fp32_parity.json").read_text(encoding="utf-8"))
        tau = float(par["tau"]["tau_tflite_tie_0p8"])
        golden = par["golden_first_test"]
        gx, gs = golden["input_scaled"], float(golden["score_tflite_fp32"])
        is_int8 = 0
        in_scale = in_zp = out_scale = out_zp = 0.0
    elif dtype == "int8":
        tflite_path = FW8 / f"{model}.tflite"
        par = json.loads((FW8 / f"{model}_parity.json").read_text(encoding="utf-8"))
        tau = float(par["tau"]["tau_int8_tie_0p8"])
        golden = par["golden"]
        gx, gs = golden["input_scaled"], float(golden["score_int8"])
        is_int8 = 1
        in_scale, in_zp = par["tflite_io"]["input_quantization"]
        out_scale, out_zp = par["tflite_io"]["output_quantization"]
    else:
        raise ValueError(dtype)
    data = Path(tflite_path).read_bytes()
    lines = [f"/* Generado por src/fase1_v49_export.py desde {tflite_path.as_posix()} */",
             "#include <stddef.h>", "", f"const unsigned char {SYMBOL}[] = {{"]
    for i in range(0, len(data), 16):
        lines.append("  " + ", ".join(f"0x{b:02x}" for b in data[i:i + 16]) + ",")
    lines += ["};", f"const unsigned int {SYMBOL}_len = (unsigned int)sizeof({SYMBOL});", ""]
    (FW / "model_data.c").write_text("\n".join(lines), encoding="utf-8")
    (FW / "model_data.h").write_text(
        "#pragma once\n"
        f"extern const unsigned char {SYMBOL}[];\n"
        f"extern const unsigned int {SYMBOL}_len;\n", encoding="utf-8")
    name = f"{model}_{dtype}"
    cfg_h = [
        "#pragma once",
        f"#define MODEL_NAME \"{name}\"",
        f"#define MODEL_IS_INT8 {is_int8}",
        f"#define DEPLOY_THRESHOLD {tau:.9g}f",
        f"#define GOLDEN_EXPECTED_SCORE {gs:.9g}f",
        f"#define MODEL_IN_SCALE {float(in_scale):.9g}f",
        f"#define MODEL_IN_ZP {int(in_zp)}",
        f"#define MODEL_OUT_SCALE {float(out_scale):.9g}f",
        f"#define MODEL_OUT_ZP {int(out_zp)}",
        "static const float kMean[12] = {" + _fmt_array(mean) + "};",
        "static const float kScale[12] = {" + _fmt_array(scale) + "};",
        "static const float kGoldenScaled[12] = {" + _fmt_array(gx) + "};",
        "",
    ]
    txt = "\n".join(cfg_h)
    (FW / "model_config.h").write_text(txt, encoding="utf-8")
    (cfg / "model_config.h").write_text(txt, encoding="utf-8")
    for fn in ("model_data.c", "model_data.h", "model_config.h"):
        (cfg / fn).write_text((FW / fn).read_text(encoding="utf-8"), encoding="utf-8")
    meta = {
        "config": name, "model": model, "dtype": dtype, "is_int8": is_int8,
        "tflite_source": str(tflite_path), "tflite_bytes": len(data),
        "deploy_threshold": tau, "golden_expected_score": gs,
        "golden_scaled": [float(v) for v in gx],
        "weight_values_version": "Enmienda 48 reconstruidos; no reentrenados",
        "hidden_size": 12,
    }
    (cfg / "firmware_config.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                              encoding="utf-8")
    print(f"[export] {name}: tflite={len(data)} B tau={tau:.9g} expected={gs:.9g}")
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["fedavg_s45", "local_s42_n0"], required=True)
    ap.add_argument("--dtype", choices=["fp32", "int8"], required=True)
    args = ap.parse_args()
    generate(args.model, args.dtype)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
