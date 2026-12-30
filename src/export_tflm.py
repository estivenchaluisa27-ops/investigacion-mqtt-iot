"""Exporta models/AE_MQTT_int8.tflite como array C para TFLM."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "models" / "AE_MQTT_int8.tflite"
DST_C = ROOT / "firmware" / "main" / "model_data.c"
DST_H = ROOT / "firmware" / "main" / "model_data.h"
NAME = "g_ae_mqtt_int8_tflite"


def main() -> int:
    data = SRC.read_bytes()
    lines = [
        "/* Generado por src/export_tflm.py desde models/AE_MQTT_int8.tflite */",
        "#include <stddef.h>",
        "",
        f"const unsigned char {NAME}[] = {{",
    ]
    for i in range(0, len(data), 16):
        chunk = data[i:i + 16]
        lines.append("  " + ", ".join(f"0x{b:02x}" for b in chunk) + ",")
    lines += [
        "};",
        f"const unsigned int {NAME}_len = (unsigned int)sizeof({NAME});",
        "",
    ]
    DST_C.write_text("\n".join(lines), encoding="utf-8")
    DST_H.write_text(
        "#pragma once\n"
        f"extern const unsigned char {NAME}[];\n"
        f"extern const unsigned int {NAME}_len;\n",
        encoding="utf-8",
    )
    print(f"{DST_C}: {len(data)} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
