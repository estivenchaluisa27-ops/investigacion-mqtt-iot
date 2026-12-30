# -*- coding: utf-8 -*-
"""Elimina de los .docx los parrafos de cita APA e IEEE (retirados a peticion del usuario).
No toca ningun otro parrafo.
"""
import sys
from pathlib import Path
from docx import Document


def main(docx_path: Path):
    doc = Document(str(docx_path))
    borrados = 0
    for p in list(doc.paragraphs):
        t = p.text.strip()
        if t.startswith("APA:") or t.startswith("IEEE:"):
            p._element.getparent().remove(p._element)
            borrados += 1
    doc.save(str(docx_path))
    print(f"OK {docx_path.name}: citas borradas={borrados} parrafos={len(doc.paragraphs)}")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        p = Path(arg)
        if p.exists():
            main(p)
        else:
            print(f"FALTA {p}")
