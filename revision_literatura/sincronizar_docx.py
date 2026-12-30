# -*- coding: utf-8 -*-
"""Sincroniza en cada .docx el campo "Formato de la fuente" del .md.
Idempotente: borra las copias previas del campo y deja exactamente una por ficha.
No toca ningun otro parrafo ni el texto existente.
"""
import re
import sys
from pathlib import Path
from docx import Document

ETIQUETA = "Formato de la fuente:"


def parse_md(path: Path):
    fichas, cur = {}, None
    for line in path.read_text(encoding="utf-8").replace("\r\n", "\n").split("\n"):
        h2 = re.match(r"^## (\d+)\. ", line)
        if h2:
            cur = int(h2.group(1))
            fichas[cur] = {}
            continue
        f = re.match(r"^- \*\*(.+?):\*\* ?(.*)$", line)
        if f and cur is not None:
            fichas[cur][f.group(1)] = f.group(2).strip()
    return fichas


def main(md_path: Path, docx_path: Path):
    fichas = parse_md(md_path)
    doc = Document(str(docx_path))

    # 1. borrar copias previas del campo
    borrados = 0
    for p in list(doc.paragraphs):
        if p.text.strip().startswith(ETIQUETA):
            p._element.getparent().remove(p._element)
            borrados += 1

    # 2. insertar una por ficha, antes de "Revista/Fuente:"
    actual, insertados = None, 0
    for p in list(doc.paragraphs):
        m = re.match(r"^(\d+)\. ", p.text.strip())
        if p.style.name.startswith("Heading") and m:
            actual = int(m.group(1))
            continue
        if actual is None or not p.text.startswith("Revista/Fuente:"):
            continue
        valor = fichas.get(actual, {}).get("Formato de la fuente")
        if not valor:
            continue
        nuevo = p.insert_paragraph_before()
        run = nuevo.add_run(ETIQUETA)
        run.bold = True
        nuevo.add_run(" " + valor)
        insertados += 1

    doc.save(str(docx_path))
    print(f"OK {docx_path.name}: borrados={borrados} insertados={insertados} parrafos={len(doc.paragraphs)}")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        docx = Path(arg)
        md = docx.parent.parent / (docx.stem + ".md")
        if docx.exists() and md.exists():
            main(md, docx)
        else:
            print(f"FALTA {docx} o {md}")
