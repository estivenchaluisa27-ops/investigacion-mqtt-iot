# -*- coding: utf-8 -*-
"""Añade al .docx la tabla 'Formatos de los 25 artículos' leída del .md.
Idempotente: si el título o la tabla ya existen, los elimina antes de reinsertar.
No modifica el resto del documento.
"""
import re
import sys
from pathlib import Path
from docx import Document

TITULO = "Formatos de los 25 artículos"


def leer_tabla(md_path: Path):
    lineas = md_path.read_text(encoding="utf-8").replace("\r\n", "\n").split("\n")
    ini = next((i for i, l in enumerate(lineas) if l.strip() == "## " + TITULO), None)
    if ini is None:
        return None, None, []
    nota = ""
    filas = []
    for l in lineas[ini + 1:]:
        if l.startswith("## "):
            break
        if l.startswith("|"):
            celdas = [c.strip() for c in l.strip().strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c) for c in celdas):
                continue
            filas.append(celdas)
        elif l.strip() and not nota:
            nota = l.strip()
    return nota, filas[0] if filas else None, filas[1:]


def borrar_bloque(doc):
    cuerpo = doc.element.body
    objetivo = None
    for p in doc.paragraphs:
        if p.text.strip() == TITULO:
            objetivo = p
            break
    if objetivo is None:
        return
    # borrar la tabla siguiente y el parrafo de nota
    sig = objetivo._element.getnext()
    borrados = 0
    while sig is not None and borrados < 3:
        tag = sig.tag.split("}")[-1]
        if tag in ("tbl", "p"):
            nxt = sig.getnext()
            cuerpo.remove(sig)
            sig = nxt
            borrados += 1
            if tag == "tbl":
                break
        else:
            break
    cuerpo.remove(objetivo._element)


def main(md_path: Path, docx_path: Path):
    nota, cabecera, filas_body = leer_tabla(md_path)
    if not cabecera:
        print(f"SIN TABLA EN {md_path.name}")
        return
    doc = Document(str(docx_path))
    borrar_bloque(doc)

    doc.add_heading(TITULO, level=1)
    if nota:
        doc.add_paragraph(nota)
    tabla = doc.add_table(rows=1 + len(filas_body), cols=len(cabecera))
    for j, c in enumerate(cabecera):
        tabla.rows[0].cells[j].text = c
    for i, fila in enumerate(filas_body, start=1):
        for j, c in enumerate(fila[:len(cabecera)]):
            tabla.rows[i].cells[j].text = c
    doc.save(str(docx_path))
    print(f"OK {docx_path.name}: tabla {1+len(filas_body)}x{len(cabecera)} (nota={'sí' if nota else 'no'})")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        docx = Path(arg)
        md = docx.parent.parent / (docx.stem + ".md")
        if docx.exists() and md.exists():
            main(md, docx)
        else:
            print(f"FALTA {docx} o {md}")
