# -*- coding: utf-8 -*-
"""Unifica la tipografia de los .docx generados con word-mcp.
No altera el texto: solo estilos, fuentes, margenes, encabezado y pie.
"""
import sys
from pathlib import Path
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from docx.shared import Pt, Cm, RGBColor

ETIQUETAS = ["Autores", "Fecha", "Objetivo", "Metodología", "Datos", "Conclusión",
             "Revista/Fuente", "DOI", "Introducción del artículo", "Resumen ampliado",
             "Conexión con el tema", "Enlace", "Acceso", "Formato de la fuente"]


def set_run_font(run, name="Times New Roman", size=None, bold=None, color=None):
    run.font.name = name
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if color is not None:
        run.font.color.rgb = color


def style_rpr_font(style, name="Times New Roman", size=None, bold=None, color=None):
    style.font.name = name
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), name)
    if size is not None:
        style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    if color is not None:
        style.font.color.rgb = color


def get_or_make_style(doc, name, base="Normal"):
    try:
        return doc.styles[name]
    except KeyError:
        from docx.enum.style import WD_STYLE_TYPE
        st = doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        st.base_style = doc.styles[base]
        return st


def add_field(paragraph, instr):
    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar"); fld_begin.set(qn("w:fldCharType"), "begin")
    instr_el = OxmlElement("w:instrText"); instr_el.set(qn("xml:space"), "preserve"); instr_el.text = instr
    fld_sep = OxmlElement("w:fldChar"); fld_sep.set(qn("w:fldCharType"), "separate")
    txt = OxmlElement("w:t"); txt.text = "1"
    fld_end = OxmlElement("w:fldChar"); fld_end.set(qn("w:fldCharType"), "end")
    for el in (fld_begin, instr_el, fld_sep, txt, fld_end):
        run._element.append(el)
    return run


def procesar(path: Path):
    doc = Document(str(path))
    changed = 0

    # 1. Margenes y estilo base
    for section in doc.sections:
        section.top_margin = Cm(2.5)
        section.bottom_margin = Cm(2.5)
        section.left_margin = Cm(2.5)
        section.right_margin = Cm(2.5)

    normal = doc.styles["Normal"]
    style_rpr_font(normal, "Times New Roman", 11)
    pf = normal.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.space_before = Pt(0)
    pf.space_after = Pt(6)
    pf.line_spacing = 1.15

    # 2. Estilo Campo
    campo = get_or_make_style(doc, "Campo")
    style_rpr_font(campo, "Times New Roman", 10)
    cpf = campo.paragraph_format
    cpf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    cpf.space_before = Pt(0)
    cpf.space_after = Pt(4)
    cpf.line_spacing = 1.05
    cpf.left_indent = Cm(0.4)

    # 3. Encabezados
    for lvl, size in ((1, 14), (2, 12)):
        try:
            st = doc.styles[f"Heading {lvl}"]
        except KeyError:
            continue
        style_rpr_font(st, "Times New Roman", size, True, RGBColor(0, 0, 0))
        st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
        st.paragraph_format.space_before = Pt(12 if lvl == 1 else 10)
        st.paragraph_format.space_after = Pt(6 if lvl == 1 else 4)
        st.paragraph_format.keep_with_next = True

    # 4. Parrafos de campo: estilo Campo + fuente homogenea (conserva negritas)
    for p in doc.paragraphs:
        text = p.text.strip()
        etiqueta = next((e for e in ETIQUETAS if text.startswith(e + ":")), None)
        if not etiqueta:
            continue
        p.style = campo
        for run in p.runs:
            bold = run.font.bold
            set_run_font(run, "Times New Roman", 10, bold)
        changed += 1

    # 5. Tablas
    for table in doc.tables:
        ncols = len(table.columns)
        if ncols == 6:
            anchos = [Cm(0.9), Cm(1.1), Cm(2.9), Cm(5.5), Cm(2.8), Cm(3.0)]
        elif ncols == 4:
            anchos = [Cm(1.2), Cm(5.0), Cm(3.6), Cm(6.2)]
        else:
            anchos = [Cm(16.0 / ncols)] * ncols
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False
        for r_idx, row in enumerate(table.rows):
            trpr = row._tr.get_or_add_trPr()
            if not trpr.findall(qn("w:cantSplit")):
                cant = OxmlElement("w:cantSplit"); cant.set(qn("w:val"), "true")
                trpr.append(cant)
            if r_idx == 0 and not trpr.findall(qn("w:tblHeader")):
                hdr = OxmlElement("w:tblHeader"); hdr.set(qn("w:val"), "true")
                trpr.append(hdr)
            for c_idx, cell in enumerate(row.cells):
                if c_idx < len(anchos):
                    cell.width = anchos[c_idx]
                for p in cell.paragraphs:
                    p.paragraph_format.space_after = Pt(2)
                    p.paragraph_format.line_spacing = 1.0
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT if r_idx else WD_ALIGN_PARAGRAPH.CENTER
                    for run in p.runs:
                        set_run_font(run, "Times New Roman", 8, True if r_idx == 0 else run.font.bold)

    # 6. Encabezado y pie (la portada no repite el titulo: titlePg)
    titulo = doc.paragraphs[0].text if doc.paragraphs else path.stem

    def escribir_pie(paragraph):
        paragraph.text = ""
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = paragraph.add_run("Página ")
        set_run_font(r, "Times New Roman", 9, False, RGBColor(0x59, 0x59, 0x59))
        fr = add_field(paragraph, "PAGE")
        set_run_font(fr, "Times New Roman", 9, False, RGBColor(0x59, 0x59, 0x59))

    for section in doc.sections:
        section.different_first_page_header_footer = True

        header = section.header
        hp = header.paragraphs[0] if header.paragraphs else header.add_paragraph()
        hp.text = ""
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r = hp.add_run(titulo[:90])
        set_run_font(r, "Times New Roman", 8, False, RGBColor(0x59, 0x59, 0x59))

        # Portada: encabezado vacio (el titulo ya es el H1), pie con numero
        fph = section.first_page_header
        if fph.is_linked_to_previous:
            fph.is_linked_to_previous = False
        for p in fph.paragraphs:
            p.text = ""

        footer = section.footer
        fp = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
        escribir_pie(fp)

        fpf = section.first_page_footer
        if fpf.is_linked_to_previous:
            fpf.is_linked_to_previous = False
        fp2 = fpf.paragraphs[0] if fpf.paragraphs else fpf.add_paragraph()
        escribir_pie(fp2)

    doc.save(str(path))
    print(f"OK {path.name}: parrafos_de_campo={changed} tablas={len(doc.tables)} parrafos={len(doc.paragraphs)}")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        p = Path(arg)
        if p.exists():
            procesar(p)
        else:
            print(f"FALTA {p}")
