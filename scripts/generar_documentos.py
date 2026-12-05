"""Convierte los informes de docs/*.md a Word (.docx) y PDF con formato académico.

    python scripts/generar_documentos.py            # informe técnico + informe ejecutivo
    python scripts/generar_documentos.py ejecutivo  # solo uno

Requisitos: pandoc (brew install pandoc) y LibreOffice (soffice) para el PDF.
Formato: Arial 11, interlineado 1,15, márgenes de 2,5 cm, tablas con bordes y encabezado sombreado.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

RAIZ = Path(__file__).resolve().parent.parent
DOCS = RAIZ / "docs"
ENTREGA = DOCS / "entrega"
INFORMES = {"tecnico": "informe_tecnico", "ejecutivo": "informe_ejecutivo"}
AZUL_OSCURO = RGBColor(0x0F, 0x2A, 0x4A)


def _fuente(estilo, nombre="Arial", tam=None, negrita=None, color=None):
    estilo.font.name = nombre
    rpr = estilo.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for k in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(k), nombre)
    for k in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        if rfonts.get(qn(k)) is not None:
            del rfonts.attrib[qn(k)]
    if tam:
        estilo.font.size = Pt(tam)
    if negrita is not None:
        estilo.font.bold = negrita
    if color is not None:
        estilo.font.color.rgb = color


def documento_referencia(destino: Path, interlineado: float = 1.15) -> Path:
    datos = subprocess.run(["pandoc", "-o", str(destino), "--print-default-data-file", "reference.docx"],
                           check=True)
    del datos
    doc = Document(destino)
    nombres_estilos = [x.name for x in doc.styles]
    for s in doc.styles:
        if s.type == 1 and s.name != "Source Code":  # párrafo
            try:
                _fuente(s)
            except Exception:  # noqa: BLE001
                pass
    if "Source Code" in nombres_estilos:
        st = doc.styles["Source Code"]
        _fuente(st, nombre="Courier New", tam=8.5)
        st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
        st.paragraph_format.line_spacing = 1.0
        st.paragraph_format.space_after = Pt(0)
    for s in doc.styles:  # tokens resaltados del código
        if s.type == 2 and s.name.endswith("Tok"):
            try:
                _fuente(s, nombre="Courier New")
            except Exception:  # noqa: BLE001
                pass
    for nombre in ("Normal", "Body Text", "First Paragraph", "Compact"):
        if nombre in nombres_estilos:
            st = doc.styles[nombre]
            _fuente(st, tam=11)
            pf = st.paragraph_format
            pf.line_spacing = interlineado
            pf.space_after = Pt(6)
            pf.space_before = Pt(0)
            if nombre != "Compact":
                pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    tamanos = {"Title": 18, "Subtitle": 12, "Heading 1": 15, "Heading 2": 13, "Heading 3": 11.5}
    for nombre, tam in tamanos.items():
        if nombre in [s.name for s in doc.styles]:
            st = doc.styles[nombre]
            _fuente(st, tam=tam, negrita=True, color=AZUL_OSCURO)
            st.paragraph_format.space_before = Pt(12 if nombre.startswith("Heading 1") else 8)
            st.paragraph_format.space_after = Pt(4)
            st.paragraph_format.line_spacing = interlineado
            st.paragraph_format.keep_with_next = True
    for nombre in ("Caption", "Image Caption", "Table Caption"):
        if nombre in [s.name for s in doc.styles]:
            st = doc.styles[nombre]
            _fuente(st, tam=9, color=RGBColor(0x47, 0x55, 0x69))
            st.font.italic = True
            st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for sec in doc.sections:
        sec.top_margin = sec.bottom_margin = Cm(2.5)
        sec.left_margin = sec.right_margin = Cm(2.5)
        sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)  # A4
    doc.save(destino)
    return destino


def _bordes_tabla(tabla):
    tbl = tabla._tbl
    tblPr = tbl.tblPr
    bordes = OxmlElement("w:tblBorders")
    for lado in ("top", "left", "bottom", "right", "insideH", "insideV"):
        b = OxmlElement(f"w:{lado}")
        b.set(qn("w:val"), "single")
        b.set(qn("w:sz"), "4")
        b.set(qn("w:space"), "0")
        b.set(qn("w:color"), "A0AEC0")
        bordes.append(b)
    previo = tblPr.find(qn("w:tblBorders"))
    if previo is not None:
        tblPr.remove(previo)
    tblPr.append(bordes)


def _sombrear(celda, color="E2E8F0"):
    tcPr = celda._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), color)
    tcPr.append(shd)


def _numero_pagina(doc):
    for sec in doc.sections:
        p = sec.footer.paragraphs[0] if sec.footer.paragraphs else sec.footer.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run()
        for tipo, texto in (("begin", None), (None, "PAGE"), ("end", None)):
            if tipo:
                el = OxmlElement("w:fldChar")
                el.set(qn("w:fldCharType"), tipo)
            else:
                el = OxmlElement("w:instrText")
                el.set(qn("xml:space"), "preserve")
                el.text = texto
            run._r.append(el)
        run.font.size = Pt(9)
        run.font.name = "Arial"


def pulir_docx(ruta: Path, tam_tabla: float = 9):
    doc = Document(ruta)
    for tabla in doc.tables:
        tabla.alignment = WD_TABLE_ALIGNMENT.CENTER
        es_indice = tabla.rows[0].cells[0].text.strip() == "Contenido"
        if not es_indice:
            _bordes_tabla(tabla)
        for i, fila in enumerate(tabla.rows):
            for celda in fila.cells:
                if i == 0 and not es_indice:
                    _sombrear(celda)
                for p in celda.paragraphs:
                    p.paragraph_format.line_spacing = 1.0
                    p.paragraph_format.space_after = Pt(1)
                    if p.alignment is None or p.alignment == WD_ALIGN_PARAGRAPH.JUSTIFY:
                        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                    for r in p.runs:
                        r.font.size = Pt(10 if es_indice else tam_tabla)
                        r.font.name = "Arial"
                        if i == 0:
                            r.font.bold = True
    _numero_pagina(doc)
    # Bloques de código: monoespaciados, sin justificar y una línea por párrafo (LibreOffice
    # estira las líneas que terminan en salto manual aunque el párrafo esté alineado a la izquierda)
    import copy

    for p in list(doc.paragraphs):
        pps = p._p.pPr.pStyle if p._p.pPr is not None else None
        if pps is None or pps.val not in ("SourceCode", "Source Code"):
            continue
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.space_before = Pt(0)
        lineas, actual = [], []
        for r in list(p._p.findall(qn("w:r"))):
            if r.find(qn("w:br")) is not None:
                lineas.append(actual)
                actual = []
            else:
                actual.append(r)
            p._p.remove(r)
        lineas.append(actual)
        ancla = p._p
        for k, runs in enumerate(lineas):
            nuevo = copy.deepcopy(p._p) if k else p._p
            for r in nuevo.findall(qn("w:r")):
                nuevo.remove(r)
            for r in runs:
                rpr = r.get_or_add_rPr()
                fuentes = rpr.find(qn("w:rFonts"))
                if fuentes is None:
                    fuentes = OxmlElement("w:rFonts")
                    rpr.insert(0, fuentes)
                for a in ("w:ascii", "w:hAnsi", "w:cs"):
                    fuentes.set(qn(a), "Courier New")
                sz = OxmlElement("w:sz")
                sz.set(qn("w:val"), "17")
                rpr.append(sz)
                nuevo.append(r)
            if k:
                ancla.addnext(nuevo)
                ancla = nuevo
    # Código en línea (`así`): monoespaciado
    for r in doc.element.body.iter(qn("w:r")):
        rpr = r.find(qn("w:rPr"))
        est = rpr.find(qn("w:rStyle")) if rpr is not None else None
        if est is not None and est.get(qn("w:val")) == "VerbatimChar":
            fuentes = rpr.find(qn("w:rFonts"))
            if fuentes is None:
                fuentes = OxmlElement("w:rFonts")
                rpr.insert(1, fuentes)
            for a in ("w:ascii", "w:hAnsi", "w:cs"):
                fuentes.set(qn(a), "Courier New")
            if rpr.find(qn("w:sz")) is None:
                sz = OxmlElement("w:sz")
                sz.set(qn("w:val"), "19")
                rpr.append(sz)
    # Las imágenes van centradas
    for p in doc.paragraphs:
        if p._p.xpath(".//w:drawing"):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True
    # Una fila de tabla no se corta entre dos páginas
    for tabla in doc.tables:
        for fila in tabla.rows:
            trpr = fila._tr.get_or_add_trPr()
            if trpr.find(qn("w:cantSplit")) is None:
                trpr.append(OxmlElement("w:cantSplit"))
    # Los párrafos que presentan lo que sigue («Licencias.», «… así:») y los títulos de tabla
    # no quedan solos al pie de una página
    for p in doc.paragraphs:
        texto = p.text.strip()
        con_texto = [r for r in p.runs if r.text.strip()]
        solo_negrita = bool(con_texto) and all(r.bold for r in con_texto) and len(texto) < 80
        siguiente = p._p.getnext()
        antes_de_ecuacion = siguiente is not None and bool(siguiente.xpath("./m:oMathPara | ./m:oMath"))
        if texto and (texto.endswith(":") or solo_negrita or antes_de_ecuacion or p.style.name == "Table Caption"):
            p.paragraph_format.keep_with_next = True
    doc.save(ruta)


FUENTES_PDF = {"arial", "arial bold", "arial italic", "arial bold italic", "courier new", "courier new bold",
               "courier new italic", "courier new bold italic",
               "arialbd", "ariali", "arialbi", "cour", "courbd", "couri", "courbi"}  # nombres de msttcorefonts
CARPETAS_FUENTES = [Path("/System/Library/Fonts/Supplemental"), Path("/Library/Fonts"),
                    Path("/usr/share/fonts/truetype/msttcorefonts")]


def _perfil_libreoffice() -> Path:
    """Perfil propio de LibreOffice con Arial y Courier New copiadas a su carpeta de fuentes.

    En macOS, LibreOffice a veces no ve las fuentes de /System/Library/Fonts/Supplemental y reemplaza
    Arial por Liberation Sans (mismas medidas, otro nombre). Copiándolas al perfil, el PDF lleva Arial.
    """
    perfil = Path(tempfile.gettempdir()) / "perfil_libreoffice_informes"
    destino = perfil / "user" / "fonts"
    destino.mkdir(parents=True, exist_ok=True)
    for carpeta in CARPETAS_FUENTES:
        if carpeta.is_dir():
            for f in carpeta.glob("*.ttf"):
                if f.stem.lower() in FUENTES_PDF and not (destino / f.name).exists():
                    shutil.copyfile(f, destino / f.name)  # sin copiar permisos: las del sistema son protegidas
    return perfil


def a_pdf(docx: Path) -> Path:
    soffice = shutil.which("soffice") or "/Applications/LibreOffice.app/Contents/MacOS/soffice"
    perfil = _perfil_libreoffice().as_uri()
    subprocess.run([soffice, f"-env:UserInstallation={perfil}", "--headless", "--convert-to", "pdf",
                    "--outdir", str(docx.parent), str(docx)], check=True, capture_output=True)
    return docx.with_suffix(".pdf")


def paginas(pdf: Path) -> int:
    from pypdf import PdfReader

    return len(PdfReader(str(pdf)).pages)


def anchos_por_contenido(texto: str) -> str:
    """Reescribe la línea separadora de cada tabla con guiones proporcionales al contenido de cada
    columna (pandoc usa esa proporción como ancho relativo de las columnas)."""
    lineas = texto.split("\n")
    i = 0
    while i < len(lineas) - 1:
        if lineas[i].startswith("|") and re.match(r"^\|(\s*:?-+:?\s*\|)+\s*$", lineas[i + 1]):
            j = i + 2
            while j < len(lineas) and lineas[j].startswith("|"):
                j += 1
            filas = [lineas[k] for k in range(i, j) if k != i + 1]
            celdas = [[c.strip() for c in f.strip().strip("|").split("|")] for f in filas]
            n = len(celdas[0])
            limpio = lambda x: re.sub(r"[*`]", "", x)  # noqa: E731
            largo = [max(len(limpio(c[m])) if m < len(c) else 0 for c in celdas) for m in range(n)]
            palabra = [max((len(w) for c in celdas if m < len(c) for w in limpio(c[m]).split()), default=3)
                       for m in range(n)]
            sep = [c.strip() for c in lineas[i + 1].strip().strip("|").split("|")]
            nuevas = []
            for m in range(n):
                guiones = "-" * max(5, int(palabra[m] * 1.4) + 3, round(min(largo[m], 70) ** 0.85))
                izq = ":" if sep[m].startswith(":") else ""
                der = ":" if sep[m].endswith(":") else ""
                nuevas.append(izq + guiones + der)
            lineas[i + 1] = "|" + "|".join(nuevas) + "|"
            i = j
        else:
            i += 1
    return "\n".join(lineas)


def _titulos(md: str) -> list[tuple[int, str]]:
    out, en_codigo = [], False
    for linea in md.split("\n"):
        if linea.startswith("```"):
            en_codigo = not en_codigo
        m = re.match(r"^(##|###) (.+)$", linea)
        if m and not en_codigo:
            out.append((len(m.group(1)), m.group(2).strip()))
    return out


def _indice(titulos, paginas_: dict) -> str:
    filas = ["| Contenido | Pág. |", "|:-----------------------------------------------------------|----:|"]
    for nivel, t in titulos:
        texto = f"**{t}**" if nivel == 2 else f"\u2003{t}"
        filas.append(f"| {texto} | {paginas_.get(t, '00')} |")
    return "\n".join(filas)


def _buscar_paginas(pdf: Path, titulos, desde: int) -> dict:
    from pypdf import PdfReader

    norm = lambda x: re.sub(r"\s+", " ", x).strip().lower()  # noqa: E731
    textos = [norm(p.extract_text() or "") for p in PdfReader(str(pdf)).pages]
    # El índice ocupa las primeras páginas: se busca después de la última página que lo contiene
    marcas = [k for k, t in enumerate(textos[:4]) if "pág." in t]
    desde = (marcas[-1] + 1) if marcas else desde
    out, pag = {}, desde
    for _, t in titulos:
        clave = norm(re.sub(r"[*`]", "", t))[:40]
        for k in range(pag, len(textos)):
            if clave in textos[k]:
                out[t] = k + 1
                pag = k
                break
    return out


def _construir(md_texto: str, salida: Path, clave: str):
    with tempfile.TemporaryDirectory() as tmp:
        ref = documento_referencia(Path(tmp) / "referencia.docx")
        fuente = Path(tmp) / "fuente.md"
        fuente.write_text(anchos_por_contenido(md_texto), encoding="utf-8")
        cmd = ["pandoc", str(fuente), "-f", "markdown+tex_math_dollars+pipe_tables+raw_attribute+implicit_figures",
               "-t", "docx", "--reference-doc", str(ref), "--resource-path", f"{DOCS}:{RAIZ}",
               "--columns=30", "--syntax-highlighting=none", "-o", str(salida)]
        subprocess.run(cmd, check=True)
    pulir_docx(salida, tam_tabla=8.5 if clave == "tecnico" else 11)
    return a_pdf(salida)


def generar(clave: str) -> tuple[Path, Path, int]:
    md = (DOCS / f"{INFORMES[clave]}.md").read_text(encoding="utf-8")
    ENTREGA.mkdir(parents=True, exist_ok=True)
    salida = ENTREGA / f"{INFORMES[clave]}.docx"
    marca = "<!-- INDICE -->"
    if marca in md:  # índice con números de página reales: dos pasadas
        titulos = _titulos(md.split(marca, 1)[1])
        pdf = _construir(md.replace(marca, _indice(titulos, {})), salida, clave)
        pags = _buscar_paginas(pdf, titulos, desde=2)
        faltan = [t for _, t in titulos if t not in pags]
        if faltan:
            print("  aviso: sin página para", faltan)
        pdf = _construir(md.replace(marca, _indice(titulos, pags)), salida, clave)
    else:
        pdf = _construir(md, salida, clave)
    return salida, pdf, paginas(pdf)


if __name__ == "__main__":
    claves = sys.argv[1:] or list(INFORMES)
    for c in claves:
        d, p, n = generar(c)
        print(f"{c}: {d.relative_to(RAIZ)}  {p.relative_to(RAIZ)}  ({n} páginas)")
