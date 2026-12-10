"""Build the Vestnik ToU article (.docx). Run from the project root:
    python paper_vestnik/build_article.py <path-to-python-docx-dir>
Writes paper_vestnik/Жаксылык_ДО_Статья.docx (with authors) and paper_vestnik/Без_авторов_Статья.docx (for review).
Phone numbers are read from paper_vestnik/private_contacts.py, which is not committed.
"""
import os
import sys

if len(sys.argv) > 1:
    sys.path.append(sys.argv[1])
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Mm, Pt

from article_text import (ABSTRACTS, AUTHORS, BODY, KEYWORDS, MRNTI, REFERENCES, REFERENCES_LAT, TITLES,
                          AUTHOR_INFO, AFFIL, EMAIL)

FIG = os.path.join("paper_vestnik", "figures")
FONT = "Times New Roman"


def base_doc():
    doc = Document()
    for s in doc.sections:
        s.page_height, s.page_width = Mm(297), Mm(210)
        s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Mm(30)
    st = doc.styles["Normal"]
    st.font.name = FONT
    st.font.size = Pt(14)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    st.element.rPr.rFonts.set(qn("w:cs"), FONT)
    pf = st.paragraph_format
    pf.space_before = pf.space_after = Pt(0)
    pf.line_spacing = 1.0
    return doc


def para(doc, text="", *, bold=False, italic=False, size=14, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
         indent=1.0, left=0.0, right=0.0, after=0, before=0, keep=False):
    p = doc.add_paragraph()
    p.alignment = align
    f = p.paragraph_format
    f.first_line_indent = Cm(indent) if indent else None
    f.left_indent, f.right_indent = Cm(left), Cm(right)
    f.space_after, f.space_before = Pt(after), Pt(before)
    if keep:
        f.keep_with_next = True
    add_runs(p, text, bold=bold, italic=italic, size=size)
    return p


URL_RE = r"https?://[^\s;,]+?(?=[.,;]?(?:\s|$))"


def hyperlink(p, url, size=14):
    """Active (clickable) external link, shown as blue underlined text."""
    r_id = p.part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
                            is_external=True)
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), r_id)
    run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    fonts = OxmlElement("w:rFonts")
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(a), FONT)
    color, underline, sz = OxmlElement("w:color"), OxmlElement("w:u"), OxmlElement("w:sz")
    color.set(qn("w:val"), "0563C1")
    underline.set(qn("w:val"), "single")
    sz.set(qn("w:val"), str(size * 2))
    for el in (fonts, color, underline, sz):
        rpr.append(el)
    t = OxmlElement("w:t")
    t.text = url
    t.set(qn("xml:space"), "preserve")
    run.append(rpr)
    run.append(t)
    link.append(run)
    p._p.append(link)


def add_runs(p, text, bold=False, italic=False, size=14):
    """Supports **bold**, ^superscript^ fragments and active https:// links."""
    import re
    for part in re.split(r"(\*\*.+?\*\*|\^.+?\^|" + URL_RE + ")", text):
        if not part:
            continue
        if re.fullmatch(URL_RE, part):
            hyperlink(p, part, size)
            continue
        is_bold = len(part) > 4 and part.startswith("**") and part.endswith("**")
        is_sup = len(part) > 2 and part.startswith("^") and part.endswith("^")
        r = p.add_run(part[2:-2] if is_bold else part[1:-1] if is_sup else part)
        r.font.size = Pt(size)
        r.font.name = FONT
        r.bold = bold or is_bold
        r.italic = italic
        if is_sup:
            r.font.superscript = True
    return p


def table(doc, rows, widths, size=12, header=True):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.width = Cm(widths[j])
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            add_runs(p, str(val), bold=header and i == 0, size=size)
    para(doc, "", indent=0)
    return t


def figure(doc, path, width_cm, caption):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(path, width=Cm(width_cm))
    para(doc, caption, align=WD_ALIGN_PARAGRAPH.CENTER, indent=0, size=12, after=8)


def header_block(doc, lang, blind):
    if lang == "ru":
        p = para(doc, f"МРНТИ {MRNTI}", indent=0, align=WD_ALIGN_PARAGRAPH.LEFT)
        p.add_run("\t\t\t\t\t\thttps://doi.org/").font.size = Pt(14)
        para(doc, "", indent=0)
    if not blind:
        para(doc, AUTHORS[lang], bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, indent=0)
        for line in AFFIL[lang]:
            para(doc, line, align=WD_ALIGN_PARAGRAPH.CENTER, indent=0, size=12)
        para(doc, EMAIL, align=WD_ALIGN_PARAGRAPH.CENTER, indent=0, size=12)
        para(doc, "", indent=0)
    para(doc, TITLES[lang], bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, indent=0, after=8)
    kw = {"ru": "Ключевые слова", "kz": "Кілтті сөздер", "en": "Keywords"}[lang]
    # The journal prints the abstract without a heading
    para(doc, ABSTRACTS[lang], italic=True, size=12, left=1, right=1, indent=0, after=6)
    para(doc, f"{kw}: {KEYWORDS[lang]}.", italic=True, size=12, left=1, right=1, indent=0, after=8)


HIDDEN = "[Сведения скрыты для слепого рецензирования]"


def build(blind):
    doc = base_doc()
    doc.core_properties.author = "" if blind else "Д.О. Жаксылык, М.О. Кенжебаева"
    doc.core_properties.title = TITLES["ru"]
    refs, refs_lat = list(REFERENCES), list(REFERENCES_LAT)
    if blind:
        refs[7] = refs_lat[7] = HIDDEN
    header_block(doc, "ru", blind)
    for kind, *payload in BODY:
        if kind == "h":
            para(doc, payload[0], bold=True, before=6, after=4, keep=True)
        elif kind == "p":
            text = payload[0]
            if blind:
                text = text.replace("В предыдущей работе авторов была создана", "Ранее была создана")
            para(doc, text)
        elif kind == "fig":
            figure(doc, os.path.join(FIG, payload[0]), payload[1], payload[2])
        elif kind == "tcap":
            para(doc, payload[0], indent=0, align=WD_ALIGN_PARAGRAPH.LEFT, size=12, before=4, keep=True)
        elif kind == "table":
            table(doc, payload[0], payload[1])
    para(doc, "Список использованных источников", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, indent=0,
         before=8, after=4)
    for i, ref in enumerate(refs, 1):
        para(doc, f"{i} {ref}", size=14)
    para(doc, "References", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, indent=0, before=8, after=4)
    for i, ref in enumerate(refs_lat, 1):
        para(doc, f"{i} {ref}", size=14)
    for lang in ("kz", "en"):
        para(doc, "", indent=0)
        header_block(doc, lang, blind)
    if not blind:
        doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        for lang in ("kz", "ru", "en"):
            para(doc, AUTHOR_INFO[lang][0], bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, indent=0, after=4)
            for line in AUTHOR_INFO[lang][1:]:
                para(doc, line, size=12, after=4)
            para(doc, "", indent=0)
    # File names required by the journal: "Фамилия_Инициалы_Статья" and "Без_авторов_Статья"
    name = "Без_авторов_Статья.docx" if blind else "Жаксылык_ДО_Статья.docx"
    doc.save(os.path.join("paper_vestnik", name))
    print("saved", name)


build(blind=False)
build(blind=True)
