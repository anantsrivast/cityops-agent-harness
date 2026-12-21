"""Render worked-example-walkthrough.md as a Word document.

    python docs/customer/build_walkthrough_md.py     # first, if the data changed
    python docs/customer/build_walkthrough_docx.py

Handles the markdown subset the generator emits (headings, paragraphs with
**bold** and `code`, pipe tables, fenced code, block quotes, rules, and
<details> captions) and uses the same styles as the main design note.
"""

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).parent
SRC = HERE / "worked-example-walkthrough.md"
OUT = HERE / "Worked-Example-Walkthrough.docx"
INK, ACCENT, MUTED = RGBColor(0x1F, 0x29, 0x37), RGBColor(0x1D, 0x4E, 0xD8), RGBColor(0x6B, 0x72, 0x80)

doc = Document()
sec = doc.sections[0]
sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
sec.left_margin = sec.right_margin = Cm(1.8)
sec.top_margin = sec.bottom_margin = Cm(1.8)
TEXT_W = 21.0 - 3.6
base = doc.styles["Normal"]
base.font.name, base.font.size, base.font.color.rgb = "Calibri", Pt(10), INK
base.paragraph_format.space_after = Pt(5)
base.paragraph_format.line_spacing = 1.12
for name, size in (("Heading 1", 15), ("Heading 2", 13), ("Heading 3", 11)):
    st = doc.styles[name]
    st.font.name, st.font.size, st.font.color.rgb, st.font.bold = "Calibri", Pt(size), ACCENT, True
    st.paragraph_format.space_before, st.paragraph_format.space_after = Pt(10), Pt(4)
    st.paragraph_format.keep_with_next = True


def shade(el, fill):
    pr = el.get_or_add_pPr() if hasattr(el, "get_or_add_pPr") else el.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), fill)
    pr.append(shd)


def inline(p, text, size=None, color=None, bold_all=False):
    """**bold** and `code` spans."""
    for part in re.split(r"(\*\*.+?\*\*|`[^`]+`)", text):
        if not part:
            continue
        code = part.startswith("`")
        bold = part.startswith("**")
        r = p.add_run(part[2:-2] if bold else part[1:-1] if code else part)
        r.bold = bold or bold_all
        if code:
            r.font.name = "Consolas"; r.font.size = Pt((size or 10) - 1)
        elif size:
            r.font.size = Pt(size)
        if color:
            r.font.color.rgb = color


def add_table(lines):
    rows = [[c.strip() for c in l.strip().strip("|").split("|")] for l in lines]
    header, body = rows[0], [r for r in rows[2:]]
    ncol = len(header)
    # Column widths proportional to the longest cell, with a floor.
    longest = [max(len(re.sub(r"[`*]", "", r[i])) for r in [header] + body) for i in range(ncol)]
    weights = [min(max(n, 11), 60) for n in longest]
    widths = [TEXT_W * w / sum(weights) for w in weights]
    small = ncol >= 5 or max(longest) > 50
    t = doc.add_table(rows=1, cols=ncol)
    t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
    for col, wd in zip(t.columns, widths):
        col.width = Cm(wd)
    hdr = OxmlElement("w:tblHeader"); t.rows[0]._tr.get_or_add_trPr().append(hdr)
    for cells, vals, head in [(t.rows[0].cells, header, True)] + [(t.add_row().cells, r, False) for r in body]:
        for cell, val, wd in zip(cells, vals, widths):
            cell.width = Cm(wd)
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0); p.paragraph_format.line_spacing = 1.0
            for k, piece in enumerate(val.split("; region ") if "region " in val and "; region " in val else [val]):
                if k:
                    p = cell.add_paragraph(); p.paragraph_format.space_after = Pt(0)
                    piece = "region " + piece
                inline(p, piece, size=7.5 if small else 9)
            if head:
                shade(cell._tc, "1D4ED8")
                for par in cell.paragraphs:
                    for r in par.runs:
                        r.bold = True; r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    for row in t.rows:
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_code(lines):
    p = doc.add_paragraph()
    p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(2), Pt(8)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.keep_together = len(lines) <= 30
    shade(p._p, "F3F4F6")
    for i, line in enumerate(lines):
        r = p.add_run(line)
        r.font.name, r.font.size = "Consolas", Pt(7.3)
        r._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
        if i < len(lines) - 1:
            r.add_break()


md = SRC.read_text()
md = md.replace("<br>", "; ")
lines = md.splitlines()
i = 0
while i < len(lines):
    line = lines[i]
    if line.startswith("```"):
        j = i + 1
        while not lines[j].startswith("```"):
            j += 1
        add_code(lines[i + 1:j]); i = j + 1; continue
    if line.startswith("|"):
        j = i
        while j < len(lines) and lines[j].startswith("|"):
            j += 1
        add_table(lines[i:j]); i = j; continue
    m = re.match(r"(#{1,3}) (.*)", line)
    if m:
        level = len(m.group(1))
        if level == 1:
            p = doc.add_paragraph(); r = p.add_run(m.group(2))
            r.bold, r.font.size, r.font.color.rgb = True, Pt(20), INK
        else:
            h = doc.add_heading("", level=level - 1); inline(h, m.group(2))
        i += 1; continue
    if line.startswith("<details><summary>"):
        cap = re.sub(r"</?(details|summary)>", "", line)
        p = doc.add_paragraph(); inline(p, cap, size=9, color=MUTED, bold_all=True)
        p.paragraph_format.keep_with_next = True
        i += 1; continue
    if line.strip() in ("</details>", "---", ""):
        i += 1; continue
    if line.startswith("> "):
        p = doc.add_paragraph(); p.paragraph_format.left_indent = Cm(0.8)
        inline(p, line[2:]); i += 1; continue
    p = doc.add_paragraph()
    inline(p, line)
    if line.rstrip().endswith(":"):
        p.paragraph_format.keep_with_next = True
    i += 1

doc.save(OUT)
print("wrote", OUT)
