"""Render the guide to a styled Word document.

python presentation/build_docx.py
-> docx/sauti-sheng-finetune-guide.docx
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Emu, Inches, Pt, RGBColor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deck import CALLOUT_LABEL, DECK, PARTS  # noqa: E402

INK = "0B1421"
ACCENT = "0E8A66"
MUTED_HEX = "5D7181"
CODE_BG = "0B1520"
CALLOUT_BG = {"tip": "F1FAF6", "win": "F1FAF6", "warn": "FDF7EC", "note": "F4F9FB", "risk": "FDF1F4"}
CALLOUT_FG = {"tip": "0E8A66", "win": "0E8A66", "warn": "A9741A", "note": "2D7CC0", "risk": "B23F66"}
CALLOUT_EDGE = {"tip": "14A97C", "win": "14A97C", "warn": "D99B28", "note": "2D7CC0", "risk": "D4567F"}

TOKEN_RE = re.compile(r"\*\*(.+?)\*\*|\*(.+?)\*|`([^`]+)`", re.S)
BODY_FONT = "Segoe UI"
MONO_FONT = "Consolas"


def hx(h):
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def shade(paragraph, hexfill):
    pPr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hexfill)
    pPr.append(shd)


def borders(paragraph, hexcolor="#D6E1EA", size=6, sides=("left",)):
    pPr = paragraph._p.get_or_add_pPr()
    pbdr = OxmlElement("w:pBdr")
    for side in sides:
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), str(size))
        el.set(qn("w:space"), "6")
        el.set(qn("w:color"), hexcolor)
        pbdr.append(el)
    pPr.append(pbdr)


def bottom_rule(paragraph, hexcolor="D6E1EA", size=6):
    borders(paragraph, hexcolor, size, sides=("bottom",))


def set_cell_bg(cell, hexfill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hexfill)
    tcPr.append(shd)


def onecell(doc, fill, edge=None, edge_size=18):
    """A single padded, shaded cell - the reliable way to draw a box in Word."""
    tbl = doc.add_table(rows=1, cols=1)
    tbl.autofit = False
    cell = tbl.rows[0].cells[0]
    cell.width = Inches(6.3)
    set_cell_bg(cell, fill)
    tcPr = cell._tc.get_or_add_tcPr()
    mar = OxmlElement("w:tcMar")
    for side, val in (("top", 110), ("start", 150), ("bottom", 110), ("end", 150)):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tcPr.append(mar)
    if edge:
        bdr = OxmlElement("w:tcBorders")
        for side in ("top", "bottom", "right", "insideH", "insideV", "left"):
            el = OxmlElement(f"w:{side}")
            el.set(qn("w:val"), "single" if side == "left" else "nil")
            el.set(qn("w:sz"), str(edge_size if side == "left" else 0))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), edge or "auto")
            bdr.append(el)
        tcPr.append(bdr)
    return cell


def no_split(row, header=False):
    trPr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:cantSplit")
    trPr.append(el)
    if header:
        el2 = OxmlElement("w:tblHeader")
        trPr.append(el2)


def add_rich(paragraph, text, size=None, color=None, bold=False, italic=False, font=BODY_FONT):
    """Append text honouring **bold** and *italic*, as runs on the paragraph."""
    pos = 0

    def emit(txt, b, i, mono=False):
        r = paragraph.add_run(txt)
        r.font.name = MONO_FONT if mono else font
        r.bold = b
        r.italic = i
        if size:
            r.font.size = size
        r.font.color.rgb = hx(color) if color else hx(INK)

    for m in TOKEN_RE.finditer(text):
        if m.start() > pos:
            emit(text[pos : m.start()], bold, italic)
        if m.group(1) is not None:
            emit(m.group(1), True, italic)
        elif m.group(2) is not None:
            emit(m.group(2), bold, True)
        else:
            emit(m.group(3), bold, italic, mono=True)
        pos = m.end()
    if pos < len(text):
        emit(text[pos:], bold, italic)


def para(doc, space_before=0, space_after=6, line=1.28, align=None, indent=0, keep=False):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = line
    if indent:
        pf.left_indent = Inches(indent)
    if align:
        p.alignment = align
    if keep:
        pf.keep_with_next = True
    return p


# --------------------------------------------------------------- blocks ----
def block(doc, b):
    t = b["t"]

    if t == "lead":
        p = para(doc, 4, 10, 1.34)
        add_rich(p, b["text"], Pt(12.5), "22384C", italic=True)
        return

    if t == "p":
        p = para(doc, 0, 8, 1.34)
        add_rich(p, b["text"], Pt(10.5), "22384C")
        return

    if t == "bullets":
        for item in b["items"]:
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.3
            add_rich(p, item, Pt(10.5), "22384C")
        return

    if t == "numbered":
        for item in b["items"]:
            p = doc.add_paragraph(style="List Number")
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.3
            add_rich(p, item, Pt(10.5), "22384C")
        return

    if t == "kv":
        tbl = doc.add_table(rows=0, cols=2)
        tbl.alignment = WD_TABLE_ALIGNMENT.LEFT
        for k, v in b["pairs"]:
            row = tbl.add_row()
            c0, c1 = row.cells
            c0.width = Inches(1.85)
            c1.width = Inches(4.45)
            p0 = c0.paragraphs[0]
            p0.paragraph_format.space_after = Pt(5)
            add_rich(p0, k, Pt(10), ACCENT, bold=True)
            p1 = c1.paragraphs[0]
            p1.paragraph_format.space_after = Pt(5)
            add_rich(p1, v, Pt(10), "22384C")
        para(doc, 0, 4)
        return

    if t == "table":
        tbl = doc.add_table(rows=1, cols=len(b["head"]))
        tbl.style = "Table Grid"
        hdr = tbl.rows[0].cells
        no_split(tbl.rows[0], header=True)
        for j, h in enumerate(b["head"]):
            set_cell_bg(hdr[j], "EEF4F8")
            p = hdr[j].paragraphs[0]
            p.paragraph_format.space_after = Pt(2)
            r = p.add_run(str(h))
            r.font.name = BODY_FONT
            r.font.size = Pt(9.5)
            r.bold = True
            r.font.color.rgb = hx("0B3A33")
        for i, row in enumerate(b["rows"]):
            new_row = tbl.add_row()
            no_split(new_row)
            cells = new_row.cells
            for j, val in enumerate(row):
                if i % 2:
                    set_cell_bg(cells[j], "FAFCFD")
                p = cells[j].paragraphs[0]
                p.paragraph_format.space_after = Pt(2)
                add_rich(p, str(val), Pt(9.5), "22384C")
        para(doc, 0, 8)
        return

    if t == "code":
        cell = onecell(doc, CODE_BG, edge="2B5F74", edge_size=20)
        for i, line in enumerate(b["text"].split("\n")):
            p = cell.paragraphs[0] if i == 0 else cell.add_paragraph()
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.14
            r = p.add_run(line if line else " ")
            r.font.name = MONO_FONT
            r.font.size = Pt(8.6)
            r.font.color.rgb = hx("93A6BF" if line.strip().startswith("#") else "CFE3F5")
        para(doc, 0, 8)
        return

    if t == "callout":
        cell = onecell(doc, CALLOUT_BG[b["kind"]], edge=CALLOUT_EDGE[b["kind"]], edge_size=20)
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.1
        add_rich(p, CALLOUT_LABEL[b["kind"]] + "  ·  " + b["title"], Pt(8.5), CALLOUT_FG[b["kind"]], bold=True)
        p2 = cell.add_paragraph()
        p2.paragraph_format.space_after = Pt(2)
        p2.paragraph_format.line_spacing = 1.3
        add_rich(p2, b["text"], Pt(10), "22384C")
        para(doc, 0, 8)
        return

    if t == "flow":
        p = para(doc, 2, 8, 1.3)
        for i, s in enumerate(b["steps"]):
            r = p.add_run(("  →  " if i else "") + s)
            r.font.name = BODY_FONT
            r.font.size = Pt(9.6)
            r.bold = True
            r.font.color.rgb = hx("16404F")
        return

    if t == "steps":
        for n, (ti, d) in enumerate(b["items"], 1):
            p = para(doc, 2, 2, 1.25)
            add_rich(p, f"{n}.  {ti}", Pt(10.2), ACCENT, bold=True)
            p2 = para(doc, 0, 7, 1.28, indent=0.24)
            add_rich(p2, d, Pt(9.8), "405569")
        return

    if t == "quote":
        p = para(doc, 6, 2, 1.34)
        borders(p, "3ED9A4", 18)
        p.paragraph_format.left_indent = Inches(0.14)
        add_rich(p, b["text"], Pt(11.5), "21374A", italic=True)
        p2 = para(doc, 0, 10, 1.2)
        p2.paragraph_format.left_indent = Inches(0.14)
        borders(p2, "3ED9A4", 18)
        add_rich(p2, "— " + b["by"], Pt(8.8), MUTED_HEX)
        return

    if t == "spark":
        tbl = doc.add_table(rows=1, cols=len(b["items"]))
        for j, (v, l) in enumerate(b["items"]):
            cell = tbl.rows[0].cells[j]
            set_cell_bg(cell, "F4F9FB")
            p = cell.paragraphs[0]
            r = p.add_run(v)
            r.font.name = BODY_FONT
            r.font.size = Pt(14)
            r.bold = True
            r.font.color.rgb = hx(ACCENT)
            p2 = cell.add_paragraph()
            p2.paragraph_format.space_after = Pt(3)
            r2 = p2.add_run(l)
            r2.font.name = BODY_FONT
            r2.font.size = Pt(8)
            r2.font.color.rgb = hx(MUTED_HEX)
        para(doc, 0, 8)
        return


# ----------------------------------------------------------------- chrome --
def page_setup(doc):
    s = doc.sections[0]
    s.page_width, s.page_height = Inches(8.27), Inches(11.69)
    s.left_margin = s.right_margin = Inches(0.85)
    s.top_margin = Inches(0.85)
    s.bottom_margin = Inches(0.8)
    return s


def footer_text(doc):
    s = doc.sections[0]
    f = s.footer.paragraphs[0]
    f.text = ""
    f.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = f.add_run("Sauti ya Sheng  ·  fine-tuning MsingiAI Sauti for Sheng and Kenyan languages")
    r.font.name = BODY_FONT
    r.font.size = Pt(8)
    r.font.color.rgb = hx("8A9AA8")
    bottom_rule(f, "D6E1EA", 4)


def heading(doc, text, level=1):
    h = doc.add_heading(level=level)
    h.paragraph_format.space_before = Pt(16 if level == 1 else 14)
    h.paragraph_format.space_after = Pt(6)
    h.paragraph_format.keep_with_next = True
    r = h.add_run(text)
    r.font.name = BODY_FONT
    r.font.size = Pt(20 if level == 1 else 13.5)
    r.bold = True
    r.font.color.rgb = hx(INK if level == 1 else "0B3A33")
    return h


def part_banner(doc, pa):
    p = para(doc, 14, 2, 1.1)
    r = p.add_run("PART " + pa["num"])
    r.font.name = BODY_FONT
    r.font.size = Pt(8.8)
    r.bold = True
    r.font.color.rgb = hx(ACCENT)
    p2 = para(doc, 0, 4, 1.05, keep=True)
    r2 = p2.add_run(pa["title"])
    r2.font.name = BODY_FONT
    r2.font.size = Pt(24)
    r2.bold = True
    r2.font.color.rgb = hx(INK)
    p3 = para(doc, 0, 10, 1.25)
    bottom_rule(p3, "3ED9A4", 12)
    add_rich(p3, pa["subtitle"], Pt(10.5), MUTED_HEX, italic=True)


def new_page(doc):
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


# ------------------------------------------------------------------ build --
def build(out: Path):
    doc = Document()
    page_setup(doc)
    style = doc.styles["Normal"]
    style.font.name = BODY_FONT
    style.font.size = Pt(10.5)
    style.font.color.rgb = hx("22384C")
    footer_text(doc)

    # cover
    for _ in range(5):
        para(doc, 0, 0)
    p = para(doc, 0, 6, 1.1)
    r = p.add_run("MSINGIAI · SAUTI · SHENG · " + DECK["version"])
    r.font.name = BODY_FONT
    r.font.size = Pt(9)
    r.bold = True
    r.font.color.rgb = hx(ACCENT)
    p = para(doc, 0, 4, 0.95)
    r = p.add_run(DECK["title"])
    r.font.name = BODY_FONT
    r.font.size = Pt(44)
    r.bold = True
    r.font.color.rgb = hx(INK)
    p = para(doc, 0, 10, 1.25)
    bottom_rule(p, "3ED9A4", 24)
    p = para(doc, 0, 8, 1.3)
    add_rich(p, DECK["subtitle"], Pt(15), "22384C")
    p = para(doc, 0, 30, 1.3)
    add_rich(p, DECK["tagline"], Pt(10.5), MUTED_HEX)
    for _ in range(8):
        para(doc, 0, 0)
    p = para(doc, 0, 4, 1.2)
    add_rich(p, DECK["author"], Pt(11), ACCENT, bold=True)
    p = para(doc, 0, 2, 1.3)
    add_rich(p, DECK["repo"], Pt(9.5), "2D7CC0")
    for c in DECK["credits"]:
        p = para(doc, 0, 2, 1.3)
        add_rich(p, c, Pt(9), MUTED_HEX)
    new_page(doc)

    # contents
    heading(doc, "Contents", 1)
    tbl = doc.add_table(rows=0, cols=2)
    for pa in PARTS:
        row = tbl.add_row()
        c0, c1 = row.cells
        c0.width = Inches(0.55)
        c1.width = Inches(5.9)
        p0 = c0.paragraphs[0]
        r0 = p0.add_run(pa["num"])
        r0.font.name = BODY_FONT
        r0.font.size = Pt(13)
        r0.bold = True
        r0.font.color.rgb = hx("B9C6D4")
        p1 = c1.paragraphs[0]
        add_rich(p1, pa["title"], Pt(11), INK, bold=True)
        p2 = c1.add_paragraph()
        p2.paragraph_format.space_after = Pt(6)
        add_rich(p2, pa["subtitle"], Pt(8.8), MUTED_HEX)
    new_page(doc)

    # parts
    for pa in PARTS:
        part_banner(doc, pa)
        for b in pa["doc_intro"]:
            block(doc, b)
        for i, sl in enumerate(pa["slides"]):
            if i > 0 or pa["doc_intro"]:
                heading(doc, sl["title"], 2)
            for b in sl["blocks"]:
                block(doc, b)
        if pa is not PARTS[-1]:
            new_page(doc)

    heading(doc, "Karibu Sheng.", 1)
    p = para(doc, 0, 10, 1.3)
    add_rich(
        p,
        "Every page in this guide has a matching file in the repository: the recipe, the Colab notebook, the "
        "evaluation report, the Gradio app and the Modal deployment.",
        Pt(10.5),
        "405669",
    )
    for line in [DECK["repo"], "huggingface.co/datasets/lyle-mlengineer/kenyan-voices", "huggingface.co/msingiai/sauti-tts-sm"]:
        p = para(doc, 0, 2, 1.25)
        r = p.add_run(line)
        r.font.name = MONO_FONT
        r.font.size = Pt(9)
        r.font.color.rgb = hx(ACCENT)

    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    return out


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    out = root / "docx" / "sauti-sheng-finetune-guide.docx"
    build(out)
    print(f"wrote {out}")
