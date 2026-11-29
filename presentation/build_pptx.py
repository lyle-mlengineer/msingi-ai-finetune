"""Render the deck to a styled 16:9 PPTX.

python presentation/build_pptx.py
-> slides/sauti-sheng-finetune.pptx
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deck import CALLOUT_ACCENT, CALLOUT_LABEL, DECK, INK_2, INK_3, PALETTE, PARTS  # noqa: E402

W, H = Inches(13.333), Inches(7.5)
MARGIN = Inches(0.85)
CONTENT_W = W - 2 * MARGIN

BODY_FONT = "Segoe UI"
MONO_FONT = "Consolas"


def rgb(hexstr: str) -> RGBColor:
    hexstr = hexstr.lstrip("#")
    return RGBColor(int(hexstr[0:2], 16), int(hexstr[2:4], 16), int(hexstr[4:6], 16))


C = {k: rgb(v) for k, v in PALETTE.items()}
C["white"] = rgb("FFFFFF")
C["ink_2"] = rgb("#" + INK_2)
C["ink_3"] = rgb("#" + INK_3)

BODY = Pt(15)
SMALL = Pt(12.5)
CODE = Pt(11.5)

# Per-slide fit factor. content() lowers this until a slide's body fits the frame,
# so a long code listing shrinks instead of running under the footer.
S = {"k": 1.0}


def pt(v):
    return Pt(round(v * S["k"], 1))


# --------------------------------------------------------------- helpers --
def blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def rect(slide, x, y, w, h, fill=None, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06):
    sh = slide.shapes.add_shape(shape, Emu(int(x)), Emu(int(y)), Emu(int(w)), Emu(int(h)))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        try:
            sh.adjustments[0] = radius
        except Exception:
            pass
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
        sh.line.width = Pt(1)
    sh.shadow.inherit = False
    sh.text_frame.word_wrap = True
    return sh


def textbox(slide, x, y, w, h, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Emu(int(x)), Emu(int(y)), Emu(int(w)), Emu(int(h)))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    return tf


def para(tf, first=False, space_before=0, space_after=0, line=1.18, align=PP_ALIGN.LEFT):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.space_before = Pt(space_before)
    p.space_after = Pt(space_after)
    p.line_spacing = line
    p.alignment = align
    return p


BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
TOKEN_RE = re.compile(r"\*\*(.+?)\*\*|\*(.+?)\*|`([^`]+)`", re.S)


def runs(p, text, size, color, bold=False, font=BODY_FONT, italic=False):
    """Add text to paragraph, honouring **bold** and *italic* spans."""
    pos = 0
    runs_out = []

    def emit(txt, is_bold, is_italic, mono=False):
        r = p.add_run()
        r.text = txt
        r.font.size = Pt(round(size.pt * 0.94, 1)) if mono else size
        r.font.name = MONO_FONT if mono else font
        r.font.bold = is_bold
        r.font.italic = is_italic
        r.font.color.rgb = color
        runs_out.append(r)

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
    return runs_out


def plain(text):
    return TOKEN_RE.sub(lambda m: m.group(1) or m.group(2) or m.group(3), text)


def est_lines(text, width_in, size_pt):
    """Rough wrap estimate. Segoe UI averages ~0.50em per glyph, bold ~0.56em, and
    renderers substitute fonts freely, so estimate with 0.56em and never undercount."""
    cpl = max(8, int(width_in * 72 / (size_pt * 0.56)))
    total = 0
    for chunk in plain(text).split("\n"):
        total += max(1, -(-len(chunk) // cpl))
    return total


def block_height(b, width_in, k=None):
    """Estimate rendered height of a block, in inches, at the current fit factor."""
    k = S["k"] if k is None else k
    t = b["t"]
    if t == "lead":
        return k * (0.28 + est_lines(b["text"], width_in, 17 * k) * 0.30)
    if t == "p":
        return k * (0.14 + est_lines(b["text"], width_in, 15 * k) * 0.26)
    if t == "bullets":
        return k * (0.10 + sum(0.10 + est_lines(i, width_in - 0.32, 15 * k) * 0.255 for i in b["items"]))
    if t == "numbered":
        return k * (0.10 + sum(0.10 + est_lines(i, width_in - 0.42, 15 * k) * 0.255 for i in b["items"]))
    if t == "kv":
        return k * (0.10 + sum(0.16 + est_lines(v, width_in - 2.75, 13.5 * k) * 0.225 for _, v in b["pairs"]))
    if t == "table":
        ncol = max(1, len(b["head"]))
        rows = [max(est_lines(str(c), width_in / ncol - 0.2, 12.5 * k) for c in r) for r in b["rows"]]
        # cell margins + wrapping make real rows taller than the naive line count
        return k * (0.40 + 0.34 * 1 + sum(max(0.32, 0.10 + n * 0.22) for n in rows))
    if t == "code":
        cpl = max(10, int((width_in - 0.45) * 72 / (11.5 * k * 0.52)))
        rows = sum(max(1, -(-len(line) // cpl)) for line in b["text"].split("\n"))
        return k * (0.42 + rows * 0.19)
    if t == "callout":
        return k * (0.48 + est_lines(b["text"], width_in - 0.55, 13 * k) * 0.225)
    if t == "flow":
        return k * 0.92
    if t == "steps":
        return k * (0.10 + sum(0.22 + est_lines(d, width_in - 0.75, 13 * k) * 0.225 for _, d in b["items"]))
    if t == "quote":
        return k * (0.42 + est_lines(b["text"], width_in - 0.7, 17 * k) * 0.30)
    if t == "spark":
        return k * 0.95
    return k * 0.4


# ------------------------------------------------------------------ chrome --
def chrome(slide, label, page):
    """Footer rule + labels."""
    rect(slide, MARGIN, H - Inches(0.62), CONTENT_W, Emu(9525), fill=C["line"], shape=MSO_SHAPE.RECTANGLE)
    tf = textbox(slide, MARGIN, H - Inches(0.48), CONTENT_W / 2, Inches(0.3))
    p = para(tf, first=True)
    r = p.add_run()
    r.text = label
    r.font.size, r.font.name = Pt(9.5), BODY_FONT
    r.font.color.rgb = C["muted"]
    tf2 = textbox(slide, W - MARGIN - Inches(1.2), H - Inches(0.48), Inches(1.2), Inches(0.3))
    p2 = para(tf2, first=True, align=PP_ALIGN.RIGHT)
    r2 = p2.add_run()
    r2.text = f"{page:02d}"
    r2.font.size, r2.font.name = Pt(9.5), BODY_FONT
    r2.font.color.rgb = C["mint"]


def backdrop(slide):
    rect(slide, 0, 0, W, H, fill=C["ink"], shape=MSO_SHAPE.RECTANGLE)


# ------------------------------------------------------------- block render --
def draw_block(slide, b, x, y, w):
    """Draw one block, return height used (EMU)."""
    t = b["t"]
    w_in = w / 914400

    if t == "lead":
        tf = textbox(slide, x, y, w, Emu(int(Inches(block_height(b, w_in)))))
        p = para(tf, first=True, line=1.22)
        runs(p, b["text"], pt(17), C["text"])
        return Inches(block_height(b, w_in))

    if t == "p":
        tf = textbox(slide, x, y, w, Emu(int(Inches(block_height(b, w_in)))))
        p = para(tf, first=True)
        runs(p, b["text"], pt(15), C["muted"])
        return Inches(block_height(b, w_in))

    if t in ("bullets", "numbered"):
        h = block_height(b, w_in)
        tf = textbox(slide, x, y, w, Emu(int(Inches(h))))
        first = True
        for i, item in enumerate(b["items"], start=1):
            p = para(tf, first=first, space_after=6, line=1.16)
            first = False
            marker = f"{i:02d}  " if t == "numbered" else "▸  "
            r = p.add_run()
            r.text = marker
            r.font.size, r.font.name = pt(15), MONO_FONT if t == "numbered" else BODY_FONT
            r.font.bold = True
            r.font.color.rgb = C["mint"] if t == "bullets" else C["sky"]
            runs(p, item, pt(15), C["text"])
        return Inches(h)

    if t == "kv":
        h = block_height(b, w_in)
        yc = y
        for k, v in b["pairs"]:
            kh = Inches(0.30)
            tf = textbox(slide, x, yc, Inches(2.55), kh)
            p = para(tf, first=True, line=1.1)
            r = p.add_run()
            r.text = k
            r.font.size, r.font.name = pt(13.5), BODY_FONT
            r.font.bold = True
            r.font.color.rgb = C["mint"]
            vh = Inches(0.16 + est_lines(v, w_in - 2.75, 13.5) * 0.225)
            tf2 = textbox(slide, x + Inches(2.72), yc, w - Inches(2.72), vh)
            p2 = para(tf2, first=True, line=1.14)
            runs(p2, v, pt(13.5), C["text"])
            yc += max(kh, vh) + Inches(0.13)
        return Inches(h)

    if t == "table":
        ncol = len(b["head"])
        h = block_height(b, w_in)
        rows = len(b["rows"]) + 1
        tbl_h = Inches(h)
        shape = slide.shapes.add_table(rows, ncol, Emu(int(x)), Emu(int(y)), Emu(int(w)), Emu(int(tbl_h)))
        tbl = shape.table
        tbl.first_row = True
        col_w = int(w / ncol)
        for j in range(ncol):
            tbl.columns[j].width = Emu(col_w)
        head_rh = Inches(0.34)
        tbl.rows[0].height = Emu(int(head_rh))
        for j, cell_text in enumerate(b["head"]):
            cell = tbl.cell(0, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = C["raised"]
            cell.margin_left = cell.margin_right = Inches(0.09)
            cell.margin_top = cell.margin_bottom = Inches(0.04)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            r = p.add_run()
            r.text = str(cell_text)
            r.font.size, r.font.bold, r.font.name = pt(12), True, BODY_FONT
            r.font.color.rgb = C["mint"]
        for i, row in enumerate(b["rows"], start=1):
            rh = Inches(max(0.30, 0.10 + max(est_lines(str(c), w_in / ncol - 0.2, 12) * 0.21 for c in row)))
            tbl.rows[i].height = Emu(int(rh))
            for j, val in enumerate(row):
                cell = tbl.cell(i, j)
                cell.fill.solid()
                cell.fill.fore_color.rgb = C["panel"] if i % 2 else C["ink_2"]
                cell.margin_left = cell.margin_right = Inches(0.09)
                cell.margin_top = cell.margin_bottom = Inches(0.035)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                tf = cell.text_frame
                tf.word_wrap = True
                p = tf.paragraphs[0]
                runs(p, str(val), pt(12), C["text"])
        return Inches(h)

    if t == "code":
        h = block_height(b, w_in)
        box = rect(slide, x, y, w, Emu(int(Inches(h))), fill=C["ink_2"], line=C["line"], radius=0.03)
        tf = box.text_frame
        tf.margin_left = Inches(0.18)
        tf.margin_right = Inches(0.12)
        tf.margin_top = Inches(0.11)
        tf.margin_bottom = Inches(0.08)
        tf.vertical_anchor = MSO_ANCHOR.TOP
        lines = b["text"].split("\n")
        for i, line in enumerate(lines):
            p = para(tf, first=(i == 0), line=0.98, space_after=0)
            r = p.add_run()
            r.text = line if line else " "
            r.font.size, r.font.name = pt(11.5), MONO_FONT
            stripped = line.strip()
            if stripped.startswith("#") or stripped.startswith("//"):
                r.font.color.rgb = C["muted"]
            elif stripped.startswith("#"):
                r.font.color.rgb = C["muted"]
            else:
                r.font.color.rgb = rgb("CFE3F5")
        return Inches(h)

    if t == "callout":
        acc = C[rgb_key(CALLOUT_ACCENT[b["kind"]])]
        h = block_height(b, w_in)
        rect(slide, x, y, w, Emu(int(Inches(h))), fill=C["ink_2"], line=C["line"], radius=0.05)
        rect(slide, x, y + Inches(0.10), Inches(0.055), Emu(int(Inches(h - 0.20))), fill=acc, shape=MSO_SHAPE.RECTANGLE)
        tf = textbox(slide, x + Inches(0.30), y + Inches(0.12), w - Inches(0.55), Inches(h - 0.2))
        p = para(tf, first=True, space_after=3)
        r = p.add_run()
        r.text = CALLOUT_LABEL[b["kind"]] + "  ·  " + b["title"]
        r.font.size, r.font.bold, r.font.name = pt(10), True, BODY_FONT
        r.font.color.rgb = acc
        p2 = para(tf, line=1.16)
        runs(p2, b["text"], pt(13), C["text"])
        return Inches(h)

    if t == "flow":
        n = len(b["steps"])
        gap = Inches(0.16)
        chip_w = int((w - gap * (n - 1)) / n)
        chip_h = Inches(0.98)
        for i, s in enumerate(b["steps"]):
            cx = x + i * (chip_w + gap)
            sh = rect(slide, cx, y, Emu(chip_w), chip_h, fill=C["raised"], line=C["line"], radius=0.09)
            tf = sh.text_frame
            tf.margin_left = tf.margin_right = Inches(0.08)
            tf.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER
            p.line_spacing = 1.05
            r = p.add_run()
            r.text = s
            r.font.size, r.font.name = pt(11.5), BODY_FONT
            r.font.color.rgb = C["text"]
            if i < n - 1:
                ax = cx + chip_w + Inches(0.015)
                tf2 = textbox(slide, ax, y + Inches(0.32), gap, Inches(0.3))
                p2 = para(tf2, first=True, align=PP_ALIGN.CENTER)
                r2 = p2.add_run()
                r2.text = "→"
                r2.font.size, r2.font.name = pt(13), BODY_FONT
                r2.font.color.rgb = C["mint"]
        return chip_h

    if t == "steps":
        h = block_height(b, w_in)
        yc = y
        for i, (title, detail) in enumerate(b["items"], start=1):
            dh = Inches(est_lines(detail, w_in - 0.85, 12.5) * 0.215)
            row_h = max(Inches(0.52), dh + Inches(0.24))
            rect(slide, x, yc, w, row_h, fill=C["panel"], line=C["line"], radius=0.06)
            num = rect(slide, x + Inches(0.14), yc + Inches(0.12), Inches(0.28), Inches(0.28), fill=C["mint"], radius=0.5)
            ntf = num.text_frame
            ntf.margin_left = ntf.margin_right = 0
            ntf.margin_top = ntf.margin_bottom = 0
            ntf.vertical_anchor = MSO_ANCHOR.MIDDLE
            np_ = ntf.paragraphs[0]
            np_.alignment = PP_ALIGN.CENTER
            nr = np_.add_run()
            nr.text = str(i)
            nr.font.size, nr.font.bold, nr.font.name = pt(11), True, BODY_FONT
            nr.font.color.rgb = C["ink"]
            tf = textbox(slide, x + Inches(0.55), yc + Inches(0.09), w - Inches(0.75), row_h - Inches(0.14))
            p = para(tf, first=True, space_after=1)
            r = p.add_run()
            r.text = title
            r.font.size, r.font.bold, r.font.name = pt(13.5), True, BODY_FONT
            r.font.color.rgb = C["mint"]
            p2 = para(tf, line=1.12)
            runs(p2, detail, pt(12.5), C["text"])
            yc += row_h + Inches(0.10)
        return Inches(h)

    if t == "quote":
        h = block_height(b, w_in)
        tf = textbox(slide, x + Inches(0.06), y, w - Inches(0.2), Emu(int(Inches(h))))
        p = para(tf, first=True, line=1.24, space_after=4)
        runs(p, b["text"], pt(17), C["text"], italic=True)
        p2 = para(tf, line=1.1)
        r = p2.add_run()
        r.text = "— " + b["by"]
        r.font.size, r.font.name = pt(11.5), BODY_FONT
        r.font.color.rgb = C["mint"]
        return Inches(h)

    if t == "spark":
        n = len(b["items"])
        gap = Inches(0.14)
        cw = int((w - gap * (n - 1)) / n)
        for i, (val, lab) in enumerate(b["items"]):
            cx = x + i * (cw + gap)
            rect(slide, cx, y, Emu(cw), Inches(0.86), fill=C["ink_2"], line=C["line"], radius=0.08)
            tf = textbox(slide, cx + Inches(0.14), y + Inches(0.13), cw - Inches(0.28), Inches(0.6))
            p = para(tf, first=True, line=1.0, space_after=2)
            r = p.add_run()
            r.text = val
            r.font.size, r.font.bold, r.font.name = pt(20), True, BODY_FONT
            r.font.color.rgb = C["mint"]
            p2 = para(tf, line=1.05)
            r2 = p2.add_run()
            r2.text = lab
            r2.font.size, r2.font.name = pt(10.5), BODY_FONT
            r2.font.color.rgb = C["muted"]
        return Inches(0.86)

    return Inches(0.2)


def rgb_key(hexstr):
    for k, v in PALETTE.items():
        if v.lstrip("#").upper() == hexstr.lstrip("#").upper():
            return k
    return "mint"


# --------------------------------------------------------------- slides ----
def cover(prs):
    s = blank(prs)
    backdrop(s)
    rect(s, Inches(0), Inches(0), Inches(0.22), H, fill=C["mint"], shape=MSO_SHAPE.RECTANGLE)
    rect(s, Inches(0.9), Inches(1.05), Inches(1.5), Inches(0.05), fill=C["mint"], shape=MSO_SHAPE.RECTANGLE)

    tf = textbox(s, Inches(0.9), Inches(1.35), Inches(10.6), Inches(0.9))
    p = para(tf, first=True)
    r = p.add_run()
    r.text = "MSINGIAI · SAUTI · SHENG"
    r.font.size, r.font.bold, r.font.name = Pt(13), True, BODY_FONT
    r.font.color.rgb = C["mint"]

    tf = textbox(s, Inches(0.9), Inches(1.95), Inches(11.0), Inches(2.1))
    p = para(tf, first=True, line=0.95)
    r = p.add_run()
    r.text = "Sauti ya Sheng"
    r.font.size, r.font.bold, r.font.name = Pt(66), True, BODY_FONT
    r.font.color.rgb = C["white"]

    tf = textbox(s, Inches(0.9), Inches(3.95), Inches(9.4), Inches(1.4))
    p = para(tf, first=True, line=1.24)
    r = p.add_run()
    r.text = DECK["subtitle"]
    r.font.size, r.font.name = Pt(21), BODY_FONT
    r.font.color.rgb = C["text"]

    tf = textbox(s, Inches(0.9), Inches(5.25), Inches(9.6), Inches(0.9))
    p = para(tf, first=True, line=1.25)
    r = p.add_run()
    r.text = DECK["tagline"]
    r.font.size, r.font.name = Pt(13.5), BODY_FONT
    r.font.color.rgb = C["muted"]

    rect(s, Inches(0.9), Inches(6.28), Inches(11.5), Emu(9525), fill=C["line"], shape=MSO_SHAPE.RECTANGLE)
    tf = textbox(s, Inches(0.9), Inches(6.45), Inches(11.5), Inches(0.7))
    p = para(tf, first=True, line=1.2)
    r = p.add_run()
    r.text = "  ·  ".join(DECK["credits"])
    r.font.size, r.font.name = Pt(10), BODY_FONT
    r.font.color.rgb = C["muted"]
    p2 = para(tf, line=1.2)
    r2 = p2.add_run()
    r2.text = f"{DECK['author']}   ·   {DECK['version']}   ·   {DECK['repo']}"
    r2.font.size, r2.font.name = Pt(10), BODY_FONT
    r2.font.color.rgb = C["sky"]
    return s


def section(prs, pa, page):
    s = blank(prs)
    backdrop(s)
    rect(s, Inches(0), Inches(0), Inches(0.16), H, fill=C["sky"], shape=MSO_SHAPE.RECTANGLE)
    tf = textbox(s, Inches(0.95), Inches(2.05), Inches(3.0), Inches(1.6))
    p = para(tf, first=True, line=0.9)
    r = p.add_run()
    r.text = pa["num"]
    r.font.size, r.font.bold, r.font.name = Pt(104), True, BODY_FONT
    r.font.color.rgb = C["raised"]

    tf = textbox(s, Inches(0.95), Inches(2.62), Inches(11.0), Inches(1.1))
    p = para(tf, first=True, line=1.05)
    r = p.add_run()
    r.text = pa["title"]
    r.font.size, r.font.bold, r.font.name = Pt(40), True, BODY_FONT
    r.font.color.rgb = C["white"]

    rect(s, Inches(0.95), Inches(3.78), Inches(1.2), Inches(0.045), fill=C["mint"], shape=MSO_SHAPE.RECTANGLE)
    tf = textbox(s, Inches(0.95), Inches(4.0), Inches(9.6), Inches(0.9))
    p = para(tf, first=True, line=1.25)
    r = p.add_run()
    r.text = pa["subtitle"]
    r.font.size, r.font.name = Pt(17), BODY_FONT
    r.font.color.rgb = C["muted"]

    tf = textbox(s, Inches(0.95), H - Inches(1.0), Inches(11.0), Inches(0.4))
    p = para(tf, first=True)
    r = p.add_run()
    r.text = f"PART {pa['num']} OF 09   ·   {len(pa['slides'])} SLIDES"
    r.font.size, r.font.name = Pt(9.5), BODY_FONT
    r.font.color.rgb = C["muted"]
    tf2 = textbox(s, W - MARGIN - Inches(1.2), H - Inches(1.0), Inches(1.2), Inches(0.3))
    p2 = para(tf2, first=True, align=PP_ALIGN.RIGHT)
    r2 = p2.add_run()
    r2.text = f"{page:02d}"
    r2.font.size, r2.font.name = Pt(9.5), BODY_FONT
    r2.font.color.rgb = C["sky"]
    return s


def v_nudge(need_in: float, avail) -> int:
    """Push sparse content down a little so it does not sit jammed under the rule.

    Full centring reads as a mistake on a 16:9 deck; a ~45% nudge, capped, is enough
    to balance a short slide without making the title float away from its body.
    """
    slack_in = avail / 914400 - need_in
    return Inches(max(0.0, min(1.15, slack_in * 0.45)))


def split_tall_code(blocks, avail_in, col_w_in):
    """Break a code block that is taller than the frame into stacked halves.

    A 40-line listing cannot be balanced against anything else, so without this the whole
    slide would shrink to 9 pt. Two code panels at full size read far better.
    """
    out = []
    for b in blocks:
        if b["t"] != "code":
            out.append(b)
            continue
        lines = b["text"].split("\n")
        h = block_height(b, col_w_in)
        if h <= avail_in * 0.98 or len(lines) < 12:
            out.append(b)
            continue
        chunks = max(2, -(-int(h) // max(1, int(avail_in * 0.98))))
        chunks = min(chunks, 3)
        per = -(-len(lines) // chunks)
        for j in range(0, len(lines), per):
            out.append({**b, "text": "\n".join(lines[j : j + per]), "_part": True})
    return out


def plan_layout(blocks, avail_in):
    """Decide single vs two columns at the current fit factor; return (mode, cols, height_in)."""
    w_full = CONTENT_W / 914400 - 0.1
    col_w_in = (CONTENT_W - Inches(0.45)) / 2 / 914400

    need = sum(block_height(b, w_full) for b in blocks) + 0.16 * max(0, len(blocks) - 1)
    if need <= avail_in:
        return "single", None, need

    # a table needs the full width: at half width its cells wrap twice as often and it
    # grows taller than the column, so shrink the slide instead of stacking it
    if any(b["t"] == "table" for b in blocks):
        return "single", None, need

    blocks = split_tall_code(blocks, avail_in, col_w_in)
    heights = [block_height(b, col_w_in) for b in blocks]
    half = sum(heights) / 2
    left, right, acc = [], [], 0.0
    for b, hb in zip(blocks, heights):
        if not left or acc + hb <= half:
            left.append(b)
            acc += hb
        else:
            right.append(b)
    if not right:
        left, right = blocks[: len(blocks) // 2], blocks[len(blocks) // 2 :]

    def col_h(col):
        return sum(block_height(b, col_w_in) for b in col) + 0.16 * max(0, len(col) - 1)

    lh, rh = col_h(left), col_h(right)
    # try shifting one block across when that even the columns out
    for _ in range(2):
        if lh > rh and len(left) > 1:
            cand = left[:-1], [left[-1], *right]
            cl, cr = col_h(cand[0]), col_h(cand[1])
            if max(cl, cr) < max(lh, rh) - 0.05:
                left, right, lh, rh = cand[0], cand[1], cl, cr
                continue
        if rh > lh and len(right) > 1:
            cand = [*left, right[0]], right[1:]
            cl, cr = col_h(cand[0]), col_h(cand[1])
            if max(cl, cr) < max(lh, rh) - 0.05:
                left, right, lh, rh = cand[0], cand[1], cl, cr
                continue
        break
    return "two", (left, right), max(lh, rh)


def content(prs, pa, sl, page):
    s = blank(prs)
    backdrop(s)
    rect(s, Inches(0), Inches(0), Inches(0.1), H, fill=C["line"], shape=MSO_SHAPE.RECTANGLE)

    # header
    tf = textbox(s, MARGIN, Inches(0.46), CONTENT_W, Inches(0.3))
    p = para(tf, first=True)
    r = p.add_run()
    r.text = f"PART {pa['num']}  ·  {pa['title'].upper()}"
    r.font.size, r.font.name = Pt(9.5), BODY_FONT
    r.font.color.rgb = C["mint"]

    tf = textbox(s, MARGIN, Inches(0.76), CONTENT_W, Inches(0.72))
    p = para(tf, first=True, line=1.0)
    r = p.add_run()
    r.text = sl["title"]
    r.font.size, r.font.bold, r.font.name = Pt(30), True, BODY_FONT
    r.font.color.rgb = C["white"]

    rect(s, MARGIN, Inches(1.55), CONTENT_W, Emu(9525), fill=C["line"], shape=MSO_SHAPE.RECTANGLE)

    # body layout
    top = Inches(1.78)
    avail = H - top - Inches(0.78)
    avail_safe = avail - Inches(0.20)  # keep a little air above the footer rule
    avail_in = avail_safe / 914400
    blocks = sl["blocks"]

    # shrink to fit: try k = 1.0, 0.96, ... until the body fits the frame
    mode, cols, worst, k_used = "single", None, 1e9, 1.0
    for i in range(13):
        k = round(1.0 - 0.04 * i, 2)
        S["k"] = k
        mode, cols, worst = plan_layout(blocks, avail_in)
        k_used = k
        if worst <= avail_in or k <= 0.52:
            break
    S["k"] = k_used

    if mode == "two":
        left, right = cols
        col_w = int((CONTENT_W - Inches(0.45)) / 2)
        y = top + v_nudge(worst, avail_safe)
        for b in left:
            y += draw_block(s, b, MARGIN, y, col_w) + Inches(0.16)
        y = top + v_nudge(worst, avail_safe)
        for b in right:
            y += draw_block(s, b, MARGIN + col_w + Inches(0.45), y, col_w) + Inches(0.16)
    else:
        y = top + v_nudge(worst, avail_safe)
        for b in blocks:
            y += draw_block(s, b, MARGIN, y, CONTENT_W) + Inches(0.17)
    S["k"] = 1.0

    chrome(s, f"Sauti ya Sheng  ·  fine-tuning MsingiAI Sauti for Sheng", page)
    return s


def closing(prs, page):
    s = blank(prs)
    backdrop(s)
    rect(s, Inches(0), Inches(0), Inches(0.22), H, fill=C["mint"], shape=MSO_SHAPE.RECTANGLE)
    tf = textbox(s, Inches(0.95), Inches(2.0), Inches(11.0), Inches(1.4))
    p = para(tf, first=True, line=1.0)
    r = p.add_run()
    r.text = "Karibu Sheng."
    r.font.size, r.font.bold, r.font.name = Pt(58), True, BODY_FONT
    r.font.color.rgb = C["white"]
    tf = textbox(s, Inches(0.95), Inches(3.35), Inches(10.4), Inches(1.2))
    p = para(tf, first=True, line=1.28)
    r = p.add_run()
    r.text = "Everything in this deck has a matching file: the recipe, the notebook, the evaluation report, the app and the Modal deployment."
    r.font.size, r.font.name = Pt(17), BODY_FONT
    r.font.color.rgb = C["text"]
    tf = textbox(s, Inches(0.95), Inches(4.65), Inches(10.4), Inches(1.3))
    for i, line in enumerate(
        [
            "github.com/lyle-mlengineer/msingi-ai-finetune",
            "huggingface.co/datasets/lyle-mlengineer/kenyan-voices",
            "huggingface.co/msingiai/sauti-tts-sm",
        ]
    ):
        p = para(tf, first=(i == 0), line=1.35)
        r = p.add_run()
        r.text = line
        r.font.size, r.font.name = Pt(13), MONO_FONT
        r.font.color.rgb = C["mint"]
    tf = textbox(s, Inches(0.95), H - Inches(0.9), Inches(11.0), Inches(0.3))
    p = para(tf, first=True)
    r = p.add_run()
    r.text = f"{DECK['author']}  ·  {DECK['version']}"
    r.font.size, r.font.name = Pt(10), BODY_FONT
    r.font.color.rgb = C["muted"]
    return s


# ------------------------------------------------------------------ build --
def build(out: Path):
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H
    page = 1
    cover(prs)
    page += 1
    for pa in PARTS:
        section(prs, pa, page)
        page += 1
        for sl in pa["slides"]:
            content(prs, pa, sl, page)
            page += 1
    closing(prs, page)
    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out))
    return page


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    out = root / "slides" / "sauti-sheng-finetune.pptx"
    n = build(out)
    print(f"wrote {out}  ({n} slides)")
