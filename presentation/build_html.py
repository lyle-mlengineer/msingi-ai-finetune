"""Render the guide to a styled A4 PDF (via headless Chrome) and to docs/*.md.

python presentation/build_html.py
-> pdf/sauti-sheng-finetune-guide.pdf
-> docs/part-XX-*.md  and docs/README.md
"""

from __future__ import annotations

import html
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deck import CALLOUT_LABEL, DECK, PALETTE, PARTS  # noqa: E402

BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
ITAL_RE = re.compile(r"\*(.+?)\*")
CODE_RE = re.compile(r"`([^`]+)`")


def md_inline(text: str) -> str:
    s = html.escape(text)
    s = CODE_RE.sub(lambda m: f'<code class="inl">{m.group(1)}</code>', s)
    s = BOLD_RE.sub(r"<strong>\1</strong>", s)
    return ITAL_RE.sub(r"<em>\1</em>", s)


def plain(text: str) -> str:
    return ITAL_RE.sub(r"\1", BOLD_RE.sub(r"\1", CODE_RE.sub(r"\1", text)))


CSS = """
@page { size: A4; margin: 17mm 16mm 18mm 16mm; }
* { box-sizing: border-box; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body {
  margin: 0; background: #ffffff; color: #16202f;
  font-family: "Segoe UI", "Inter", system-ui, sans-serif;
  font-size: 10.2pt; line-height: 1.55;
}
h1, h2, h3 { font-weight: 650; color: #0b1421; margin: 0; }
strong { color: #0b1421; font-weight: 650; }

/* ---------- cover ---------- */
.cover {
  page-break-after: always; height: 246mm; position: relative;
  background: linear-gradient(150deg, #071019 0%, #0d2233 45%, #0a3a34 100%);
  color: #eaf4f8; padding: 22mm 18mm; margin: 0; border-radius: 4mm;
  overflow: hidden; display: flex; flex-direction: column;
}
.cover:after {
  content: ""; position: absolute; right: -40mm; top: -30mm;
  width: 150mm; height: 150mm; border-radius: 50%;
  background: radial-gradient(circle, rgba(62,217,164,.30), rgba(62,217,164,0) 68%);
}
.cover .eyebrow { font-size: 8.6pt; letter-spacing: .22em; color: #3ed9a4; font-weight: 700; }
.cover h1 { font-size: 46pt; line-height: .98; color: #fff; margin: 8mm 0 0; letter-spacing: -.02em; }
.cover .sub { font-size: 14pt; line-height: 1.35; color: #d6e6ef; margin-top: 7mm; max-width: 135mm; }
.cover .tag { font-size: 9.6pt; color: #8fb0c2; margin-top: 5mm; max-width: 128mm; }
.cover .mid { margin-top: 14mm; display: flex; gap: 3mm; }
.cover .mid .c { flex: 1; border: .5pt solid rgba(255,255,255,.16); border-radius: 2mm;
                padding: 3.4mm 3.6mm; background: rgba(255,255,255,.04); }
.cover .mid .cv { font-size: 13pt; font-weight: 750; color: #3ed9a4; line-height: 1; }
.cover .mid .cl { font-size: 7.6pt; color: #a8c2d1; margin-top: 1.6mm; line-height: 1.35; }
.cover .rule { height: 2.6pt; width: 34mm; background: #3ed9a4; margin-top: 9mm; }
.cover .meta { margin-top: auto; padding-top: 12mm; font-size: 8.4pt; color: #9fb9c8; }
.cover .meta b { color: #3ed9a4; font-weight: 600; }
.cover .meta div { margin-top: 1.4mm; }

/* ---------- toc ---------- */
.toc { page-break-after: always; }

/* ---------- print flow ---------- */
h1, h2, h3 { break-after: avoid-page; page-break-after: avoid; }
h1 + p, h2 + p, h3 + p, h1 + table, h2 + table, h3 + table,
h2 + pre, h3 + pre, h2 + .callout, h3 + .callout { break-before: avoid-page; }
p, li { orphans: 2; widows: 2; }
.toc h2 { font-size: 20pt; margin-bottom: 6mm; }
.toc ol { list-style: none; padding: 0; margin: 0; }
.toc li { display: flex; gap: 5mm; padding: 3.1mm 0; border-bottom: .3pt solid #e3e9ef; align-items: baseline; }
.toc .n { font-size: 15pt; font-weight: 700; color: #b9c6d4; width: 12mm; }
.toc .t { font-size: 11.2pt; font-weight: 600; color: #0b1421; }
.toc .s { font-size: 8.8pt; color: #6b7c8f; margin-top: .8mm; }

/* ---------- parts ---------- */
.part { page-break-before: always; }
.parthead {
  background: linear-gradient(120deg, #0b1a26, #10303f 70%, #104a41);
  color: #eaf4f8; padding: 9mm 8mm; border-radius: 3mm; margin-bottom: 7mm;
  position: relative; overflow: hidden;
}
.parthead:after {
  content: ""; position: absolute; right: -18mm; bottom: -22mm; width: 70mm; height: 70mm;
  border-radius: 50%; background: radial-gradient(circle, rgba(62,217,164,.28), rgba(62,217,164,0) 70%);
}
.parthead .num { font-size: 26pt; font-weight: 800; color: #2b6f63; line-height: 1; }
.parthead h1 { font-size: 22pt; color: #fff; margin-top: 1.5mm; line-height: 1.12; }
.parthead .sub { font-size: 10pt; color: #9fc3d3; margin-top: 2.5mm; }

h2.sec {
  font-size: 13.4pt; margin: 8mm 0 3mm; padding-left: 4mm;
  border-left: 3.2pt solid #3ed9a4; color: #0b1421; line-height: 1.2;
}
h2.sec:first-of-type { margin-top: 2mm; }
p { margin: 0 0 2.6mm; }
p.lead { font-size: 11.6pt; line-height: 1.5; color: #22384c; }
p.note { font-size: 9.4pt; color: #56687c; }

ul, ol { margin: 0 0 3mm; padding-left: 5.5mm; }
li { margin-bottom: 1.5mm; }
ul li::marker { color: #14a97c; }
ol li::marker { color: #2d7cc0; font-weight: 700; }

table { width: 100%; border-collapse: collapse; margin: 2mm 0 4mm; font-size: 9.1pt; page-break-inside: avoid; }
th { background: #eef4f8; color: #0b3a33; text-align: left; font-weight: 650;
     padding: 2mm 2.4mm; border-bottom: .6pt solid #cddbe5; }
td { padding: 1.9mm 2.4mm; border-bottom: .3pt solid #e5ecf1; vertical-align: top; }
tr:nth-child(even) td { background: #fafcfd; }

pre {
  background: #0b1520; color: #cfe3f5; padding: 3.6mm 4mm; border-radius: 2mm;
  font-family: "Cascadia Mono", "Consolas", monospace; font-size: 8.3pt; line-height: 1.42;
  white-space: pre-wrap; word-break: break-word; margin: 2.5mm 0 4mm; page-break-inside: avoid;
  border-left: 2.5pt solid #2b5f74;
}
code.inl { background: #eef3f7; padding: .3mm 1mm; border-radius: 1mm;
           font-family: "Consolas", monospace; font-size: 8.8pt; color: #164a63; }

.kv { margin: 2mm 0 4mm; }
.kv .row { display: flex; gap: 4mm; padding: 2.1mm 0; border-bottom: .3pt dotted #dbe4ec; }
.kv .k { width: 42mm; flex: none; font-weight: 650; color: #0b6b52; font-size: 9.3pt; }
.kv .v { flex: 1; }

.callout { border-radius: 2mm; padding: 3.2mm 4mm; margin: 3mm 0 4mm;
           background: #f4f9fb; border-left: 3pt solid #2d7cc0; page-break-inside: avoid; }
.callout .h { font-size: 7.8pt; letter-spacing: .16em; font-weight: 700; color: #2d7cc0; }
.callout .t { font-weight: 650; font-size: 9.9pt; margin: .8mm 0 1.4mm; color: #0b1421; }
.callout.tip, .callout.win { background: #f1faf6; border-left-color: #14a97c; }
.callout.tip .h, .callout.win .h { color: #0e8a66; }
.callout.warn { background: #fdf7ec; border-left-color: #d99b28; }
.callout.warn .h { color: #a9741a; }
.callout.risk { background: #fdf1f4; border-left-color: #d4567f; }
.callout.risk .h { color: #b23f66; }

.flow { display: flex; flex-wrap: wrap; gap: 1.6mm; margin: 3mm 0 4mm; align-items: center; }
.flow .chip { background: #eef4f8; border: .4pt solid #cddbe5; border-radius: 1.4mm;
              padding: 1.9mm 2.6mm; font-size: 8.9pt; font-weight: 600; color: #16404f; }
.flow .arw { color: #14a97c; font-weight: 700; font-size: 9pt; }

.spark { display: flex; gap: 2.4mm; margin: 3mm 0 4mm; }
.spark .card { flex: 1; background: #f4f9fb; border: .4pt solid #dbe6ee; border-radius: 2mm; padding: 3mm; }
.spark .v { font-size: 15pt; font-weight: 750; color: #0e8a66; line-height: 1; }
.spark .l { font-size: 7.8pt; color: #5d7181; margin-top: 1.2mm; line-height: 1.3; }

blockquote { margin: 3mm 0 4mm; padding: 3mm 4mm; background: #f6f8fa;
             border-left: 3pt solid #3ed9a4; font-style: italic; color: #21374a; font-size: 10.4pt; }
blockquote .by { display: block; font-style: normal; font-size: 8.6pt; color: #6b7c8f; margin-top: 1.6mm; }

.steplist { margin: 2.5mm 0 4mm; }
.steplist .step { display: flex; gap: 3.4mm; padding: 2.6mm 0; border-bottom: .3pt solid #e5ecf1; }
.steplist .idx { flex: none; width: 6.4mm; height: 6.4mm; border-radius: 50%; background: #3ed9a4;
                 color: #07131a; font-size: 8.4pt; font-weight: 700; text-align: center; line-height: 6.4mm; }
.steplist .st { font-weight: 650; font-size: 9.6pt; color: #0b1421; }
.steplist .sd { font-size: 9.2pt; color: #405569; }
.end { page-break-before: always; text-align: center; padding-top: 60mm; }
.end h2 { font-size: 26pt; }
"""


def render_block(b) -> str:
    t = b["t"]
    if t == "lead":
        return f'<p class="lead">{md_inline(b["text"])}</p>'
    if t == "p":
        return f'<p>{md_inline(b["text"])}</p>'
    if t == "bullets":
        return "<ul>" + "".join(f"<li>{md_inline(i)}</li>" for i in b["items"]) + "</ul>"
    if t == "numbered":
        return "<ol>" + "".join(f"<li>{md_inline(i)}</li>" for i in b["items"]) + "</ol>"
    if t == "kv":
        rows = "".join(
            f'<div class="row"><div class="k">{md_inline(k)}</div><div class="v">{md_inline(v)}</div></div>'
            for k, v in b["pairs"]
        )
        return f'<div class="kv">{rows}</div>'
    if t == "table":
        head = "".join(f"<th>{md_inline(str(h))}</th>" for h in b["head"])
        body = "".join(
            "<tr>" + "".join(f"<td>{md_inline(str(c))}</td>" for c in r) + "</tr>" for r in b["rows"]
        )
        return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"
    if t == "code":
        return f"<pre>{html.escape(b['text'])}</pre>"
    if t == "callout":
        return (
            f'<div class="callout {b["kind"]}"><div class="h">{CALLOUT_LABEL[b["kind"]]}</div>'
            f'<div class="t">{md_inline(b["title"])}</div><div>{md_inline(b["text"])}</div></div>'
        )
    if t == "flow":
        parts = []
        for i, s in enumerate(b["steps"]):
            parts.append(f'<span class="chip">{html.escape(s)}</span>')
            if i < len(b["steps"]) - 1:
                parts.append('<span class="arw">→</span>')
        return '<div class="flow">' + "".join(parts) + "</div>"
    if t == "steps":
        rows = "".join(
            f'<div class="step"><div class="idx">{i}</div><div><div class="st">{md_inline(ti)}</div>'
            f'<div class="sd">{md_inline(d)}</div></div></div>'
            for i, (ti, d) in enumerate(b["items"], start=1)
        )
        return f'<div class="steplist">{rows}</div>'
    if t == "quote":
        return f'<blockquote>{md_inline(b["text"])}<span class="by">— {html.escape(b["by"])}</span></blockquote>'
    if t == "spark":
        cards = "".join(
            f'<div class="card"><div class="v">{html.escape(v)}</div><div class="l">{html.escape(l)}</div></div>'
            for v, l in b["items"]
        )
        return f'<div class="spark">{cards}</div>'
    return ""


def build_html() -> str:
    out = [f"<!doctype html><html><head><meta charset='utf-8'><title>{DECK['title']}</title>",
           f"<style>{CSS}</style></head><body>"]

    # cover
    credits = "".join(f"<div>{html.escape(c)}</div>" for c in DECK["credits"])
    n_slides = 2 + len(PARTS) + sum(len(pa["slides"]) for pa in PARTS)  # title + agenda + dividers + content
    out.append(
        f"""<section class="cover">
        <div class="eyebrow">MSINGIAI · SAUTI · SHENG · {html.escape(DECK['version'].split('·')[1].strip())}</div>
        <h1>{html.escape(DECK['title'])}</h1>
        <div class="rule"></div>
        <div class="sub">{html.escape(DECK['subtitle'])}</div>
        <div class="tag">{html.escape(DECK['tagline'])}</div>
        <div class="mid">
          <div class="c"><div class="cv">{len(PARTS):02d} parts · {n_slides} slides</div><div class="cl">Beginner curriculum, from tokens to deployment</div></div>
          <div class="c"><div class="cv">1 T4 Colab</div><div class="cl">Notebook that trains, tests and hosts the model</div></div>
          <div class="c"><div class="cv">3 artefacts</div><div class="cl">PDF guide, Word document and slide deck</div></div>
        </div>
        <div class="meta"><b>{html.escape(DECK['author'])}</b><div>{html.escape(DECK['repo'])}</div>{credits}</div>
        </section>"""
    )

    # toc
    items = "".join(
        f'<li><div class="n">{pa["num"]}</div><div><div class="t">{html.escape(pa["title"])}</div>'
        f'<div class="s">{html.escape(pa["subtitle"])}</div></div></li>'
        for pa in PARTS
    )
    out.append(f'<section class="toc"><h2>Contents</h2><ol>{items}</ol></section>')

    # parts
    for pa in PARTS:
        out.append('<section class="part">')
        out.append(
            f'<div class="parthead"><div class="num">{pa["num"]}</div>'
            f'<h1>{html.escape(pa["title"])}</h1><div class="sub">{html.escape(pa["subtitle"])}</div></div>'
        )
        for b in pa["doc_intro"]:
            out.append(render_block(b))
        for i, sl in enumerate(pa["slides"]):
            if i > 0 or pa["doc_intro"]:
                out.append(f'<h2 class="sec">{html.escape(sl["title"])}</h2>')
            for b in sl["blocks"]:
                out.append(render_block(b))
        out.append("</section>")

    out.append(
        f'<section class="end"><h2>Karibu Sheng.</h2>'
        f'<p style="max-width:130mm;margin:8mm auto 0;color:#4a5f72">'
        f"Every page in this guide has a matching file in the repository: the recipe, the Colab notebook, "
        f"the evaluation report, the Gradio app and the Modal deployment.</p>"
        f'<pre style="text-align:left;max-width:118mm;margin:10mm auto 0">{html.escape(chr(10).join([DECK["repo"], "huggingface.co/datasets/lyle-mlengineer/kenyan-voices", "huggingface.co/msingiai/sauti-tts-sm"]))}</pre>'
        f"</section>"
    )
    out.append("</body></html>")
    return "".join(out)


# ------------------------------------------------------------------- docs --
def md_block(b) -> str:
    t = b["t"]
    if t == "lead":
        return f"*{b['text']}*\n"
    if t == "p":
        return b["text"] + "\n"
    if t == "bullets":
        return "\n".join(f"- {i}" for i in b["items"]) + "\n"
    if t == "numbered":
        return "\n".join(f"{n}. {i}" for n, i in enumerate(b["items"], 1)) + "\n"
    if t == "kv":
        return "\n".join(f"- **{k}** — {v}" for k, v in b["pairs"]) + "\n"
    if t == "table":
        head = "| " + " | ".join(str(h) for h in b["head"]) + " |"
        sep = "| " + " | ".join("---" for _ in b["head"]) + " |"
        rows = "\n".join("| " + " | ".join(str(c) for c in r) + " |" for r in b["rows"])
        return f"{head}\n{sep}\n{rows}\n"
    if t == "code":
        return f"```{b['lang']}\n{b['text']}\n```\n"
    if t == "callout":
        return f"> **{CALLOUT_LABEL[b['kind']]} — {b['title']}**\n>\n> {b['text']}\n"
    if t == "flow":
        return " → ".join(f"`{s}`" for s in b["steps"]) + "\n"
    if t == "steps":
        return "\n".join(f"{n}. **{ti}** — {d}" for n, (ti, d) in enumerate(b["items"], 1)) + "\n"
    if t == "quote":
        return f"> *{b['text']}*\n>\n> — {b['by']}\n"
    if t == "spark":
        return "\n".join(f"- **{v}** — {l}" for v, l in b["items"]) + "\n"
    return ""


def build_md(outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    index = ["# " + DECK["title"], "", DECK["subtitle"], "", f"*{DECK['tagline']}*", "", "## Parts", ""]
    written = []
    for pa in PARTS:
        slug = pa["id"].replace("_", "-")
        fname = f"part-{pa['num']}-{slug}.md"
        lines = [f"# {pa['num']} · {pa['title']}", "", f"*{pa['subtitle']}*", ""]
        for b in pa["doc_intro"]:
            lines.append(md_block(b))
        for i, sl in enumerate(pa["slides"]):
            if i > 0 or pa["doc_intro"]:
                lines.append(f"## {sl['title']}")
                lines.append("")
            for b in sl["blocks"]:
                lines.append(md_block(b))
        (outdir / fname).write_text("\n".join(lines), encoding="utf-8")
        index.append(f"{pa['num']}. [{pa['title']}]({fname}) — {pa['subtitle']}")
        written.append(fname)
    (outdir / "README.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    return written


# ------------------------------------------------------------------- pdf ---
def make_pdf(html_path: Path, pdf_path: Path):
    from playwright.sync_api import sync_playwright

    footer = (
        '<div style="font-family:Segoe UI,sans-serif;font-size:7.6pt;color:#8a9aa8;width:100%;'
        'padding:0 16mm;display:flex;justify-content:space-between;">'
        "<span>Sauti ya Sheng · fine-tuning MsingiAI Sauti for Sheng and Kenyan languages</span>"
        '<span><span class="pageNumber"></span> / <span class="totalPages"></span></span></div>'
    )
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page()
        page.goto(html_path.resolve().as_uri(), wait_until="load")
        page.emulate_media(media="print")
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        page.pdf(
            path=str(pdf_path),
            format="A4",
            print_background=True,
            display_header_footer=True,
            header_template="<div></div>",
            footer_template=footer,
            margin={"top": "17mm", "bottom": "18mm", "left": "16mm", "right": "16mm"},
        )
        browser.close()


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    out_html = root / "presentation" / "guide.html"
    out_html.write_text(build_html(), encoding="utf-8")
    print(f"wrote {out_html}")
    md_files = build_md(root / "docs")
    print(f"wrote {len(md_files)} docs files + docs/README.md")
    make_pdf(out_html, root / "pdf" / "sauti-sheng-finetune-guide.pdf")
    print(f"wrote {root / 'pdf' / 'sauti-sheng-finetune-guide.pdf'}")
