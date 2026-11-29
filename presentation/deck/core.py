"""Content model for the Sauti Sheng deck.

One single source of truth feeds three artefacts:

    presentation/build_pptx.py   -> slides/sauti-sheng-finetune.pptx
    presentation/build_html.py   -> pdf/sauti-sheng-finetune-guide.pdf
    presentation/build_docx.py   -> docx/sauti-sheng-finetune-guide.docx
    presentation/build_docs.py   -> docs/*.md

A *part* is a chapter. A part holds *slides*; a slide holds *blocks*.
The document renderers flatten parts -> slides -> blocks, so nothing is
written twice.

Block kinds
-----------
lead      short opening paragraph, larger type
p         paragraph
bullets   bullet list
numbered  ordered list
kv        two column definition / fact list
table     head + rows
code      monospace block
callout   kind in {tip, warn, note, win}, title + text
flow      horizontal process diagram (chips with arrows)
steps     vertical numbered cards with a title + detail (good for recipes)
quote     pull quote
spark     small stat row: list of (value, label)
"""

from __future__ import annotations

# ---------------------------------------------------------------- palette --
INK = "0A0F1E"          # page background
INK_2 = "111A2C"        # panel
INK_3 = "18243A"        # raised panel
LINE = "24344F"         # hairlines
TEXT = "E9F1F8"
MUTED = "93A6BF"
MINT = "3ED9A4"         # Sheng accent (primary)
SKY = "59A9FF"
AMBER = "F5B84C"
ROSE = "F2789F"
VIOLET = "A98BFF"
WHITE = "FFFFFF"

PALETTE = {
    "ink": "#" + INK,
    "panel": "#" + INK_2,
    "raised": "#" + INK_3,
    "line": "#" + LINE,
    "text": "#" + TEXT,
    "muted": "#" + MUTED,
    "mint": "#" + MINT,
    "sky": "#" + SKY,
    "amber": "#" + AMBER,
    "rose": "#" + ROSE,
    "violet": "#" + VIOLET,
}

CALLOUT_ACCENT = {
    "tip": MINT,
    "win": MINT,
    "warn": AMBER,
    "note": SKY,
    "risk": ROSE,
}

CALLOUT_LABEL = {
    "tip": "TIP",
    "win": "WHAT GOOD LOOKS LIKE",
    "warn": "WATCH OUT",
    "note": "NOTE",
    "risk": "RISK",
}


# ------------------------------------------------------------- helpers ----
def lead(text):
    return {"t": "lead", "text": text}


def p(text):
    return {"t": "p", "text": text}


def bullets(*items):
    return {"t": "bullets", "items": list(items)}


def numbered(*items):
    return {"t": "numbered", "items": list(items)}


def kv(*pairs):
    return {"t": "kv", "pairs": [tuple(x) for x in pairs]}


def table(head, *rows):
    return {"t": "table", "head": list(head), "rows": [list(r) for r in rows]}


def code(text, lang="bash"):
    return {"t": "code", "lang": lang, "text": text.strip("\n")}


def callout(kind, title, text):
    return {"t": "callout", "kind": kind, "title": title, "text": text}


def flow(*steps):
    return {"t": "flow", "steps": list(steps)}


def steps(*items):
    """items: (title, detail) tuples."""
    return {"t": "steps", "items": [tuple(i) for i in items]}


def quote(text, by):
    return {"t": "quote", "text": text, "by": by}


def spark(*pairs):
    return {"t": "spark", "items": [tuple(x) for x in pairs]}


def slide(title, *blocks, kicker=None):
    return {"title": title, "kicker": kicker, "blocks": list(blocks)}


def part(pid, num, title, subtitle, slides, doc_intro=None):
    return {
        "id": pid,
        "num": num,
        "title": title,
        "subtitle": subtitle,
        "slides": slides,
        "doc_intro": doc_intro or [],
    }


# --------------------------------------------------------------- assemble --
def build_parts():
    from . import (
        p1_foundations,
        p2_transformers,
        p3_tts_families,
        p4_finetuning,
        p5_sauti,
        p6_recipe,
        p7_evaluation,
        p8_deploy,
        p9_close,
    )

    return [
        p1_foundations.PART,
        p2_transformers.PART,
        p3_tts_families.PART,
        p4_finetuning.PART,
        p5_sauti.PART,
        p6_recipe.PART,
        p7_evaluation.PART,
        p8_deploy.PART,
        p9_close.PART,
    ]


DECK = {
    "title": "Sauti ya Sheng",
    "subtitle": "Fine-tuning MsingiAI's Sauti text-to-speech model for Sheng and Kenyan languages",
    "tagline": "From tokens and attention to a T4 Colab notebook, a Hugging Face model card and a Modal deployment.",
    "author": "Lyle · lyle-mlengineer",
    "repo": "github.com/lyle-mlengineer/msingi-ai-finetune",
    "version": "1.0 · November 2026",
    "credits": [
        "Model: msingiai/sauti-tts-sm (F5-TTS v1 Base, DiT, 337M params)",
        "Dataset: huggingface.co/datasets/lyle-mlengineer/kenyan-voices",
        "Upstream: SWivid/F5-TTS · MsingiAI Sauti · Vocos · WaxalNLP",
    ],
}
