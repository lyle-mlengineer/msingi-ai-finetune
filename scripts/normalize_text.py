"""Sheng-aware text normalisation.

F5-TTS uses a character vocabulary (plus pinyin entries). Anything not in
`vocab.txt` is silently mapped to token id 0, which is the space character -
so a stray digit or a fancy apostrophe does not crash training, it quietly
corrupts a word. That is why this module exists.

Rules, in order:
  1. unify unicode punctuation (curly quotes, en/em dashes, ellipsis)
  2. expand numbers into Swahili words (digits are not reliable in the vocab)
  3. expand a few very common abbreviations and currency forms
  4. keep Sheng hyphenated verbs (ku-charge, i-charge-iwe) as single tokens
  5. drop bracketed noise ([laughs], (inaudible)) and stray symbols
  6. collapse whitespace and repeated fillers (Hmm. Hmm. Hmm. -> Hmm.)

Deliberately *not* done: lowercasing everything (harmless but loses nothing),
removing Kenyan place names, or translating English words into Swahili. Sheng
code-switches on purpose and the model should learn it that way.
"""

from __future__ import annotations

import re
import unicodedata

PUNCT_MAP = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2026": "...",
    "\u00a0": " ",
    "\u200b": "",
    "\u00ad": "",
}

UNITS = [
    "sifuri", "moja", "mbili", "tatu", "nne", "tano", "sita", "saba", "nane", "tisa",
]
TENS = {
    10: "kumi", 20: "ishirini", 30: "thelathini", 40: "arobaini",
    50: "hamsini", 60: "sitini", 70: "sabini", 80: "themanini", 90: "tisini",
}
SCALES = [(1_000_000_000, "bilioni"), (1_000_000, "milioni"), (100_000, "laki"), (1_000, "elfu")]

ABBREV = {
    "n/a": "hakuna",
    "&": "na",
    "%": "asilimia",
    "km": "kilometa",
    "kg": "kilo",
    "sh": "shilingi",
    "kes": "shilingi",
    "ksh": "shilingi",
    "dr": "daktari",
    "mr": "bwana",
    "mrs": "bi",
    "vs": "dhidi ya",
}

FILLERS = ("hmm", "mhh", "mhhm", "mmh", "uhm", "uh", "ah", "eeh", "eee", "oh")

BRACKETED = re.compile(r"\[[^\]]{0,40}\]|\([^)]{0,40}\)|\{[^}]{0,40}\}")
MULTISPACE = re.compile(r"\s+")
REPEATED = re.compile(r"\b(\w{1,12})([,.!?]?)(?:\s+\1\2?){2,}\b", re.IGNORECASE)
NUMBER = re.compile(r"\b\d[\d,]*(?:\.\d+)?\b")
SAFE_CHARS = re.compile(r"[^A-Za-z0-9\u00c0-\u024f\s'\-.,!?;:]")


def number_to_swahili(n: int) -> str:
    if n < 0:
        return "hasi " + number_to_swahili(-n)
    if n < 10:
        return UNITS[n]
    if n < 100:
        tens = (n // 10) * 10
        rest = n % 10
        base = TENS[tens]
        return base if rest == 0 else f"{base} na {UNITS[rest]}"
    if n < 1000:
        hundreds = n // 100
        rest = n % 100
        base = "mia moja" if hundreds == 1 else f"mia {UNITS[hundreds]}"
        return base if rest == 0 else f"{base} na {number_to_swahili(rest)}"
    for value, name in SCALES:
        if n >= value:
            head = n // value
            rest = n % value
            base = f"{name} {number_to_swahili(head)}"
            return base if rest == 0 else f"{base} na {number_to_swahili(rest)}"
    return str(n)


def _expand_number(match: re.Match) -> str:
    raw = match.group(0).replace(",", "")
    if "." in raw:
        whole, frac = raw.split(".", 1)
        return f"{number_to_swahili(int(whole))} nukta {' '.join(UNITS[int(d)] for d in frac if d.isdigit())}"
    value = int(raw)
    if value > 999_999_999:
        return raw
    return number_to_swahili(value)


def normalise(text: str, expand_numbers: bool = True, lower: bool = False) -> str:
    """Return a clean transcript that the F5-TTS vocabulary can represent."""
    if not text:
        return ""

    # 1. unicode tidy-up
    text = unicodedata.normalize("NFKC", text)
    for bad, good in PUNCT_MAP.items():
        text = text.replace(bad, good)

    # 2. bracketed noise and stage directions
    text = BRACKETED.sub(" ", text)

    # 3. numbers and abbreviations
    if expand_numbers:
        text = NUMBER.sub(_expand_number, text)
    for short, long in ABBREV.items():
        text = re.sub(rf"(?<![\w]){re.escape(short)}(?![\w])", long, text, flags=re.IGNORECASE)

    # 4. keep hyphenated Sheng verbs, normalise the hyphen itself
    text = re.sub(r"\s+-{1,2}\s+", ", ", text)                 # a dash used as punctuation
    text = re.sub(r"(?<=\w)-{1,2}(?=\w)", "-", text)           # inside a word: ku-charge

    # 5. strip symbols the vocabulary cannot represent
    text = SAFE_CHARS.sub(" ", text)

    # 6. whitespace, repeats, terminal punctuation
    text = MULTISPACE.sub(" ", text).strip()
    text = REPEATED.sub(r"\1\2", text)
    text = re.sub(r"\.{2,}", ".", text)
    text = re.sub(r"([,.!?;:])\1+", r"\1", text)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = re.sub(r"[,;:]\s*(?=[.!?])", "", text)
    text = MULTISPACE.sub(" ", text).strip()
    if lower:
        text = text.lower()

    if text and text[-1] not in ".!?":
        text += "."
    return text


def split_for_tts(text: str, max_chars: int = 180) -> list[str]:
    """Split a long text into sentence-sized chunks for the model.

    F5-TTS is stable up to roughly 20-30 seconds of output; chunking at sentence
    boundaries keeps prosody from drifting across a paragraph.
    """
    text = normalise(text)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks, current = [], ""
    for s in sentences:
        if not s:
            continue
        if len(current) + len(s) + 1 <= max_chars:
            current = f"{current} {s}".strip()
        else:
            if current:
                chunks.append(current)
            current = s
    if current:
        chunks.append(current)
    return chunks


def is_sheng(text: str) -> bool:
    """Cheap heuristic: does this transcript mix Swahili and English markers?"""
    sw = {"na", "ya", "wa", "kwa", "ni", "si", "hii", "hiyo", "yake", "wetu", "sasa", "hivi"}
    en = {"the", "and", "you", "is", "that", "for", "with", "not", "because", "about"}
    tokens = set(re.findall(r"[a-z']+", text.lower()))
    return bool(tokens & sw) and bool(tokens & en)


if __name__ == "__main__":  # tiny self-test
    samples = [
        "Onjiri unataka ku-charge? Simu? By the way nimebaki na moto kidogo.",
        "Nilinunua gari kwa 450,000 shillings [laughs] mwaka 2019.",
        "Hmm. Hmm. Hmm. Wee ni fala ama nini?  •  ",
        "Weka hiyo dishi kwa speaker na tu-charge gari – mbio mbio…",
    ]
    for s in samples:
        out = normalise(s)
        print(f"in : {s}\nout: {out}\nsheng={is_sheng(out)}  chunks={split_for_tts(out)}\n")
