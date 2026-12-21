"""Text pipeline: tokens and sentences with character offsets, plus PII redaction.

Every span this module returns is an offset into the *raw* string, so a fact
found after cleaning can always be shown on the original text. Cleaning that
changes the length (NFKC, whitespace collapse) is kept separate, in display().
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# Words that end in a dot but do not end a sentence.
ABBREV = {"mr", "mrs", "ms", "dr", "no", "vs", "etc", "inc", "corp", "co",
          "u.s", "e.g", "i.e", "st", "jr", "sr", "approx", "dept"}

TOKEN = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?|\d+(?:[.,:/-]\d+)*|[^\sA-Za-z\d]", re.UNICODE)
SENT_END = re.compile(r"[.!?]+[\"')\]]*(?=\s|$)|\n+")


@dataclass(frozen=True)
class Tok:
    text: str
    start: int
    end: int


def tokens(text: str) -> list[Tok]:
    """Word, number and punctuation tokens with their offsets in text."""
    return [Tok(m.group(), m.start(), m.end()) for m in TOKEN.finditer(text)]


def sentences(text: str) -> list[tuple[int, int]]:
    """Sentence spans (start, end) as a heuristic. Use PySBD or spaCy in production."""
    out, start = [], 0
    for m in SENT_END.finditer(text):
        chunk = text[start:m.end()]
        if not chunk.strip():
            start = m.end()
            continue
        mark = m.group()[0]
        if mark == ".":
            before = text[start:m.start()]
            word = (re.search(r"([A-Za-z.]+)$", before) or [None, ""])[1].lower().strip(".")
            if word in ABBREV or (len(word) == 1 and word.isalpha()):
                continue  # "U.S." or an initial
            if m.start() > 0 and m.end() < len(text) and text[m.start() - 1].isdigit() and text[m.end()].isdigit():
                continue  # a decimal point
        s, e = start, m.end()
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            out.append((s, e))
        start = m.end()
    s, e = start, len(text)
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    if e > s:
        out.append((s, e))
    return out


def display(text: str) -> str:
    """A readable copy for showing: NFKC, one space, no control characters.
    Do not use it to index the original; it can change the length."""
    t = unicodedata.normalize("NFKC", text).replace("\u00a0", " ")
    return re.sub(r"[ \t\r\f\v]+", " ", t).strip()


# (name, regex). Order matters: the first match wins on overlapping text.
PII = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("PHONE", re.compile(r"(?:\+1[-. ]?)?\(?\d{3}\)?[-. ]?\d{3}[-. ]?\d{4}\b")),
    ("ACCOUNT", re.compile(r"\b(?:account|acct|card|loan)\s*(?:no\.?|number|#|ending in|ends in)?\s*[xX*\d-]{4,}\b", re.I)),
    ("URL", re.compile(r"https?://\S+")),
]


def pii_spans(text: str) -> list[tuple[int, int, str]]:
    """(start, end, kind) for personal data in text, left to right, no overlaps."""
    found = []
    for kind, rx in PII:
        found += [(m.start(), m.end(), kind) for m in rx.finditer(text)]
    found.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    kept, last_end = [], -1
    for s, e, kind in found:
        if s >= last_end:
            kept.append((s, e, kind))
            last_end = e
    return kept


def redact(text: str) -> tuple[str, list[tuple[int, int, str]]]:
    """Replace personal data with [KIND]. Returns the new text and the original spans."""
    spans = pii_spans(text)
    out, at = [], 0
    for s, e, kind in spans:
        out += [text[at:s], f"[{kind}]"]
        at = e
    out.append(text[at:])
    return "".join(out), spans
