"""Span extraction (information extraction) and span-level scoring.

A rule-based extractor is the honest starting point for a complaint desk: it
is inspectable, it needs no labels, and it gives you the error analysis that
tells you whether a learned tagger is worth it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .text import Tok, tokens

MONEY = [
    re.compile(r"\$\s?\d[\d,]*(?:\.\d{1,2})?"),
    re.compile(r"\b\d[\d,]*(?:\.\d{1,2})?\s?(?:dollars|USD)\b", re.I),
]
DATE = [
    re.compile(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2}(?:,\s*\d{4})?\b", re.I),
    re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b"),
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b", re.I),
]
DEMAND_CUES = [
    "i want", "i need", "i am asking", "i'm asking", "i request", "i am requesting", "i'm requesting",
    "please refund", "please remove", "please correct", "please investigate", "please stop",
    "i dispute", "reimburse", "pay me", "refund", "remove", "correct", "cancel", "investigate",
]
PRIORITY = {"MONEY": 5, "DATE": 4, "COMPANY": 3, "PRODUCT": 3, "DEMAND": 2}


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    label: str
    text: str


def _sentence_end(text: str, at: int, limit: int = 160) -> int:
    m = re.search(r"[.!?\n]", text[at:min(len(text), at + limit)])
    return at + m.start() if m else min(len(text), at + limit)


def extract(text: str, companies: tuple[str, ...] = (), products: tuple[str, ...] = ()) -> list[Span]:
    """All spans, longest first, with overlaps resolved by label priority."""
    cand: list[Span] = []
    for rx in MONEY:
        cand += [Span(m.start(), m.end(), "MONEY", m.group()) for m in rx.finditer(text)]
    for rx in DATE:
        cand += [Span(m.start(), m.end(), "DATE", m.group()) for m in rx.finditer(text)]
    low = text.lower()
    for name in sorted(companies, key=len, reverse=True):
        if len(name) < 3:
            continue
        for m in re.finditer(re.escape(name.lower()), low):
            cand.append(Span(m.start(), m.end(), "COMPANY", text[m.start():m.end()]))
    for name in sorted(products, key=len, reverse=True):
        if len(name) < 3:
            continue
        for m in re.finditer(re.escape(name.lower()), low):
            cand.append(Span(m.start(), m.end(), "PRODUCT", text[m.start():m.end()]))
    for cue in DEMAND_CUES:
        for m in re.finditer(r"\b" + re.escape(cue) + r"\b", low):
            end = _sentence_end(text, m.end())
            cand.append(Span(m.start(), end, "DEMAND", text[m.start():end].strip()))
    # Longest and most specific first; a span that overlaps a kept one is dropped.
    cand.sort(key=lambda s: (-PRIORITY[s.label], -(s.end - s.start), s.start))
    kept: list[Span] = []
    for s in cand:
        if all(s.end <= k.start or s.start >= k.end for k in kept):
            kept.append(s)
    return sorted(kept, key=lambda s: s.start)


def to_bio(text: str, spans: list[Span]) -> list[tuple[Tok, str]]:
    """Token-level BIO tags for a span list (the shape a learned tagger needs)."""
    toks = tokens(text)
    tags = ["O"] * len(toks)
    for s in spans:
        inside = [i for i, t in enumerate(toks) if t.start >= s.start and t.end <= s.end]
        for n, i in enumerate(inside):
            tags[i] = ("B-" if n == 0 else "I-") + s.label
    return list(zip(toks, tags))


def spans_from_bio(toks: list[tuple[Tok, str]]) -> set[tuple[int, int, str]]:
    out, open_span = set(), None
    for tok, tag in toks:
        if tag.startswith("B-") or tag == "O" or (open_span and tag[2:] != open_span[2]):
            if open_span:
                out.add(open_span)
                open_span = None
            if tag.startswith("B-"):
                open_span = (tok.start, tok.end, tag[2:])
        elif open_span:
            open_span = (open_span[0], tok.end, open_span[2])
    if open_span:
        out.add(open_span)
    return out


def key(spans: list[Span]) -> set[tuple[int, int, str]]:
    return {(s.start, s.end, s.label) for s in spans}


def score(gold: set[tuple[int, int, str]], pred: set[tuple[int, int, str]], strict: bool = True) -> dict:
    """Span-level precision, recall and F1. strict = exact boundary and type.
    relaxed = same type and any overlap (partial credit for a near boundary)."""
    if not strict:
        used, hits = set(), 0
        for g in sorted(gold, key=lambda x: -(x[1] - x[0])):
            for p in sorted(pred, key=lambda x: -(x[1] - x[0])):
                if p not in used and p[2] == g[2] and p[0] < g[1] and g[0] < p[1]:
                    used.add(p)
                    hits += 1
                    break
        tp = hits
    else:
        tp = len(gold & pred)
    pr = tp / len(pred) if pred else 0.0
    rc = tp / len(gold) if gold else 0.0
    f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    return dict(precision=pr, recall=rc, f1=f1, tp=tp, n_gold=len(gold), n_pred=len(pred))


def per_type(gold: set[tuple[int, int, str]], pred: set[tuple[int, int, str]]) -> dict:
    labels = sorted({x[2] for x in gold} | {x[2] for x in pred})
    return {lab: score({g for g in gold if g[2] == lab}, {p for p in pred if p[2] == lab}) for lab in labels}
