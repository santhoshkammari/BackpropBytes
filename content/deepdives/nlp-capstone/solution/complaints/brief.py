"""The reader-facing half: a grounded brief, span QA, and a guarded reply draft.

Every sentence the system writes must point back to a span in the source. A
number that cannot be found in the source is a bug, not a style choice.
"""
from __future__ import annotations

import re
from collections import Counter

from .extract import Span
from .text import sentences, tokens

STOP = set("""a an the and or but if then than that this these those i you he she it we they
me my your our their is are was were be been being have has had do does did to of in on at for
from with by about as not no so can could would should will just very really more most also there
what when where who how why please want need get got""".split())


def key_terms(text: str, k: int = 12) -> list[str]:
    counts = Counter(t.text.lower() for t in tokens(text) if t.text.isalnum() and t.text.lower() not in STOP)
    return [w for w, _ in counts.most_common(k)]


def make_brief(text: str, facts: list[Span], max_sentences: int = 3) -> list[tuple[str, tuple[int, int]]]:
    """Extractive brief: rank sentences by key-term and fact coverage, keep order."""
    sents = sentences(text)
    if not sents:
        return []
    terms = set(key_terms(text))
    scored = []
    for i, (s, e) in enumerate(sents):
        sent = text[s:e]
        ws = {t.text.lower() for t in tokens(sent)}
        coverage = len(ws & terms) / (len(terms) or 1)
        fact_hits = sum(1 for f in facts if f.start >= s and f.end <= e)
        position = 1.0 if i == 0 else 0.5 if i == len(sents) - 1 else 0.0
        length = -0.15 if len(ws) > 60 else 0.0
        scored.append((0.55 * coverage + 0.35 * min(fact_hits, 3) + 0.10 * position + length, i))
    top = sorted(i for _, i in sorted(scored, reverse=True)[:max_sentences])
    return [(text[sents[i][0]:sents[i][1]], sents[i]) for i in top]


QUESTION_LABEL = [
    (r"how much|amount|cost|\$|fee|charged|price", "MONEY"),
    (r"when|what date|how long", "DATE"),
    (r"which company|who is|company|bank", "COMPANY"),
    (r"what product|product|account type", "PRODUCT"),
    (r"what (do|does) (they|the customer) want|request|ask", "DEMAND"),
]


def answer(question: str, spans: list[Span]) -> tuple[str, Span] | None:
    """A span answer with its evidence, or None to abstain. Never generate a fact."""
    for pattern, label in QUESTION_LABEL:
        if re.search(pattern, question, re.I):
            for s in spans:
                if s.label == label:
                    return s.text, s
            return None  # the question was understood, the evidence is missing
    return None  # unknown question type


def draft_reply(company: str, product: str, facts: list[Span]) -> str:
    money = next((f.text for f in facts if f.label == "MONEY"), None)
    date = next((f.text for f in facts if f.label == "DATE"), None)
    demand = next((f.text for f in facts if f.label == "DEMAND"), None)
    lines = [f"Thank you for contacting us about your {product or 'account'} complaint."]
    if date:
        lines.append(f"We have received your complaint dated {date}.")
    if money:
        lines.append(f"We understand that {money} is in dispute.")
    if demand:
        lines.append(f"You told us: {demand.rstrip('.')}.")
    lines.append(f"{company or 'Our team'} will review the account and respond in writing.")
    return " ".join(lines)


NUMBER = re.compile(r"\$\s?\d[\d,]*(?:\.\d{1,2})?|\b\d[\d,]*(?:\.\d{1,2})?\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b")


def guard(draft: str, source: str) -> tuple[str, list[str]]:
    """Drop every draft sentence that states a number or date not present in the source."""
    def numbers(s: str) -> set[str]:
        return {re.sub(r"[,$\s]", "", m.group()) for m in NUMBER.finditer(s)}

    src = numbers(source)
    kept, dropped = [], []
    for s in re.split(r"(?<=[.!?])\s+", draft.strip()):
        if numbers(s) <= src:
            kept.append(s)
        else:
            dropped.append(s)
    return " ".join(kept), dropped


def lcs(a: list[str], b: list[str]) -> int:
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            old = dp[j]
            dp[j] = prev + 1 if x == y else max(dp[j], dp[j - 1])
            prev = old
    return dp[-1]


def rouge_l(hyp: str, ref: str) -> float:
    """Sentence-level ROUGE-L F1 (longest common subsequence of words)."""
    h, r = hyp.lower().split(), ref.lower().split()
    if not h or not r:
        return 0.0
    n = lcs(h, r)
    pr, rc = n / len(h), n / len(r)
    return 2 * pr * rc / (pr + rc) if pr + rc else 0.0


def faithfulness(brief: list[tuple[str, tuple[int, int]]], spans: list[Span]) -> float:
    """Share of brief sentences that contain at least one extracted fact."""
    if not brief:
        return 0.0
    ok = sum(1 for _, (s, e) in brief if any(f.start >= s and f.end <= e for f in spans))
    return ok / len(brief)
