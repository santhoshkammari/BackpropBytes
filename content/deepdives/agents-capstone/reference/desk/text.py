"""Tiny text helpers shared by the policy and the tools. No dependencies."""
import re

STOP = set("""a an and are as at be been but by can did do does for from had has have how
i if in into is it its of on or our so than that the their then there these they this to
was we were what when where which who why will with you your
attendee topic action tracked board recorded decision mean""".split())


def stem(w):
    """Crude suffix strip so 'logs' meets 'log' and 'fixed' meets 'fix'."""
    if len(w) > 5 and w.endswith("ing"):
        w = w[:-3]
    elif len(w) > 4 and w.endswith("ed"):
        w = w[:-2]
    elif len(w) > 4 and w.endswith("es") and not w.endswith("ses"):
        w = w[:-2]
    elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    if len(w) > 4 and w.endswith("e"):
        w = w[:-1]
    return w


def terms(text):
    """Lowercase, stemmed content words."""
    return [stem(w) for w in re.findall(r"[a-z0-9][a-z0-9._%-]*", text.lower())
            if w not in STOP and len(w) > 1]


def sentences(text):
    """Split a document into sentence-ish lines. Lines are kept whole."""
    parts = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts += [p.strip() for p in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9<])", line) if p.strip()]
    return parts


def overlap(sentence, words):
    """How many distinct query words a sentence contains."""
    return len(set(terms(sentence)) & set(words))
