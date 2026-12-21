"""Text at the edge: normalise once, keep offsets, redact PII before indexing."""
import re
import unicodedata

STOP = set("a an the and or of to in on for with is are was were be been it its this that these "
           "those from by as at after before if then than so we you i my your our can not no do does "
           "did have has had will would should could there here what which who whom why how".split())

_SENT = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD = re.compile(r"[a-z0-9]+")

PII = [
    ("URL", re.compile(r"https?://\S+")),
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("CARD", re.compile(r"\b(?:\d[ -]?){13,16}\b")),
    ("PHONE", re.compile(r"\+?\(?\d[\d ()\-.]{7,}\d")),
]


def normalize(s):
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("\u2013", "-").replace("\u2014", "-").replace("\u00a0", " ")
    return re.sub(r"[ \t]+", " ", s).strip()


def sentences(text):
    """Split into sentences; offsets are into the original text."""
    out, pos = [], 0
    for m in _SENT.finditer(text):
        piece = text[pos:m.start()]
        if piece.strip():
            a = pos + len(piece) - len(piece.lstrip())
            out.append((piece.strip(), a, a + len(piece.strip())))
        pos = m.end()
    piece = text[pos:]
    if piece.strip():
        a = pos + len(piece) - len(piece.lstrip())
        out.append((piece.strip(), a, a + len(piece.strip())))
    return out


def tokens(s):
    return [w for w in _WORD.findall(normalize(s).lower()) if w not in STOP and len(w) > 1]


def stem(w):
    for suf in ("ing", "edly", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[:-len(suf)]
    return w


def stems(ws):
    return [stem(w) for w in ws]


def char_ngrams(s, n=3):
    s = " " + re.sub(r"\s+", " ", normalize(s).lower()) + " "
    return [s[i:i + n] for i in range(max(len(s) - n + 1, 0))]


def _phone(m):
    return "[PHONE]" if sum(c.isdigit() for c in m.group(0)) >= 10 else m.group(0)


def redact(s):
    """Return (clean text, {kind: count}). The raw text never reaches the index."""
    counts = {}
    for name, rx in PII:
        s, n = rx.subn(_phone if name == "PHONE" else "[%s]" % name, s)
        if n:
            counts[name] = counts.get(name, 0) + n
    return s, counts


def spellfix(s, vocab):
    """Cheap typo repair: an unknown word snaps to the closest known word by character trigrams."""
    known = set(vocab)
    out = []
    for w in re.findall(r"[a-z0-9]+|[^a-z0-9]+", normalize(s).lower()):
        if w.isalpha() and len(w) > 3 and w not in known:
            best, score = w, 0.0
            for v in known:
                j = jaccard(char_ngrams(w), char_ngrams(v))
                if j > score:
                    best, score = v, j
            if score >= 0.35:
                w = best
        out.append(w)
    return "".join(out)


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(len(a | b), 1)


def word_overlap(query, text):
    q, t = set(stems(tokens(query))), set(stems(tokens(text)))
    return len(q & t) / max(len(q), 1)
