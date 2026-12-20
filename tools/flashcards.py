"""Recall sections -> Anki-ready CSV. Used by tools/build.py.

A Recall section looks like TEMPLATE.md says:

    ## Recall
    1. Question one?
    2. Question two?

    <details><summary>Answers</summary>

    1. Answer one.
    2. Answer two.

    </details>

`recall()` returns the (question, answer) pairs of one page or long read,
`csv_text()` turns cards into a file Anki imports as is (file headers, Anki 2.1.54+).
"""
import csv, html, io, re

RECALL = re.compile(r"^##\s+Recall\s*$(.*?)(?=^##\s|\Z)", re.M | re.S)
ANSWERS = re.compile(r"<details[^>]*>\s*<summary>\s*Answers\s*</summary>(.*?)</details>", re.I | re.S)
ITEM = re.compile(r"^\s*(\d+)[.)]\s+(.*)$")
CODE = re.compile(r"`([^`]+)`")
BOLD = re.compile(r"\*\*([^*]+)\*\*")
ITALIC = re.compile(r"(?<![\w*])\*([^*\s][^*]*?)\*(?![\w*])")


def _items(block):
    """Numbered list -> {number: text}. A wrapped item keeps its following lines."""
    out, cur = {}, None
    for line in block.splitlines():
        m = ITEM.match(line)
        if m:
            cur = int(m.group(1))
            out[cur] = [m.group(2).strip()]
        elif cur is not None and line.strip():
            out[cur].append(line.strip())
    return {n: " ".join(x) for n, x in out.items()}


def _inline(text):
    """Escape, then the small markdown these pages use, as HTML for Anki."""
    text = html.escape(text, quote=False)
    code = []

    def keep(m):
        code.append(m.group(1))
        return "\x00%d\x00" % (len(code) - 1)

    text = CODE.sub(keep, text)  # code first, so * and _ inside it stay literal
    text = BOLD.sub(r"<strong>\1</strong>", text)
    text = ITALIC.sub(r"<em>\1</em>", text)
    return re.sub(r"\x00(\d+)\x00", lambda m: "<code>%s</code>" % code[int(m.group(1))], text)


def recall(text):
    """[(question, answer)] from the Recall section of one page or long read."""
    m = RECALL.search(text)
    if not m:
        return []
    sec = m.group(1)
    am = ANSWERS.search(sec)
    questions = _items(sec[:am.start()] if am else sec)
    answers = _items(am.group(1)) if am else {}
    return [(_inline(questions[n]), _inline(answers[n])) for n in sorted(questions) if n in answers]


def csv_text(cards, deck):
    """Anki-ready CSV: Front, Back, Tags. `cards` are dicts with front, back, tags."""
    out = io.StringIO()
    out.write("#separator:Comma\n#html:true\n#notetype:Basic\n#deck:%s\n"
              "#columns:Front,Back,Tags\n#tags column:3\n" % deck)
    w = csv.writer(out, lineterminator="\n")
    for c in cards:
        w.writerow([c["front"], c["back"], c["tags"]])
    return out.getvalue()
