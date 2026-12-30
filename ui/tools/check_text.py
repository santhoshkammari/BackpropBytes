"""Check that the text of the built pages came out as it was written.

Usage: python ui/tools/check_text.py _site

On every page that has an <article> (lessons, long reads, guides, deep dives, syllabus):
- no list has fallen apart into a paragraph with loose hyphens or numbers
- no two stars of a product became italics ("2*10^8 to 5*10^8"), no __name__ became bold
- no tag that HTML does not know, such as <NA> outside code: the browser hides it
- every address in the text is a link
- the outline of each part keeps the levels it has in content/syllabus/
- on deep dives: no working notes of the author (scores, "[checked]", Method and Status lines), no heading
  with nothing below it, and a "you are here" place that the sidebar has; what the note says was not read, run or
  covered is on the page, and an address that is cut says so
"""
import glob, html, json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAGS = set("""a abbr b blockquote br code dd del details div dl dt em figcaption figure h1 h2 h3 h4 h5 h6 hr i img
kbd li mark ol p pre s small span strong sub summary sup table tbody td th thead tr u ul""".split())
LOG = re.compile(r"\[checked\]|\[√ read\]|search-verified|goldmine score|(?-i:WEAK:)|thrown into the arena|^(Status|Started|Finished|Method|Part|Notes dir):"
                 r"|\(lab work|\bnot report text|^the next (item|group|node)\b|\bmy (three|other) sources|<local checkout>", re.I | re.M)
LIMIT = {"Not checked for this page": r"what to (verify|double check) next|readings left off|blocked / unresolved",
         "Not covered on this page": r"what is (still )?missing"}  # what the page says for such a heading in the note
HIDE = re.compile(r"<(pre|code|svg|script|style)\b.*?</\1>|<(div|span) class=\"math\">.*?</\2>|<!--.*?-->", re.S)


def problems(rel, page, places):
    out = []
    art = "\n".join(re.findall(r"<article\b[^>]*>(.*?)</article>", page, re.S))
    if not art:
        return out
    h = HIDE.sub("\x00", art)  # \x00 keeps the place of a piece of code or a drawing
    unknown = {t for t in re.findall(r"</?([a-zA-Z][^\s<>/]*)", h) if t.lower() not in TAGS}
    out += ["the browser hides the unknown tag <%s>: put it in backticks" % t for t in sorted(unknown)]
    out += ["a product became italics, use · or backticks: %r" % x for x in re.findall(r"[\w)]<em>[^<]{0,80}</em>[\w(^]", h)]
    out += ["a __name__ became bold: %s" % x for x in re.findall(r"<strong>(?:init|repr|mro|getattr|setattr|pycache|qualname)</strong>", h)]
    text = html.unescape(re.sub(r"<a\b.*?</a>", " ", h, flags=re.S))
    out += ["an address that is not a link: %s" % x for x in re.findall(r"https?://\w[\w.-]*\.[a-z]{2,}\b[^\s<]*", text) if "..." not in x and "…" not in x]
    for block in re.split(r"</?(?:p|li|ul|ol|td|th|tr|table|h\d|div|details|summary|blockquote|figure|figcaption|hr|br)\b[^>]*>", h):
        lines = re.sub(r"<[^>]+>", "", block).split("\n")
        out += ["a list fell apart: %r" % html.unescape(x.strip())[:70] for x in lines[1:] if re.match(r"\s*([-*+]|\d{1,2}\.) +\S", x)]
        if rel.startswith("topics/"):
            m = LOG.search(html.unescape("\n".join(lines)).strip())
            if m:
                out.append("a working note of the author: %r" % html.unescape(" ".join(lines)).strip()[max(0, m.start() - 20):m.end() + 40])
    if rel.startswith("topics/"):
        for m in re.finditer(r"<h([1-6])\b[^>]*>(.*?)</h\1>\s*(?=<h([1-6])\b|<hr[ /]*>|\Z)", art, re.S):
            if not m.group(3) or m.group(3) <= m.group(1):
                out.append("a heading with nothing below it: %s" % html.unescape(re.sub(r"<[^>]+>", "", m.group(2))))
        out += ["a cut address without '(full address not kept)': %s" % x[:70] for x in re.findall(
            r"URL:</strong>[^\n]*?(https?://[^\s<]*(?:\.\.\.|…)[^\s<]*(?! \(full address not kept\))(?![^\s<]).{0,30})", h)]
        here = re.search(r'<html[^>]* data-nav="([^"]*)"', page)
        if not here or here.group(1) not in places:
            out.append("data-nav does not name a place in the sidebar: %s" % (here and here.group(1)))
    return out


def levels(site):
    """The level of every item of the 12 outlines: 2 spaces in the source are one level on the page."""
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, "content", "syllabus", "*.md"))):
        want = [len(x) // 2 + 1 for x in re.findall(r"^( *)- ", open(f, encoding="utf-8").read(), re.M)]
        got, d = [], 0
        for page in glob.glob(os.path.join(site, "syllabus", os.path.basename(f)[:2] + "-*.html")):
            h = open(page, encoding="utf-8").read()
            for t in re.findall(r"<(/?ul|/?ol|li)\b", h[h.index("<article"):h.index("</article>")]):
                d += {"u": 1, "o": 1, "/": -1, "l": 0}[t[0]]
                got += [d] if t == "li" else []
        if got != want:
            out.append("%s: %d of %d items are at the wrong level on the page (%d items there)"
                       % (os.path.basename(f), sum(a != b for a, b in zip(got, want)), len(want), len(got)))
    return out


def limits(site):
    """The honest limits in a deep-dive note are on its page."""
    out = []
    for f in glob.glob(os.path.join(ROOT, "content", "topics", "*", "report.md")):
        rel = "topics/%s.html" % os.path.basename(os.path.dirname(f))
        note = re.sub(r"^(```|~~~).*?^\1", "", open(f, encoding="utf-8").read(), flags=re.S | re.M)
        if os.path.exists(os.path.join(site, rel)):
            page = open(os.path.join(site, rel), encoding="utf-8").read()
            out += ["%s: the note has limits, the page has no heading '%s'" % (rel, new) for new, old in LIMIT.items()
                    if re.search(r"^#{2,6} +(%s)" % old, note, re.M | re.I) and new + "<" not in page]
    return out


def main(site):
    data = open(os.path.join(site, "data.js"), encoding="utf-8").read()
    nav = json.JSONDecoder().raw_decode(data, data.index("var NAV=") + 8)[0]
    places = {p["u"] for p in nav} | {it[2] for p in nav for _, items in p["s"] for it in items if it[2]}
    n, bad = 0, levels(site) + limits(site)
    for d, _, fs in os.walk(site):
        for f in sorted(fs):
            if f.endswith(".html"):
                rel = os.path.relpath(os.path.join(d, f), site).replace(os.sep, "/")
                n += 1
                bad += ["%s: %s" % (rel, x) for x in problems(rel, open(os.path.join(d, f), encoding="utf-8").read(), places)]
    print("\n".join(sorted(bad)))
    print("checked the text of %d pages, %d problems" % (n, len(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
