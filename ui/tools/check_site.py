"""Check the built site: links, page heads, sitemap, the mistake link, colours, names.

Usage: python ui/tools/check_site.py _site

- every internal link and anchor points at something that exists (pages, search, sidebar, graph, redirects)
- no page loads a script, style, font or picture from another site
- every page has one title, one h1, a description, link preview tags and a filled "report a mistake" link
- sitemap.xml lists exactly the published pages
- text and focus colours have enough contrast in both themes (WCAG 2.2: 4.5 to 1 for text, 3 to 1 for the focus ring and the dots of the graph)
- the front page links every part and shows the graph; the sidebar puts pages to read before topics with no page yet
- every topic and long read has its four tabs; nothing stands to the right of the text; the home page of each part has its overview: a picture, why, goal, outcomes
- no id is used twice, no link sits inside a <summary> or an <svg>, every input, button and nav has a name
"""
import json, os, re, sys
from collections import Counter
from html.parser import HTMLParser
from urllib.parse import parse_qs, unquote, urlsplit

from tree import TABS

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VOID = set("area base br col embed hr img input link meta source track wbr".split())
LOADS = {("script", "src"), ("img", "src"), ("iframe", "src"), ("source", "src"), ("video", "src"), ("audio", "src")}


class Page(HTMLParser):
    def __init__(self, text):
        super().__init__(convert_charrefs=True)
        self.ids, self.links, self.loads, self.meta, self.h1, self.titles = Counter(), [], [], {}, 0, 0
        self.base, self.redirect, self.canonical, self.report, self.bad, self.open = "", None, None, None, [], []
        self.unnamed = None  # an open <button> that has no aria-label and no text yet
        self.feed(text)
        self.close()

    def handle_starttag(self, tag, attrs):
        a = {k: v or "" for k, v in attrs}
        if a.get("id"):
            self.ids[a["id"]] += 1
        if tag == "base":
            self.base = a.get("href", "")
        elif tag == "meta":
            if a.get("http-equiv", "").lower() == "refresh":
                self.redirect = a["content"].partition("url=")[2]
            self.meta[a.get("name") or a.get("property") or ""] = a.get("content", "")
        elif tag == "link":
            if a.get("rel") == "canonical":
                self.canonical = a["href"]
            elif not a.get("href", "").startswith("data:"):
                self.loads.append(a.get("href", ""))
        elif tag == "a" and "href" in a:
            self.links.append(a["href"])
            if a.get("class") == "report":
                self.report = a["href"]
            for box in ("summary", "svg"):
                if box in self.open:
                    self.bad.append("a link inside <%s>: %s" % (box, a["href"]))
        elif tag == "h1":
            self.h1 += 1
        elif tag == "title" and "svg" not in self.open:
            self.titles += 1
        if (tag == "nav" or tag == "input" and a.get("type") != "hidden") and not a.get("aria-label"):
            self.bad.append("<%s> has no aria-label" % tag)
        if tag == "button" and not a.get("aria-label"):
            self.unnamed = a.get("id") or a.get("class") or "button"
        for t, k in LOADS:
            if tag == t and a.get(k):
                self.loads.append(a[k])
        if tag not in VOID:
            self.open.append(tag)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in VOID:
            self.open.pop()

    def handle_endtag(self, tag):
        if tag == "button" and self.unnamed:
            self.bad.append("button %r has no name" % self.unnamed)
            self.unnamed = None
        if tag in self.open:
            while self.open.pop() != tag:
                pass

    def handle_data(self, data):
        if data.strip():
            self.unnamed = None


def contrast(css):
    """The colour pairs that the site uses for text and for the focus ring, in both themes."""
    themes = [dict(re.findall(r"--(\w+):(#[0-9a-f]{6})\b", m)) for m in
              re.findall(r':root(?:\[data-theme="light"\])?\{(.*?)\}', css, re.S)[:2]]
    if len(themes) != 2 or "bg" not in themes[1]:
        return ["style.css: cannot find the colours of the two themes"]

    def light(c):
        v = [int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        v = [x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4 for x in v]
        return .2126 * v[0] + .7152 * v[1] + .0722 * v[2]
    out = []
    for name, own in (("dark", {}), ("light", themes[1])):
        t = {**themes[0], **own}
        for fg in ("fg", "mut", "ink", "ok"):
            for bg in ("bg", "band", "faint"):
                hi, lo = sorted((light(t[fg]), light(t[bg])), reverse=True)
                k = (hi + .05) / (lo + .05)
                if k < 4.5:
                    out.append("style.css: %s theme: --%s on --%s has contrast %.2f, want 4.5" % (name, fg, bg, k))
        hi, lo = sorted((light(t.get("dot", t["bg"])), light(t["bg"])), reverse=True)
        if (hi + .05) / (lo + .05) < 3:
            out.append("style.css: %s theme: the grey dots of the graph (--dot) have contrast %.2f, want 3" % (name, (hi + .05) / (lo + .05)))
    ring = re.search(r":focus-visible\{outline:2px solid var\(--(\w+)\)", css)
    if not ring or ring.group(1) not in ("fg", "ink"):  # both are checked above
        out.append("style.css: the focus ring must use --ink or --fg")
    if re.search(r"(?<![\w-])color:var\(--rule\)", css):
        out.append("style.css: --rule is for lines only; it is too pale for text in the light theme, use --ink")
    if re.search(r"url\(['\"]?(https?:)?//", css):
        out.append("style.css: loads a file from another site")
    return out


def data_links(site):
    """The addresses that the sidebar, the search and the graph open."""
    out = []

    def get(file, name):
        text = open(os.path.join(site, file), encoding="utf-8").read()
        return json.JSONDecoder().raw_decode(text, text.index("var %s=" % name) + len(name) + 5)[0]
    for p in get("data.js", "NAV"):
        out += [p["u"], p["y"]]
        for _, items in p["s"]:
            for it in items:
                out += [it[2]] + [x[1] for x in (it[4] if len(it) > 4 else [])]
    out += [x[2] for x in get("search.js", "BBI")["rows"]] + [n["u"] for n in get("graph-data.js", "GRAPH")["nodes"]]
    return sorted({u for u in out if u})


def order(site):
    """The front page links every part and shows the graph, each part has its overview, and the sidebar puts pages to read first."""
    read = lambda f: open(os.path.join(site, f), encoding="utf-8").read()
    home, nav = read("index.html"), json.JSONDecoder().raw_decode(read("data.js")[8:])[0]
    bad = ["index.html: no link to %s" % p["u"] for p in nav if "href='%s'" % p["u"] not in home]
    bad += [] if "graph.js" in home else ["index.html: the knowledge graph is not on it"]
    for p in nav:
        body = read(p["u"])
        bad += ["%s: no %s in its overview" % (p["u"], x) for x in ('<figure class="dg">', 'id="why-it-matters"', 'id="goal"', 'id="outcomes"') if x not in body]
    bad += ["%s: the tabs are not %s" % (it[2], ", ".join(TABS)) for p in nav for _, items in p["s"] for it in items
            if it[2] and it[3] != "guide" and re.findall(r"<section class='tab' id='tab-([\w-]+)'", read(it[2])) != [x.lower() for x in TABS]]
    return bad + ["sidebar: %s: a topic with no page stands before a page to read" % title for p in nav for title, items in p["s"]
                  if any(b[2] and not a[2] for a, b in zip(items, items[1:]))]


def main(site):
    pages, bad = {}, []
    for d, _, fs in os.walk(site):
        for f in fs:
            if f.endswith(".html"):
                rel = os.path.relpath(os.path.join(d, f), site).replace(os.sep, "/")
                text = open(os.path.join(d, f), encoding="utf-8").read()
                pages[rel] = Page(text)
                if not pages[rel].redirect and "</main></div>" not in text:
                    bad.append("%s: something stands after the text: no right sidebar" % rel)
    root = json.load(open(os.path.join(site, "tree.json"), encoding="utf-8"))["site"]
    prefix = urlsplit(root).path

    def link(where, url, base=""):
        u = urlsplit(url)
        if u.scheme or u.netloc:
            if not url.startswith(root):
                return
            path = u.path[len(prefix):]
        elif u.path:
            path = (base[len(prefix):] if base else os.path.dirname(where) + "/") + u.path
        else:
            path = "index.html" if base else where  # under <base>, "#x" is a link to the home page
        path = os.path.normpath(unquote(path).lstrip("/") or "index.html").replace(os.sep, "/")
        full = os.path.join(site, path)
        if path.startswith("..") or not os.path.exists(full):
            bad.append("%s: broken link %s" % (where, url))
        elif os.path.isdir(full):
            if not os.path.exists(os.path.join(full, "index.html")):
                bad.append("%s: broken link %s (a folder with no index.html)" % (where, url))
        elif u.fragment and path in pages and not pages[path].redirect and unquote(u.fragment) not in pages[path].ids:
            bad.append("%s: no such place on the page: %s" % (where, url))

    n = 0
    for rel, p in sorted(pages.items()):
        for u in p.links + p.loads + ([p.redirect] if p.redirect else []):
            n += 1
            link(rel, u, p.base)
        bad += ["%s: loads %s from another site" % (rel, u) for u in p.loads if re.match(r"(https?:)?//", u)]
        if p.redirect:
            continue
        bad += ["%s: id %r is used %d times" % (rel, i, k) for i, k in p.ids.items() if k > 1]
        bad += ["%s: %s" % (rel, x) for x in p.bad]
        if p.h1 != 1 or p.titles != 1:
            bad.append("%s: %d <h1> and %d <title>, want one of each" % (rel, p.h1, p.titles))
        if not 40 <= len(p.meta.get("description", "")) <= 200:
            bad.append("%s: description has %d characters, want 40 to 200" % (rel, len(p.meta.get("description", ""))))
        if rel != "404.html":
            want = root + ("" if rel == "index.html" else rel)
            if not (p.canonical == p.meta.get("og:url") == want):
                bad.append("%s: canonical or og:url is not %s" % (rel, want))
            for k in ("og:title", "og:description", "og:type", "og:image", "twitter:card"):
                if not p.meta.get(k):
                    bad.append("%s: no %s" % (rel, k))
            link(rel, p.meta.get("og:image", ""))
        q = parse_qs(urlsplit(p.report or "").query)
        if not p.report or (q.get("page", [""])[0] != rel and rel != "404.html"):
            bad.append("%s: no \"report a mistake\" link that names this page" % rel)
        elif not all(os.path.exists(os.path.join(ROOT, x)) for x in q.get("source", [])):
            bad.append("%s: the mistake link names a source file that does not exist: %s" % (rel, q["source"][0]))
        else:
            form = os.path.join(ROOT, ".github", "ISSUE_TEMPLATE", q["template"][0])
            have = set(re.findall(r"^\s+id: (\w+)", open(form, encoding="utf-8").read(), re.M)) if os.path.exists(form) else set()
            if set(q) - {"template", "title"} - have:
                bad.append("%s: the form %s has no field for %s" % (rel, q["template"][0], sorted(set(q) - {"template", "title"} - have)))
    for u in data_links(site):
        n += 1
        link("sidebar, search or graph", u)

    listed = re.findall(r"<loc>(.*?)</loc>", open(os.path.join(site, "sitemap.xml"), encoding="utf-8").read())
    want = {root + ("" if r == "index.html" else r) for r, p in pages.items() if not p.redirect and r != "404.html"}
    bad += ["sitemap.xml: %s is missing" % u for u in sorted(want - set(listed))]
    bad += ["sitemap.xml: %s is not a page, or is listed twice" % u for u in sorted((Counter(listed) - Counter(want)))]
    if root + "sitemap.xml" not in open(os.path.join(site, "robots.txt"), encoding="utf-8").read():
        bad.append("robots.txt does not name the sitemap")
    bad += order(site)
    bad += contrast(open(os.path.join(site, "style.css"), encoding="utf-8").read())

    print("\n".join(bad))
    print("checked %d pages and %d links, %d problems" % (len(pages), n, len(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
