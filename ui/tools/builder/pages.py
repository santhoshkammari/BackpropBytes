"""The pages of the site, one function for each kind. build.py calls them in the order of this file."""
import os, re, sys

from tree import TABS, slug, tab_file

from .data import TILES
from .layout import crumbs_for, esc, page, pn, pn_for, report_link
from .notes import study_log
from .text import fold_sections, md_html


def plain_part(p):
    # "05 Deep Learning" -> "Deep Learning"
    return re.sub(r"^\d+\s+", "", p)


def tabs(site, source, concept):
    """The four tabs of a topic or a long read. `concept` is the HTML of the first one, the others are read from the files beside `source`.
    The address says which tab is open (#tab-technical); without JavaScript all four stand below each other."""
    links, out = "", ""
    for tab in TABS:
        i, f = "tab-" + tab.lower(), os.path.join(os.path.dirname(site.src), tab_file(source, tab))
        links += f"<a href='#{i}'{'' if out else ' aria-current=true'}>{tab}</a>"
        if not out:
            body = concept
        elif os.path.isfile(f):
            with open(f, encoding="utf-8") as text:  # a heading id that an earlier tab has gets a number: no id twice on a page
                body = "<article>" + md_html(site, re.sub(r"^#\s+.+\n", "", text.read(), count=1), re.findall(r'\bid=["\']([^"\']+)', out)) + "</article>"
        else:
            body = "<p class='muted'>Not written yet.</p>"
        out += f"<section class='tab' id='{i}' aria-label='{tab}'>" + (f"<noscript><h2>{tab}</h2></noscript>" if out else "") + body + "</section>"
    return f"<nav class='tabs' aria-label='Tabs of this topic'>{links}</nav>{out}"


def lessons(site):
    """content/pages/NN.md -> learn/"""
    for t in site.done_pages:
        body_md = re.sub(r"^#\s+.+\n", "", t["page"], count=1)
        p, s = t["part"], t["section"]
        source, b = "content/pages/%02d.md" % t["id"], ["<article>" + fold_sections(md_html(site, body_md)) + "</article>"]
        ds = site.dives_of.get(t["id"], [])
        if ds:
            b.append("<h2 id='go-deeper'>Go deeper</h2><p class='muted'>Full study notes behind this page.</p><ul class='rows'>")
            b += [f"<li><a href='../{d['url']}'>{esc(d['title'])}</a></li>" for d in ds]
            b.append("</ul>")
        body = f"<h1>{esc(t['task'])}</h1>" + tabs(site, source, "".join(b)) + pn_for(site, t["url"])
        site.write(t["url"], page(site, t["task"], body, 1, crumbs_for(site, p, s), url=t["url"], source=source))


def long_reads(site):
    """content/book/ -> notes/"""
    for r in site.reads:
        p, s = r["part"], r["section"]
        body = re.sub(r"^#\s+.+\n", "", r["text"], count=1)
        body = f"<h1>{esc(r['title'])}</h1>" + tabs(site, r["source"], "<article>" + md_html(site, body) + "</article>") + pn_for(site, r["url"])
        site.write(r["url"], page(site, r["title"], body, 1, crumbs_for(site, p, s), url=r["url"], source=r["source"]))


def link_refs(h, href):
    """'§05' -> link to section 05, but not inside <pre> blocks or diagrams (a screen reader reads an SVG as one picture)."""
    bits = re.split(r"(<pre.*?</pre>|<svg\b.*?</svg>)", h, flags=re.S)
    for i in range(0, len(bits), 2):
        bits[i] = re.sub(r"§(\d{2})", lambda m: f'<a href="{href(m.group(1))}">§{m.group(1)}</a>'
                         if href(m.group(1)) else m.group(0), bits[i])
    return "".join(bits)


def guides(site):
    """content/deepdives/<name>/ -> <name>/"""
    for g in site.guides:
        p, s = g["part"], g["section"]
        by_num = {x["num"]: x for x in g["sections"]}
        page_href = lambda n: (by_num[n]["slug"] + ".html") if n in by_num else None
        anchor_href = lambda n: ("#s" + n) if n in by_num else None
        gc = crumbs_for(site, p, s, (g["title"], g["url"]))
        rows = "".join(f"<li><a href='{x['slug']}.html'><span class='n'>{x['num']}</span><span>{esc(x['title'])}</span></a></li>" for x in g["sections"])
        body = ("<article>" + link_refs(md_html(site, g["overview"]["text"]), page_href) + "</article>"
                + "<h2 id='sections'>All sections</h2><ul class='rows'>" + rows
                + "<li><a href='all.html'><span class='n'>all</span><span>The whole guide on one page</span></a></li></ul>"
                + pn_for(site, g["url"]))
        site.write(g["url"], page(site, g["title"], body, 1, crumbs_for(site, p, s), url=g["url"], source=g["overview"]["source"]))
        for x in g["sections"]:
            art = link_refs(md_html(site, x["text"]), page_href)
            site.write(x["url"], page(site, x["title"], "<article>" + art + "</article>" + pn_for(site, x["url"]), 1, gc, url=x["url"], source=x["source"]))
        out = [f"<h1>{esc(g['title'])}: the whole guide</h1>",
               "<p class='muted'>Every section below is the full text, stitched in reading order.</p>"]
        for x in [g["overview"]] + g["sections"]:
            h = md_html(site, x["text"])
            h = re.sub(r"<(/?)h([1-5])", lambda m: f"<{m.group(1)}h{int(m.group(2)) + 1}", h)
            h = re.sub(r'<h([3-6]) id="[^"]*"', r"<h\1", h)  # only the section titles keep an id: no id twice on a page
            h = re.sub(r'<h2 id="[^"]*"', f'<h2 id="s{x["num"]}"', h, count=1)
            out.append("<article>" + link_refs(h, anchor_href) + "</article><hr>")
        site.write(g["all_url"], page(site, g["title"] + ": whole guide", "".join(out), 1, gc + [("Whole guide", None)], url=g["all_url"], source=g["source"],
                                  desc=f"All {len(g['sections']) + 1} sections of the guide on one page. {g['title']}."))


MOVED_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Moved · BackpropBytes</title>
<link rel="canonical" href="{rel}"><meta http-equiv="refresh" content="0;url={rel}">
<script>location.replace("{rel}"+(location.hash&&"{rel}".indexOf("#")<0?location.hash:""))</script></head>
<body><p>This page moved to <a href="{rel}">{new}</a>.</p></body></html>"""


def redirects(site):
    """Old addresses keep working: each one is a small page that sends the reader on."""
    for old, new in site.redirects.items():
        rel = "../" * old.count("/") + new
        site.write(old, MOVED_PAGE.format(rel=rel, new=esc(new)))


def deep_dives(site):
    """content/topics/<folder>/report.md -> topics/"""
    for dv in site.dives:
        crumbs = [("Home", "index.html"), (dv["part"], site.part_url[dv["part"]])]
        head = ""
        if dv["topic"] and site.by_id[dv["topic"]]["url"]:
            tt = site.by_id[dv["topic"]]
            crumbs.append((tt["task"], tt["url"]))
            head = f"<p class='note'>Deep-dive notes for <a href='../{tt['url']}'>{esc(tt['task'])}</a>. Start there for the lesson.</p>"
        crumbs.append(("Deep dive", None))
        sib = site.dives_of.get(dv["topic"], []) if dv["topic"] else [x for x in site.dives if x["part"] == dv["part"] and not x["topic"]]
        j = sib.index(dv)
        prev = (sib[j - 1]["title"], sib[j - 1]["url"]) if j else None
        nxt = (sib[j + 1]["title"], sib[j + 1]["url"]) if j + 1 < len(sib) else None
        art = re.sub(r'<a href="(?!https?:)[^"]*\.md">(.*?)</a>', r"\1", md_html(site, study_log(dv["text"])))  # source notes are not published
        site.write(dv["url"], page(site, dv["title"], head + "<article>" + art + "</article>" + pn(prev, nxt, 1), 1, crumbs, url=dv["url"], source=dv["source"],
                              nav=site.by_id[dv["topic"]]["url"] if dv["topic"] and site.by_id[dv["topic"]]["url"] else site.part_url[dv["part"]]))


def syllabuses(site):
    """content/syllabus/NN.md -> syllabus/"""
    for p, sy in site.syllabus.items():
        site.write(sy["url"], page(site, p + " · Full syllabus", "<p class='note'>The full outline for this part, every subtopic. "
                              f"The lessons are in the <a href='../{site.part_url[p]}'>overview</a>.</p>"
                              "<article class='syl'>" + md_html(site, sy["text"]) + "</article>", 1,
                              [("Home", "index.html"), (p, site.part_url[p]), ("Full syllabus", None)], url=sy["url"],
                              source="content/syllabus/%s.md" % p[:2],
                              desc=f"Every subtopic of {plain_part(p)}, in order: the full outline of this part of the BackpropBytes curriculum."))


def experts(site):
    """content/experts/NN.md -> experts/: the best free course or book for every topic, and a first page with the main course of each part"""
    rows = []
    for p in site.parts:
        source = "experts/%s.md" % p[:2]
        with open(os.path.join(site.src, source), encoding="utf-8") as f:
            text = f.read()
        want = ["# " + p]
        for s in site.sections_of[p]:
            want += ["## " + s] + ["- **%s**:" % t["task"] for t in site.topics if t["part"] == p and t["section"] == s]
        have = re.findall(r"^(?:##? .+|- \*\*.+?\*\*:)", text, re.M)
        if have != want:  # the same sections and topics as todos.md, in the same order
            sys.exit("content/%s does not match todos.md: %s" % (source, [x for x in want + have if (x in want) != (x in have)] or "the order differs"))
        art = md_html(site, text.partition("\n")[2]).replace("</strong>: ", "</strong>")
        course = re.search(r"<a .*?</a>", art).group(0)
        rows.append(f"<li><strong><a href='../{site.expert_url[p]}'>{esc(p)}</a></strong>Main course: {course}</li>")
        site.write(site.expert_url[p], page(site, "Experts: " + plain_part(p), f"<h1>Experts: {esc(plain_part(p))}</h1><article class='experts'>{art}</article>", 1,
                                            [("Home", "index.html"), (p, site.part_url[p]), ("Experts", None)], url=site.expert_url[p], source="content/" + source))
    site.write("experts/index.html", page(site, "Experts", "<h1>Experts</h1><article class='experts'><p>For every topic on this site: one free course, book or talk by people who know it "
                                          f"well, and the exact place in it to open. Pick a part, find your topic, open one link.</p><ul>{''.join(rows)}</ul></article>", 1,
                                          [("Home", "index.html"), ("Experts", None)], url="experts/index.html", source="content/experts/01.md"))


def parts(site):
    """content/parts/NN.md, then the sections of content/todos.md as closed lists -> parts/"""
    for pi, p in enumerate(site.parts):
        source = f"parts/{p[:2]}.md"
        with open(os.path.join(site.src, source), encoding="utf-8") as f:
            b = [f"<h1>{esc(p)}</h1><article class='part'>{md_html(site, f.read())}</article>"]
        first = next((x["url"] for s in site.sections_of[p] for x in site.topics_in(p, s, True) + site.reads_in(p, s) + site.guides_in(p, s)), None)
        if first:
            b.append(f"<a class='btn' href='../{first}'>Start reading</a>")
        b.append("<h2 id='topics'>Topics</h2>")
        if p in site.syllabus:
            b.append(f"<p class='muted'>Open a section to see what is in it. <a href='../{site.syllabus[p]['url']}'>Full syllabus</a></p>")
        b.append(f"<p><a href='../{site.expert_url[p]}'>Experts</a>: the best free course or book for each topic of this part.</p>")
        for s in site.sections_of[p]:
            b.append(f"<details class='sec' id='{slug(s)}'><summary>{esc(s)}</summary><ul class='rows'>")

            def topic_row(t):
                inner = f"<span class='n'>{t['id']}</span><span>{esc(t['task'])}</span>"
                return (f"<li id='t{t['id']}'><a href='../{t['url']}'>{inner}</a></li>" if t["url"]
                        else f"<li id='t{t['id']}' class='up'><span>{inner}</span></li>")

            b += [topic_row(t) for t in site.topics_in(p, s, True)]  # first what the reader can open, then the topics with no page yet
            for r in site.reads_in(p, s):
                b.append(f"<li id='{r['id']}'><a href='../{r['url']}'><span class='n'>read</span><span>{esc(r['title'])}</span></a></li>")
            for g in site.guides_in(p, s):
                b.append(f"<li id='{g['id']}'><a href='../{g['url']}'><span class='n'>guide</span><span>{esc(g['title'])}</span></a></li>")
            b += [topic_row(t) for t in site.topics_in(p, s, False)]
            b.append("</ul></details>")
        ex = [d for d in site.dives if d["part"] == p and not d["topic"]]
        if ex:
            b.append("<details class='sec' id='deep-dives'><summary>Deep dives</summary><ul class='rows'>")
            b += [f"<li><a href='../{d['url']}'>{esc(d['title'])}</a></li>" for d in ex]
            b.append("</ul></details>")
        prev = (site.parts[pi - 1], site.part_url[site.parts[pi - 1]]) if pi else None
        nxt = (site.parts[pi + 1], site.part_url[site.parts[pi + 1]]) if pi + 1 < len(site.parts) else None
        b.append(pn(prev, nxt, 1))
        site.write(site.part_url[p], page(site, p, "".join(b), 1, [("Home", "index.html"), (p, None)], url=site.part_url[p], source="content/" + source))


def graph(site):
    """The knowledge graph, drawn by ui/theme/graph.js: on the front page and on graph.html."""
    return ("<div id='graph' role='img' aria-label='The curriculum as a graph. The lists of the parts hold the same pages as links.'></div>"
            f"<script src='graph-data.js?v={site.version}'></script><script src='assets/force-graph.min.js'></script><script src='graph.js?v={site.version}'></script>")


def home(site):
    """index.html: one screen that does not scroll on a laptop. The graph is the one of graph.html."""
    tiles = "".join(f"<a href='{site.part_url[p]}'><small>{p[:2]}</small>{name}</a>" for p, name in zip(site.parts, TILES, strict=True))
    body = ("<section class='mast'><div><h1>AI from zero to hero, one topic at a time.</h1>"
            f"<a class='btn' href='{site.done_pages[0]['url']}'>Start learning</a></div>"
            f"<div class='fig'>{graph(site)}<p>click a dot to open it · <a href='graph.html'>full graph</a></p></div></section>"
            f"<nav class='tiles' id='parts' aria-label='Parts'>{tiles}</nav>")
    site.write("index.html", page(site, "Home", body, 0, home=True, url="index.html",
                             desc=f"Learn AI from zero to hero, one topic at a time: {len(site.topics)} topics in {len(site.parts)} parts, from Python to LLMs, "
                                  "agents and MLOps. Each lesson climbs from a small example to the research paper."))


def graph_page(site):
    """graph.html"""
    gbody = ("<div class='gwrap'><div class='glegend'><h1>Knowledge graph</h1>Every part, section and page. A grey dot has no page yet. "
             "Scroll to zoom, drag to move, click a dot to open it.<br>" + report_link("Knowledge graph", "graph.html", "ui/tools/build.py") + "</div>" + graph(site) + "</div>")
    site.write("graph.html", page(site, "Knowledge graph", gbody, 0, wide=True, url="graph.html",
                             desc="The whole BackpropBytes curriculum as one graph: every part, section and topic, and how they connect. Click a dot to open it."))


def library(site):
    """library.html, and the old address reports.html"""
    lib = ["<h1>Deep dives</h1><p class='muted'>The full study notes behind the lessons.</p>"]
    for p in site.parts:
        ds = [d for d in site.dives if d["part"] == p]
        if not ds:
            continue
        lib.append(f"<h2 id='{site.part_slug[p]}'>{esc(p)}</h2><ul class='rows'>")
        for d in ds:
            tt = site.by_id[d["topic"]]["task"] if d["topic"] else ""
            lib.append(f"<li><a href='{d['url']}'><span>{esc(d['title'])}</span>" + (f"<span class='b up'>{esc(tt)}</span>" if tt else "") + "</a></li>")
        lib.append("</ul>")
    site.write("library.html", page(site, "Deep dives", "".join(lib), 0, [("Home", "index.html"), ("Deep dives", None)], url="library.html",
                               desc=f"{len(site.dives)} sets of full study notes behind the BackpropBytes lessons, sorted by part."))
    site.write("reports.html", "<!doctype html><meta http-equiv='refresh' content='0;url=library.html'>")


def not_found(site):
    """404.html: GitHub Pages serves it at any missing address, so every link is pinned to the site root with <base>."""
    base = re.sub(r"^https?://[^/]+", "", site.address) or "/"
    nf = page(site, "Page not found", "<h1>Page not found</h1><p class='muted'>This address is not on the site. It may have moved when the "
              "curriculum was reorganised.</p><p>Go to the <a href='index.html'>home page</a>, the "
              "<a href='index.html#parts'>twelve parts</a> or the <a href='library.html'>deep dives</a>.</p>",
              0, [("Home", "index.html"), ("Not found", None)])
    nf = nf.replace('<a class="skip" href="#main">skip to content</a>', "")  # "#main" would point at the home page under <base>
    site.write("404.html", nf.replace('<meta charset="utf-8">', f'<meta charset="utf-8"><base href="{base}"><meta name="robots" content="noindex">', 1))


def for_search_engines(site):
    """sitemap.xml and robots.txt"""
    site.write("sitemap.xml", '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
          + "".join("<url><loc>%s</loc></url>\n" % esc(site.address + ("" if u == "index.html" else u)) for u in site.published) + "</urlset>\n")
    site.write("robots.txt", "User-agent: *\nAllow: /\n\nSitemap: %ssitemap.xml\n" % site.address)
