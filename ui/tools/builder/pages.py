"""The pages of the site, one function for each kind. build.py calls them in the order of this file."""
import json, os, re

from tree import slug

from .layout import crumbs_for, esc, page, pn, pn_for, report_link, section_box, short
from .notes import study_log
from .text import fold_sections, md_html


def plain_part(p):
    # "05 Deep Learning" -> "Deep Learning"
    return re.sub(r"^\d+\s+", "", p)


def count(n, what):
    return "%d %s%s" % (n, what, "" if n == 1 else "s")


def lessons(site):
    """content/pages/NN.md -> learn/"""
    for t in site.done_pages:
        body_md = re.sub(r"^#\s+.+\n", "", t["page"], count=1)
        p, s = t["part"], t["section"]
        b = [f"<h1>{esc(t['task'])}</h1><p class='muted'>Topic {t['id']} · {esc(s)}</p>",
             "<article>" + fold_sections(md_html(site, body_md)) + "</article>"]
        ds = site.dives_of.get(t["id"], [])
        if ds:
            b.append("<h2 id='go-deeper'>Go deeper</h2><p class='muted'>Full study notes behind this page.</p><ul class='rows'>")
            b += [f"<li><a href='../{d['url']}'>{esc(d['title'])}</a></li>" for d in ds]
            b.append("</ul>")
        b.append(section_box(site, p, s, t["url"]))
        b.append(pn_for(site, t["url"]))
        site.write(t["url"], page(site, t["task"], "".join(b), 1, crumbs_for(site, p, s), url=t["url"], source="content/pages/%02d.md" % t["id"]))


def long_reads(site):
    """content/book/ -> notes/"""
    for r in site.reads:
        p, s = r["part"], r["section"]
        body = re.sub(r"^#\s+.+\n", "", r["text"], count=1)
        b = [f"<h1>{esc(r['title'])}</h1><p class='muted'>Long read · {esc(p)} › {esc(s)}</p>",
             "<article>" + md_html(site, body) + "</article>", section_box(site, p, s, r["url"]), pn_for(site, r["url"])]
        site.write(r["url"], page(site, r["title"], "".join(b), 1, crumbs_for(site, p, s), url=r["url"], source=r["source"]))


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
        body = (f"<p class='muted'>Guide · {esc(p)} › {esc(s)}</p>"
                + "<article>" + link_refs(md_html(site, g["overview"]["text"]), page_href) + "</article>"
                + "<h2 id='sections'>All sections</h2><ul class='rows'>" + rows
                + "<li><a href='all.html'><span class='n'>all</span><span>The whole guide on one page</span></a></li></ul>"
                + section_box(site, p, s, g["url"]) + pn_for(site, g["url"]))
        site.write(g["url"], page(site, g["title"], body, 1, crumbs_for(site, p, s), url=g["url"], source=g["overview"]["source"]))
        for x in g["sections"]:
            art = link_refs(md_html(site, x["text"]), page_href)
            site.write(x["url"], page(site, x["title"], "<article>" + art + "</article>" + pn_for(site, x["url"]), 1, gc, url=x["url"], source=x["source"]))
        out = [f"<h1>{esc(g['title'])}: the whole guide</h1>",
               "<p class='muted'>Every section below is the full text, stitched in reading order.</p>"]
        for x in [g["overview"]] + g["sections"]:
            h = md_html(site, x["text"])
            h = re.sub(r"<(/?)h([1-5])", lambda m: f"<{m.group(1)}h{int(m.group(2)) + 1}", h)
            h = re.sub(r'<h([3-6]) id="[^"]*"', r"<h\1", h)  # keep only section titles in the toc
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
                              f"The <a href='../{site.part_url[p]}'>overview</a> shows which topics are done.</p>"
                              "<article class='syl'>" + md_html(site, sy["text"]) + "</article>", 1,
                              [("Home", "index.html"), (p, site.part_url[p]), ("Full syllabus", None)], url=sy["url"],
                              source="content/syllabus/%s.md" % p[:2],
                              desc=f"Every subtopic of {plain_part(p)}, in order: the full outline of this part of the BackpropBytes curriculum."))


def parts(site):
    """content/todos.md -> parts/. Returns the cards of the parts for the home page."""
    cards = []
    for pi, p in enumerate(site.parts):
        ts = [t for t in site.topics if t["part"] == p]
        dn = sum(t["status"] == "done" for t in ts)
        pct = 100 * dn // max(len(ts), 1)
        more = "".join(" · " + count(len(x), what) for x, what in (([r for r in site.reads if r["part"] == p], "long read"),
                                                                   ([g for g in site.guides if g["part"] == p], "guide")) if x)
        b = [f"<h1>{esc(p)}</h1><p class='muted'>{dn} of {len(ts)} lessons written{more}"
             + (f" · <a href='../{site.syllabus[p]['url']}'>full syllabus ({site.syllabus[p]['count']} subtopics)</a>" if p in site.syllabus else "")
             + f"</p><div class='bar'><i style='width:{pct}%'></i></div>"]
        for s in site.sections_of[p]:
            b.append(f"<h2 id='{slug(s)}'>{esc(s)}</h2><ul class='rows'>")

            def topic_row(t):
                lab = {"done": "Done", "wip": "In progress", "up": "Upcoming"}[t["status"]]
                inner = f"<span class='n'>{t['id']}</span><span>{esc(t['task'])}</span><span class='b {t['status']}'>{lab}</span>"
                return (f"<li id='t{t['id']}'><a href='../{t['url']}'>{inner}</a></li>" if t["url"]
                        else f"<li id='t{t['id']}' class='up'><span>{inner}</span></li>")

            b += [topic_row(t) for t in site.topics_in(p, s, True)]  # first what the reader can open, then what is upcoming
            for r in site.reads_in(p, s):
                b.append(f"<li id='{r['id']}'><a href='../{r['url']}'><span class='n'>read</span><span>{esc(r['title'])}</span><span class='b'>Long read</span></a></li>")
            for g in site.guides_in(p, s):
                b.append(f"<li id='{g['id']}'><a href='../{g['url']}'><span class='n'>guide</span><span>{esc(g['title'])}</span><span class='b wip'>{len(g['sections'])} sections</span></a></li>")
            b += [topic_row(t) for t in site.topics_in(p, s, False)]
            b.append("</ul>")
        ex = [d for d in site.dives if d["part"] == p and not d["topic"]]
        if ex:
            b.append("<h2 id='deep-dives'>Deep dives</h2><ul class='rows'>")
            b += [f"<li><a href='../{d['url']}'>{esc(d['title'])}</a></li>" for d in ex]
            b.append("</ul>")
        prev = (site.parts[pi - 1], site.part_url[site.parts[pi - 1]]) if pi else None
        nxt = (site.parts[pi + 1], site.part_url[site.parts[pi + 1]]) if pi + 1 < len(site.parts) else None
        b.append(pn(prev, nxt, 1))
        site.write(site.part_url[p], page(site, p, "".join(b), 1, [("Home", "index.html"), (p, None)], url=site.part_url[p], source="content/todos.md",
                                desc=short(f"{plain_part(p)}: {len(ts)} topics in {len(site.sections_of[p])} sections. " + "; ".join(site.sections_of[p]))))
        cards.append(f"<a class='card' href='{site.part_url[p]}'><span class='ix'>part {pi + 1:02d}</span><h3>{esc(plain_part(p))}</h3>"
                     f"<div class='muted'>{dn} of {len(ts)} lessons written{more}</div><div class='bar'><i style='width:{pct}%'></i></div></a>")
    return cards


def home(site, cards):
    """index.html. `cards`: what parts() returned."""
    tot, dn = len(site.topics), sum(t["status"] == "done" for t in site.topics)
    # "Latest" is the lesson that was merged last (content/progress.json). On one day, the highest pull request is the newest;
    # a lesson that is merged but has no number yet is newer still.
    progress = json.load(open(os.path.join(site.src, "progress.json"), encoding="utf-8"))["topics"]

    def merged_at(t):
        step = progress.get(str(t["id"]), {})
        return (step["merged"], step.get("pr") or 10 ** 9, t["id"]) if step.get("merged") else ("", 0, t["id"])

    latest = max(site.done_pages, key=merged_at, default=None)
    nxt_up = next((t for t in site.topics if t["status"] != "done"), None)
    subs = sum(s["count"] for s in site.syllabus.values())
    nx_link = f"{site.part_url[nxt_up['part']]}#t{nxt_up['id']}" if nxt_up else None
    start = []
    if site.done_pages:
        start.append(("Start at topic 1", site.done_pages[0]["url"]))
        start.append(("Latest: " + latest["task"], latest["url"]))
    if nxt_up:
        start.append(("Up next: " + nxt_up["task"], nx_link))
    start.append(("The knowledge graph", "graph.html"))
    for g in site.guides:
        start.append((g["title"].split(":")[0] + " guide", g["url"]))
    out = ["<section class='mast'><div class='l'>",
            "<h1 class='wordmark'>backprop<span>bytes</span></h1>",
            "<p class='tagline'>AI from zero to hero, one topic at a time. Each lesson climbs from a small example to interview questions and the research paper.</p>",
            "<div class='start'><b>getting started</b><ol>"
            + "".join(f"<li><span class='k'>{i + 1:02d}</span><a href='{u}'>{esc(n)}</a></li>" for i, (n, u) in enumerate(start))
            + "</ol></div></div>",
            f"<div class='win'><div class='tb'><i></i><i></i><i></i><span>curriculum — {tot} topics · {len(site.parts)} parts</span></div>"
            "<div class='cv'><canvas id='bg' aria-hidden='true'></canvas><a class='cap' href='graph.html'>fig. 00 — the curriculum as a graph ↗</a></div></div>",
            "</section><hr class='coral'>",
            f"<div class='band'><span><b>{len(site.parts)}</b>parts</span><span><b>{tot}</b>topics</span><span><b>{dn}</b>lessons written</span>"
            f"<span><b>{len(site.reads)}</b>long reads</span><span><b>{len(site.dives)}</b>deep dives</span>" + (f"<span><b>{subs:,}</b>subtopics</span>" if subs else "")
            + "<div class='bar'><i style='width:%d%%'></i></div></div>" % (100 * dn // max(tot, 1))]
    if site.done_pages:
        out.append(f"<div class='chips' style='margin:18px var(--gutter) 0'><a class='pri' href='{site.done_pages[0]['url']}'>start learning</a>"
                    "<a href='graph.html'>open the graph ↗</a></div>")
    out.append("<section class='hsec' id='parts'><p class='lab'>01 / parts</p><div><h2>Twelve parts, <em>from Python to production.</em></h2>"
                f"<div class='grid'>{''.join(cards)}</div></div></section><script src='graph-data.js?v={site.version}'></script>")
    site.write("index.html", page(site, "Home", "".join(out), 0, toc=False, home=True, url="index.html",
                             desc=f"Learn AI from zero to hero, one topic at a time: {tot} topics in {len(site.parts)} parts, from Python to LLMs, agents "
                                  "and MLOps. Each lesson climbs from a small example to the research paper."))


def graph_page(site):
    """graph.html"""
    gbody = ("<div class='gwrap'><div class='glegend'><h1>Knowledge graph</h1>Every part, section and page. Coloured dots are pages to read, grey dots are upcoming. "
             "Scroll to zoom, drag to move, click a dot to open it.<br>" + report_link("Knowledge graph", "graph.html", "ui/tools/build.py") + "</div><div id='graph' role='img' aria-label='The curriculum as a graph. The curriculum list beside it holds the same pages as links.'></div></div>"
             f"<script src='graph-data.js?v={site.version}'></script><script src='assets/force-graph.min.js'></script><script src='graph.js?v={site.version}'></script>")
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
              "curriculum was reorganised.</p><p>Try the search box at the top, or go to the <a href='index.html'>home page</a>, the "
              "<a href='index.html#parts'>twelve parts</a> or the <a href='library.html'>deep dives</a>.</p>",
              0, [("Home", "index.html"), ("Not found", None)], toc=False)
    nf = nf.replace('<a class="skip" href="#main">skip to content</a>', "")  # "#main" would point at the home page under <base>
    site.write("404.html", nf.replace('<meta charset="utf-8">', f'<meta charset="utf-8"><base href="{base}"><meta name="robots" content="noindex">', 1))


def for_search_engines(site):
    """sitemap.xml and robots.txt"""
    site.write("sitemap.xml", '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
          + "".join("<url><loc>%s</loc></url>\n" % esc(site.address + ("" if u == "index.html" else u)) for u in site.published) + "</urlset>\n")
    site.write("robots.txt", "User-agent: *\nAllow: /\n\nSitemap: %ssitemap.xml\n" % site.address)
