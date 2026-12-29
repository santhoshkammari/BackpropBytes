"""The page shell that every page shares: head, top bar, sidebar, footer, and the boxes around the text."""
import html, re
from urllib.parse import quote, urlencode

REPO = "https://github.com/santhoshkammari/BackpropBytes"
esc = html.escape

MERMAID = ('<script src="{up}assets/mermaid.min.js"></script><script>(function(){{if(!window.mermaid)return;'
           "var c=window.BBMERMAID?window.BBMERMAID():{{securityLevel:'strict'}};c.startOnLoad=false;mermaid.initialize(c);"
           "mermaid.run({{querySelector:'pre.mermaid'}}).then(bbNameMermaid).then(bbFitMermaid);addEventListener('resize',bbFitMermaid)}})();"
           # a screen reader hears "Diagram: " and the heading above it
           "function bbNameMermaid(){{var hs=[].slice.call(document.querySelectorAll('main h1,main h2,main h3,main h4'));"
           "document.querySelectorAll('pre.mermaid svg').forEach(function(g){{var t='';hs.forEach(function(h){{if(h.compareDocumentPosition(g)&4)t=h.textContent}});"
           "g.setAttribute('aria-label','Diagram: '+t)}})}}"
           # fit wide diagrams to the column, but never shrink below 75% so labels stay readable (wider ones scroll)
           "function bbFitMermaid(){{document.querySelectorAll('pre.mermaid svg').forEach(function(g){{var vb=g.viewBox&&g.viewBox.baseVal;"
           "if(!vb||!vb.width)return;var c=g.parentNode.clientWidth||vb.width,k=Math.max(Math.min(1,c/vb.width),.75);"
           "g.removeAttribute('height');g.style.width=Math.round(vb.width*k)+'px';g.style.height='auto';g.style.maxWidth='none'}});if(window.bbScroll)bbScroll()}}</script>")

MATH = ('<script src="{up}assets/katex/katex.min.js"></script><script>document.querySelectorAll(".math").forEach(function(m){{'
        'katex.render(m.textContent,m,{{displayMode:m.tagName==="DIV",throwOnError:false}})}})</script>')


def size_svgs(h):
    # Hand-drawn SVG diagrams have only a viewBox, so the browser would stretch them to the
    # full column width (text gets huge). Give each one its natural size (x1.1, so its 14px
    # text is about body size), never larger; it shrinks to fit the column but not below
    # 75%, and narrower screens scroll sideways.
    def fix(m):
        tag = m.group(0)
        if re.search(r'\s(width|style)=', tag):
            return tag
        w = float(m.group(1))
        return tag[:-1] + ' style="width:%dpx;min-width:%dpx">' % (round(w * 1.1), round(w * .75))
    return re.sub(r'<svg\s[^>]*?viewBox="0 0 ([0-9.]+) [0-9.]+"[^>]*>', fix, h)


def first_text(h):
    # The words a reader sees in a piece of HTML. Maths is LaTeX here, so it goes out.
    h = re.sub(r'<(svg|script|pre)\b.*?</\1>|<(span|div) class="math">.*?</\2>', " ", h, flags=re.S)
    return re.sub(r"\s+([.,;:!?)])(?=\s|$)", r"\1", " ".join(re.sub(r" ?\([^()]*https?://[^()]*\)|https?://\S+", "", html.unescape(re.sub(r"<[^>]+>", "", h))).split()))


def short(text):
    if len(text) <= 180:
        return text
    cut = text[:180]
    end = max(cut.rfind(x) for x in (". ", "; ", "? "))  # stop after a whole sentence if that leaves enough
    return cut[:end].rstrip(".;") + "." if end > 80 else cut[:177].rsplit(" ", 1)[0].rstrip(" ,.;:(") + "…"


def describe(title, body):
    """The page in one or two sentences, for search results and link previews: what a lesson teaches,
    else the first paragraph of the text that is not a note about the page itself."""
    art = body[body.find("<article"):] if "<article" in body else body
    m = re.search(r"<strong>After this lesson you can:?</strong>:?(.*?)</(?:p|ul)>(?:\s*<ul>(.*?)</ul>)?", art, re.S)
    if m:
        what = m.group(1) if first_text(m.group(1)) else m.group(2) or ""
        text = "Learn to " + first_text(what)
    else:
        ps = [x for x in re.findall(r"<p>(.*?)</p>", art, re.S) if 'class="math"' not in x] or [""]
        ps = [first_text(x) for x in ps if not re.match(r"\s*<em>[^<]*</em>\s*$", x)]  # an italic line is the subtitle
        ps = [x for x in ps if len(x) > 50 and not re.match(r"(Part|Topic|Scope|URL|Source|Status|Date)s?:", x)]
        text = ps[0] if ps else title + ", on BackpropBytes: AI from zero to hero, one topic at a time."
    return short(text)


def head_meta(site, title, desc, url, home):
    site.published.append(url)
    full = site.address + ("" if home else url)
    tags = [("og:type", "website" if home else "article"), ("og:site_name", "BackpropBytes"), ("og:title", title),
            ("og:description", desc), ("og:url", full), ("og:image", site.address + "assets/card.png"),
            ("og:image:width", "1200"), ("og:image:height", "630"), ("og:image:alt", "backpropbytes: AI from zero to hero")]
    return (f'<link rel="canonical" href="{esc(full)}">\n' + "".join(f'<meta property="{k}" content="{esc(v)}">' for k, v in tags)
            + '<meta name="twitter:card" content="summary_large_image">\n')


def report_link(title, url, source):
    # Opens the issue form .github/ISSUE_TEMPLATE/mistake.yml with the page and its source file filled in.
    q = dict(template="mistake.yml", title="Mistake: " + title, page=url or "", source=source)
    return f'<a class="report" href="{esc(REPO + "/issues/new?" + urlencode({k: v for k, v in q.items() if v}, quote_via=quote))}">report a mistake on this page</a>'


def page(site, title, body, depth, crumbs=None, toc=True, wide=False, home=False, url=None, desc=None, source="", nav=None):
    """The one page shell: every page of the site is built here."""
    # url: the address of the page from the site root. A page without one (404) stays out of the sitemap.
    # source: the file in the repo that holds its text (for the "report a mistake" link).
    # nav: for a page that is not in the sidebar, the address there that it belongs to (the "you are here" mark).
    up = "../" * depth
    desc = desc or describe(title, body)
    meta = f'<meta name="description" content="{esc(desc)}">\n' + (head_meta(site, "BackpropBytes" if home else title, desc, url, home) if url else "")
    body = size_svgs(body)
    cls = ' class="home"' if home else ""
    cr = ""
    if crumbs:
        cr = '<div class="crumb">' + " › ".join(
            '<a href="%s%s">%s</a>' % (up, u, esc(n)) if u else esc(n) for n, u in crumbs) + "</div>"
    if url:
        site.bodies[url] = body
    main = f'<main id="main" style="max-width:none;padding:0">{body}</main>' if wide else \
        f'<main id="main"{cls}>{cr}{body}<footer>backpropbytes · ai from zero to hero, one topic at a time.<br>{report_link(title, url, source)} (on GitHub)</footer></main>'
    return f"""<!doctype html><html lang="en" data-root="{up}"{f' data-nav="{esc(nav)}"' if nav else ""}><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='6' fill='%230c0e12'/%3E%3Ctext x='16' y='22' font-family='monospace' font-size='15' text-anchor='middle' fill='%23f87f4a'%3Ebb%3C/text%3E%3C/svg%3E">
<title>{"BackpropBytes · AI from zero to hero" if home else esc(title) + " · BackpropBytes"}</title>
{meta}<script>(function(){{var t='dark';try{{if(localStorage.getItem('bb-theme')==='light')t='light'}}catch(e){{}}document.documentElement.setAttribute('data-theme',t)}})();</script>
<link rel="preload" href="{up}assets/fonts/ibm-plex-mono-latin-400-normal.woff2" as="font" type="font/woff2" crossorigin>
<link rel="preload" href="{up}assets/fonts/instrument-serif-latin-400-normal.woff2" as="font" type="font/woff2" crossorigin>
<link rel="stylesheet" href="{up}style.css?v={site.version}"><link rel="stylesheet" href="{up}assets/diagrams.css?v={site.version}">{f'<link rel="stylesheet" href="{up}assets/katex/katex.min.css">' if 'class="math"' in body else ''}</head>
<body><a class="skip" href="#main">skip to content</a><header class="top"><div class="in"><button class="menu" id="menu" aria-controls="side" aria-expanded="false">menu</button>
<a class="brand" href="{up}index.html">backprop<span>bytes</span></a>
<span class="tlinks"><a href="{up}index.html#parts">Parts</a><a href="{up}graph.html">Graph</a><a href="{up}library.html">Deep dives</a></span>
<div class="sbox"><input id="q" maxlength="200" placeholder="search 500+ topics  ( / )" aria-label="Search" autocomplete="off"><div class="sres" id="sres"></div></div>
<button class="theme" id="theme" aria-label="Switch to light theme"><i></i></button></div></header>
<div class="layout{' notoc' if wide or not toc else ''}"><nav id="side" aria-label="Curriculum"></nav>{main}{'' if wide or not toc else '<nav id="toc" aria-label="On this page"></nav>'}</div>
<script src="{up}data.js?v={site.version}"></script><script src="{up}site.js?v={site.version}"></script>{MERMAID.format(up=up) if 'class="mermaid"' in body else ''}{MATH.format(up=up) if 'class="math"' in body else ''}</body></html>"""


def pn(prev, nxt, depth):
    up = "../" * depth
    a = f'<a href="{up}{prev[1]}"><small>← Previous</small>{esc(prev[0])}</a>' if prev else "<span style='flex:1'></span>"
    a += f'<a class="nx" href="{up}{nxt[1]}"><small>Next →</small>{esc(nxt[0])}</a>' if nxt else "<span style='flex:1'></span>"
    return f'<nav class="pn" aria-label="Previous and next page">{a}</nav>'


def crumbs_for(site, p, s, *more):
    return [("Home", "index.html"), (p, site.part_url[p]), (s, site.sec_url(p, s))] + list(more)


def section_box(site, p, s, here, depth=1):
    """'In this section' list on topic, long-read and guide pages: the other pages that sit beside this one."""
    up = "../" * depth
    rows = [(t["task"], t["url"], "topic") for t in site.topics if t["part"] == p and t["section"] == s and t["url"]]
    rows += [(r["title"], r["url"], "long read") for r in site.reads_in(p, s)]
    rows += [(g["title"], g["url"], "guide") for g in site.guides_in(p, s)]
    rows = [r for r in rows if r[1] != here]
    if not rows:
        return ""
    li = "".join(f"<li><a href='{up}{u}'><span>{esc(n)}</span><span class='b up'>{k}</span></a></li>" for n, u, k in rows)
    return f"<section class='inset'><h2 id='in-this-section'>In this section</h2><ul class='rows'>{li}</ul></section>"


def pn_for(site, url, depth=1):
    pv, nx = site.prev_next(url)
    return pn(pv, nx, depth)
